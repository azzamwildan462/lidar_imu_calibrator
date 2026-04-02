/**
 * LiDAR-IMU Extrinsic Calibrator v9
 *
 * Two-stage approach:
 * Stage 1: SVD hand-eye AX=XB → get initial X (no guess needed)
 * Stage 2: GTSAM factor graph with dual pose chains:
 *   - L(i) → L(i+1) : lidar relative (from GICP)
 *   - I(i) → I(i+1) : imu relative (from gyro)
 *   - L(i) → I(i) = X : calibration (same for all i)
 *   Jointly optimizes all poses + X → lidar path ≈ imu path
 *
 * Key: SVD gives good initial guess → GTSAM converges correctly
 */

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/registration/gicp.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/inference/Symbol.h>

#include <deque>
#include <mutex>
#include <fstream>
#include <iomanip>
#include <filesystem>

using gtsam::symbol_shorthand::L;  // lidar poses
using gtsam::symbol_shorthand::I;  // imu poses
using PointT = pcl::PointXYZI;
using CloudT = pcl::PointCloud<PointT>;

struct ImuSample { double time; Eigen::Vector3d gyro; };
struct Keyframe {
    double time;
    Eigen::Quaterniond q; Eigen::Vector3d t;  // global lidar odom
};

// Quaternion matrices for hand-eye SVD
Eigen::Matrix4d qL(const Eigen::Quaterniond& q) {
    Eigen::Matrix4d M;
    M << q.w(),-q.x(),-q.y(),-q.z(),
         q.x(), q.w(),-q.z(), q.y(),
         q.y(), q.z(), q.w(),-q.x(),
         q.z(),-q.y(), q.x(), q.w();
    return M;
}
Eigen::Matrix4d qR(const Eigen::Quaterniond& q) {
    Eigen::Matrix4d M;
    M << q.w(),-q.x(),-q.y(),-q.z(),
         q.x(), q.w(), q.z(),-q.y(),
         q.y(),-q.z(), q.w(), q.x(),
         q.z(), q.y(),-q.x(), q.w();
    return M;
}

class LidarImuCalibrator : public rclcpp::Node {
public:
    LidarImuCalibrator() : Node("lidar_imu_calibrator") {
        this->declare_parameter<std::string>("lidar_topic", "/velodyne_points");
        this->declare_parameter<std::string>("imu_topic", "/imu/data");
        this->declare_parameter<std::string>("lidar_frame", "velodyne_top");
        this->declare_parameter<std::string>("imu_frame", "imu");
        this->declare_parameter<std::string>("output_file", "lidar_imu_calibration.yaml");
        this->declare_parameter<double>("keyframe_dist", 0.5);
        this->declare_parameter<double>("keyframe_angle", 0.05);
        this->declare_parameter<int>("calibrate_every_n_keyframes", 30);
        this->declare_parameter<int>("max_keyframes", 500);
        this->declare_parameter<double>("voxel_size", 0.2);
        this->declare_parameter<double>("gicp_max_corr_dist", 1.5);
        this->declare_parameter<int>("gicp_max_iter", 64);
        this->declare_parameter<double>("min_range", 0.5);
        this->declare_parameter<double>("max_range", 80.0);
        this->declare_parameter<double>("min_pair_rotation_deg", 3.0);
        this->declare_parameter<double>("huber_threshold_deg", 5.0);
        this->declare_parameter<int>("max_pair_stride", 7);

        lidar_topic_=this->get_parameter("lidar_topic").as_string();
        imu_topic_=this->get_parameter("imu_topic").as_string();
        lidar_frame_=this->get_parameter("lidar_frame").as_string();
        imu_frame_=this->get_parameter("imu_frame").as_string();
        output_file_=this->get_parameter("output_file").as_string();
        kf_dist_=this->get_parameter("keyframe_dist").as_double();
        kf_angle_=this->get_parameter("keyframe_angle").as_double();
        calib_n_=this->get_parameter("calibrate_every_n_keyframes").as_int();
        max_kf_=this->get_parameter("max_keyframes").as_int();
        voxel_=this->get_parameter("voxel_size").as_double();
        min_range_=this->get_parameter("min_range").as_double();
        max_range_=this->get_parameter("max_range").as_double();
        min_pair_rot_=this->get_parameter("min_pair_rotation_deg").as_double()*M_PI/180;
        huber_th_=this->get_parameter("huber_threshold_deg").as_double();
        max_stride_=this->get_parameter("max_pair_stride").as_int();

        lidar_sub_=this->create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar_topic_,10,std::bind(&LidarImuCalibrator::lidarCb,this,std::placeholders::_1));
        imu_sub_=this->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic_,200,std::bind(&LidarImuCalibrator::imuCb,this,std::placeholders::_1));
        tf_bc_=std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
        lidar_path_pub_=this->create_publisher<nav_msgs::msg::Path>("lidar_path",10);
        imu_path_pub_=this->create_publisher<nav_msgs::msg::Path>("imu_path_calibrated",10);

        gicp_.setMaxCorrespondenceDistance(this->get_parameter("gicp_max_corr_dist").as_double());
        gicp_.setMaximumIterations(this->get_parameter("gicp_max_iter").as_int());
        gicp_.setTransformationEpsilon(1e-6);

        acc_q_=Eigen::Quaterniond::Identity();acc_t_=Eigen::Vector3d::Zero();
        calib_cnt_=0;last_calib_=0;

        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  LiDAR-IMU Calibrator v9");
        RCLCPP_INFO(get_logger(),"  SVD initial + GTSAM path alignment");
        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  lidar: %s  imu: %s",lidar_topic_.c_str(),imu_topic_.c_str());
        RCLCPP_INFO(get_logger(),"========================================");
    }

private:
    CloudT::Ptr filter(const CloudT::Ptr& c) {
        CloudT::Ptr r(new CloudT);r->reserve(c->size());
        for(auto&p:*c){float d=std::sqrt(p.x*p.x+p.y*p.y+p.z*p.z);
            if(d>=min_range_&&d<=max_range_&&std::isfinite(p.x))r->push_back(p);}
        CloudT::Ptr o(new CloudT);pcl::VoxelGrid<PointT> v;
        v.setInputCloud(r);v.setLeafSize(voxel_,voxel_,voxel_);v.filter(*o);return o;
    }

    void lidarCb(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
        std::lock_guard<std::mutex> lk(mtx_);
        double t=msg->header.stamp.sec+msg->header.stamp.nanosec*1e-9;
        CloudT::Ptr raw(new CloudT);pcl::fromROSMsg(*msg,*raw);
        CloudT::Ptr f=filter(raw);if(f->size()<100)return;
        if(!prev_){prev_=f;prev_t_=t;return;}

        gicp_.setInputSource(f);gicp_.setInputTarget(prev_);
        CloudT::Ptr a(new CloudT);gicp_.align(*a);
        if(!gicp_.hasConverged()||gicp_.getFitnessScore()>1.0){prev_=f;prev_t_=t;return;}

        Eigen::Matrix4d T=gicp_.getFinalTransformation().cast<double>();
        Eigen::Quaterniond dq(T.block<3,3>(0,0));dq.normalize();
        acc_q_=acc_q_*dq;acc_q_.normalize();
        acc_t_+=acc_q_.toRotationMatrix()*T.block<3,1>(0,3);

        if(!kfs_.empty()){
            double dist=(acc_t_-kfs_.back().t).norm();
            Eigen::Quaterniond d2=kfs_.back().q.conjugate()*acc_q_;
            double ang=2*std::acos(std::min(1.0,std::abs(d2.w())));
            if(dist<kf_dist_&&ang<kf_angle_){prev_=f;prev_t_=t;return;}
        }

        kfs_.push_back({t,acc_q_,acc_t_});
        int n=kfs_.size();
        if(n%10==0){RCLCPP_INFO(get_logger(),"[kf %d] GICP=%.3f",n,gicp_.getFitnessScore());pubPaths();}
        if(n>=calib_n_&&(n-last_calib_)>=calib_n_) calibrate();
        while((int)kfs_.size()>max_kf_) kfs_.erase(kfs_.begin());
        prev_=f;prev_t_=t;
    }

    void imuCb(const sensor_msgs::msg::Imu::SharedPtr msg) {
        std::lock_guard<std::mutex> lk(mtx_);
        double t=msg->header.stamp.sec+msg->header.stamp.nanosec*1e-9;
        imu_.push_back({t,{msg->angular_velocity.x,msg->angular_velocity.y,msg->angular_velocity.z}});
        while(imu_.size()>200000)imu_.pop_front();
    }

    Eigen::Quaterniond integrateGyro(double t0,double t1) {
        Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
        double pt=t0;Eigen::Vector3d pg=Eigen::Vector3d::Zero();bool s=false;
        for(auto&i:imu_){
            if(i.time<t0){pg=i.gyro;continue;}if(i.time>t1)break;
            if(!s){pt=i.time;pg=i.gyro;s=true;continue;}
            double dt=i.time-pt;if(dt<=0||dt>0.2){pt=i.time;pg=i.gyro;continue;}
            Eigen::Vector3d w=0.5*(pg+i.gyro)*dt;double a=w.norm();
            if(a>1e-10){q=q*Eigen::Quaterniond(Eigen::AngleAxisd(a,w.normalized()));q.normalize();}
            pt=i.time;pg=i.gyro;
        }return q;
    }

    // ==================== Stage 1: SVD Hand-Eye ====================

    gtsam::Rot3 solveSVD(int n) {
        // Multi-stride pairs for better rotation coverage
        std::vector<std::pair<Eigen::Quaterniond,Eigen::Quaterniond>> pairs;
        for(int stride=1;stride<=max_stride_;stride++){
            for(int i=0;i+stride<n;i++){
                Eigen::Quaterniond ql=kfs_[i].q.conjugate()*kfs_[i+stride].q;ql.normalize();
                double ang=2*std::acos(std::min(1.0,std::abs(ql.w())));
                if(ang<min_pair_rot_)continue;
                Eigen::Quaterniond qi=integrateGyro(kfs_[i].time,kfs_[i+stride].time);
                double ia=2*std::acos(std::min(1.0,std::abs(qi.w())));
                if(ang/std::max(ia,1e-6)>2.5||ang/std::max(ia,1e-6)<0.4)continue;
                pairs.push_back({ql,qi});
            }
        }

        if(pairs.size()<5) return gtsam::Rot3::Identity();

        Eigen::MatrixXd A(4*pairs.size(),4);
        for(size_t i=0;i<pairs.size();i++){
            auto&ql=pairs[i].first;auto&qb=pairs[i].second;
            double ad=ql.angularDistance(qb)*180/M_PI;
            double w=(ad>huber_th_)?huber_th_/ad:1.0;
            A.block<4,4>(i*4,0)=w*(qL(qb)-qR(ql));
        }
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(A,Eigen::ComputeFullV);
        Eigen::Vector4d x=svd.matrixV().col(3);
        Eigen::Quaterniond q(x(0),x(1),x(2),x(3));q.normalize();
        if(q.w()<0)q.coeffs()*=-1;

        RCLCPP_INFO(get_logger(),"  [SVD] %zu pairs → r=%.1f p=%.1f y=%.1f",
            pairs.size(),toRPY(q).x()*180/M_PI,toRPY(q).y()*180/M_PI,toRPY(q).z()*180/M_PI);

        return gtsam::Rot3(q.toRotationMatrix());
    }

    // ==================== Stage 2: GTSAM Path Alignment ====================

    gtsam::Pose3 solvePathAlignment(int n, const gtsam::Rot3& X_init_rot) {
        gtsam::NonlinearFactorGraph graph;
        gtsam::Values initial;

        // Noise models
        auto lidar_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6)<<0.01,0.01,0.01,0.05,0.05,0.05).finished());
        auto imu_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6)<<0.02,0.02,0.02,0.5,0.5,0.5).finished());
        // Calibration noise: loose enough to let optimizer adjust X
        auto calib_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6)<<0.5,0.5,0.5,0.5,0.5,0.5).finished());

        gtsam::Pose3 X_init(X_init_rot, gtsam::Point3(0,0,0));

        // Anchor first lidar pose
        graph.addPrior(L(0), gtsam::Pose3::Identity(),
            gtsam::noiseModel::Constrained::All(6));

        // Build lidar and imu pose chains
        gtsam::Pose3 lidar_pose = gtsam::Pose3::Identity();
        gtsam::Pose3 imu_pose = gtsam::Pose3::Identity();

        initial.insert(L(0), lidar_pose);
        initial.insert(I(0), X_init.inverse() * lidar_pose);

        // First calibration constraint
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            L(0), I(0), X_init, calib_noise);

        int use_n = std::min(n, 200);  // cap to avoid huge graphs

        for(int i=0;i<use_n-1;i++){
            // Lidar relative pose
            gtsam::Pose3 lidar_rel(
                gtsam::Rot3((kfs_[i].q.conjugate()*kfs_[i+1].q).toRotationMatrix()),
                gtsam::Point3(kfs_[i].q.conjugate().toRotationMatrix()*(kfs_[i+1].t-kfs_[i].t)));

            // IMU relative rotation (translation from gyro = 0)
            gtsam::Rot3 imu_rot(integrateGyro(kfs_[i].time,kfs_[i+1].time).toRotationMatrix());
            gtsam::Pose3 imu_rel(imu_rot, gtsam::Point3(0,0,0));

            // Lidar chain
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
                L(i), L(i+1), lidar_rel, lidar_noise);

            // IMU chain
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
                I(i), I(i+1), imu_rel, imu_noise);

            // Calibration: L(i+1) * X = I(i+1) → BetweenFactor L→I = X
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
                L(i+1), I(i+1), X_init, calib_noise);

            // Propagate initial values
            lidar_pose = lidar_pose * lidar_rel;
            imu_pose = imu_pose * imu_rel;
            initial.insert(L(i+1), lidar_pose);
            initial.insert(I(i+1), X_init.inverse() * lidar_pose);  // consistent with X
        }

        // Optimize
        gtsam::LevenbergMarquardtParams params;
        params.maxIterations=300;params.setVerbosity("SILENT");
        try {
            gtsam::LevenbergMarquardtOptimizer opt(graph,initial,params);
            auto result = opt.optimize();

            // Extract X from median of L(i)^-1 * I(i)
            std::vector<gtsam::Pose3> Xs;
            for(int i=0;i<use_n;i++){
                gtsam::Pose3 Li=result.at<gtsam::Pose3>(L(i));
                gtsam::Pose3 Ii=result.at<gtsam::Pose3>(I(i));
                Xs.push_back(Li.inverse()*Ii);
            }
            // Use middle estimate (most stable)
            gtsam::Pose3 X_result = Xs[Xs.size()/2];

            auto rpy=toRPY(Eigen::Quaterniond(X_result.rotation().matrix()));
            RCLCPP_INFO(get_logger(),"  [GTSAM] %d poses → r=%.1f p=%.1f y=%.1f (err=%.2f,it=%zu)",
                use_n,rpy.x()*180/M_PI,rpy.y()*180/M_PI,rpy.z()*180/M_PI,
                opt.error(),opt.iterations());

            last_X_ = X_result;
            return X_result;
        } catch(const std::exception& e) {
            RCLCPP_WARN(get_logger(),"  GTSAM failed: %s",e.what());
            return gtsam::Pose3(X_init_rot, gtsam::Point3(0,0,0));
        }
    }

    // ==================== Main Calibration ====================

    void calibrate() {
        int n=kfs_.size();calib_cnt_++;last_calib_=n;
        RCLCPP_INFO(get_logger(),"=== Calibration #%d (kf:%d) ===",calib_cnt_,n);

        // Stage 1: SVD for initial rotation
        gtsam::Rot3 X_svd = solveSVD(n);

        // Stage 2: GTSAM path alignment seeded from SVD
        gtsam::Pose3 X_final = solvePathAlignment(n, X_svd);

        Eigen::Quaterniond q(X_final.rotation().matrix());q.normalize();
        auto rpy=toRPY(q);

        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  #%d  %s -> %s",calib_cnt_,lidar_frame_.c_str(),imu_frame_.c_str());
        RCLCPP_INFO(get_logger(),"  roll:  %.3f deg",rpy.x()*180/M_PI);
        RCLCPP_INFO(get_logger(),"  pitch: %.3f deg",rpy.y()*180/M_PI);
        RCLCPP_INFO(get_logger(),"  yaw:   %.3f deg",rpy.z()*180/M_PI);
        RCLCPP_INFO(get_logger(),"========================================");

        // Build IMU path cache for visualization
        buildImuPathCache(q);

        bcTf(q);save(q,rpy,n);pubPaths();
    }

    void buildImuPathCache(const Eigen::Quaterniond& q_x) {
        imu_path_cache_.clear();
        Eigen::Matrix3d R_x = q_x.toRotationMatrix();
        Eigen::Quaterniond imu_acc = Eigen::Quaterniond::Identity();
        for(int i=0;i<(int)kfs_.size();i++){
            if(i>0){
                Eigen::Quaterniond imu_rel = integrateGyro(kfs_[i-1].time, kfs_[i].time);
                imu_acc = imu_acc * imu_rel; imu_acc.normalize();
            }
            Eigen::Matrix3d R_vis = R_x * imu_acc.toRotationMatrix() * R_x.transpose();
            Eigen::Quaterniond q_vis(R_vis); q_vis.normalize();
            geometry_msgs::msg::PoseStamped ps;
            ps.pose.position.x=kfs_[i].t.x();
            ps.pose.position.y=kfs_[i].t.y();
            ps.pose.position.z=kfs_[i].t.z();
            ps.pose.orientation.w=q_vis.w();ps.pose.orientation.x=q_vis.x();
            ps.pose.orientation.y=q_vis.y();ps.pose.orientation.z=q_vis.z();
            imu_path_cache_.push_back(ps);
        }
    }

    Eigen::Vector3d toRPY(const Eigen::Quaterniond&q){auto R=q.toRotationMatrix();
        return{std::atan2(R(2,1),R(2,2)),
               std::atan2(-R(2,0),std::sqrt(R(2,1)*R(2,1)+R(2,2)*R(2,2))),
               std::atan2(R(1,0),R(0,0))};}

    void pubPaths(){
        auto stamp=now();
        nav_msgs::msg::Path lp,ip;
        lp.header.stamp=stamp;lp.header.frame_id="calibration_origin";
        ip.header=lp.header;

        // Lidar path
        for(auto&k:kfs_){
            geometry_msgs::msg::PoseStamped ps;ps.header=lp.header;
            ps.pose.position.x=k.t.x();ps.pose.position.y=k.t.y();ps.pose.position.z=k.t.z();
            ps.pose.orientation.w=k.q.w();ps.pose.orientation.x=k.q.x();
            ps.pose.orientation.y=k.q.y();ps.pose.orientation.z=k.q.z();
            lp.poses.push_back(ps);
        }

        // IMU path: use cached imu_path_ built during calibrate()
        for(auto& ps : imu_path_cache_) {
            ps.header = ip.header;
            ip.poses.push_back(ps);
        }
        lidar_path_pub_->publish(lp);
        imu_path_pub_->publish(ip);
    }

    void bcTf(const Eigen::Quaterniond&q){
        geometry_msgs::msg::TransformStamped tf;tf.header.stamp=now();
        tf.header.frame_id=lidar_frame_;tf.child_frame_id=imu_frame_+"_calibrated";
        tf.transform.rotation.w=q.w();tf.transform.rotation.x=q.x();
        tf.transform.rotation.y=q.y();tf.transform.rotation.z=q.z();
        tf_bc_->sendTransform(tf);
        RCLCPP_INFO(get_logger(),"  TF: %s -> %s_calibrated",lidar_frame_.c_str(),imu_frame_.c_str());
    }

    void save(const Eigen::Quaterniond&q,const Eigen::Vector3d&rpy,int n){
        auto par=std::filesystem::path(output_file_).parent_path();
        if(!par.empty())std::filesystem::create_directories(par);
        std::ofstream f(output_file_);if(!f.is_open())return;
        auto R=q.toRotationMatrix();
        f<<std::fixed<<std::setprecision(6);
        f<<"# LiDAR-IMU Calibration v9 (SVD + GTSAM path alignment)\n";
        f<<"# #"<<calib_cnt_<<" "<<lidar_frame_<<" -> "<<imu_frame_<<"\n";
        f<<"# Keyframes: "<<n<<"\n";
        f<<"\nparent_frame: \""<<lidar_frame_<<"\"\nchild_frame: \""<<imu_frame_<<"\"\n";
        f<<"\ntranslation:\n  x: 0.0\n  y: 0.0\n  z: 0.0\n";
        f<<"\nrotation_rpy:\n  roll: "<<rpy.x()<<"\n  pitch: "<<rpy.y()<<"\n  yaw: "<<rpy.z()<<"\n";
        f<<"\nrotation_quaternion:\n  x: "<<q.x()<<"\n  y: "<<q.y()
         <<"\n  z: "<<q.z()<<"\n  w: "<<q.w()<<"\n";
        f<<"\nrotation_matrix:\n";
        for(int r=0;r<3;r++)f<<"  - ["<<R(r,0)<<", "<<R(r,1)<<", "<<R(r,2)<<"]\n";
        f.close();RCLCPP_INFO(get_logger(),"  Saved: %s",output_file_.c_str());
    }

    std::string lidar_topic_,imu_topic_,lidar_frame_,imu_frame_,output_file_;
    double kf_dist_,kf_angle_,voxel_,min_range_,max_range_;
    double min_pair_rot_,huber_th_;
    int calib_n_,max_kf_,max_stride_,calib_cnt_,last_calib_;

    pcl::GeneralizedIterativeClosestPoint<PointT,PointT> gicp_;
    CloudT::Ptr prev_;double prev_t_=0;
    Eigen::Quaterniond acc_q_;Eigen::Vector3d acc_t_;
    gtsam::Pose3 last_X_;

    std::mutex mtx_;
    std::vector<Keyframe> kfs_;
    std::deque<ImuSample> imu_;
    std::vector<geometry_msgs::msg::PoseStamped> imu_path_cache_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster> tf_bc_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr lidar_path_pub_,imu_path_pub_;
};

int main(int argc,char**argv){
    rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<LidarImuCalibrator>());rclcpp::shutdown();
}
