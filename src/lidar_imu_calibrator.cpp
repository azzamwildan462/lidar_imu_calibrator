/**
 * LiDAR-IMU Extrinsic Calibrator (Unified)
 *
 * Combines v9 (SVD + GTSAM path alignment) and v10 (SVD + Ceres ground plane).
 * User selects mode via config. All modes share GICP odometry + SVD initial guess.
 *
 * Modes:
 *   "svd_gtsam"        - SVD hand-eye + GTSAM dual pose chain (v9, rotation only)
 *   "svd_ceres_ground" - SVD + Ceres with ground constraints (v10, 6-DOF)
 *   "auto"             - Run both, report both, pick best rotation by cross-val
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
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>

// GTSAM (v9 path alignment)
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/inference/Symbol.h>

// Ceres (v10 ground)
#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <deque>
#include <mutex>
#include <fstream>
#include <iomanip>
#include <filesystem>

using gtsam::symbol_shorthand::L;
using gtsam::symbol_shorthand::I;
using PointT = pcl::PointXYZI;
using CloudT = pcl::PointCloud<PointT>;

struct ImuSample { double time; Eigen::Vector3d gyro; Eigen::Vector3d acc; };
struct Keyframe {
    double time;
    Eigen::Quaterniond q; Eigen::Vector3d t;
    Eigen::Vector3d ground_normal; double ground_dist;
    Eigen::Vector3d gravity_imu;
    bool has_ground = false;
};
struct CalibResult {
    Eigen::Quaterniond q; Eigen::Vector3d t;
    double error; std::string method; bool valid = false;
};

// ==================== Ceres Costs ====================

struct OmegaCost {
    Eigen::Vector3d wl, wi; double w;
    OmegaCost(const Eigen::Vector3d& a, const Eigen::Vector3d& b, double c):wl(a),wi(b),w(c){}
    template<typename T>
    bool operator()(const T*const q,const T*const,T*r)const{
        T wi_T[3]={T(wi.x()),T(wi.y()),T(wi.z())};T rot[3];
        ceres::QuaternionRotatePoint(q,wi_T,rot);
        r[0]=T(w)*(rot[0]-T(wl.x()));r[1]=T(w)*(rot[1]-T(wl.y()));r[2]=T(w)*(rot[2]-T(wl.z()));
        return true;}
    static ceres::CostFunction*Create(const Eigen::Vector3d&a,const Eigen::Vector3d&b,double c){
        return new ceres::AutoDiffCostFunction<OmegaCost,3,4,3>(new OmegaCost(a,b,c));}
};

struct GroundNormalCost {
    Eigen::Vector3d nl, gi; double w;
    GroundNormalCost(const Eigen::Vector3d&a,const Eigen::Vector3d&b,double c):nl(a),gi(b),w(c){}
    template<typename T>
    bool operator()(const T*const q,const T*const,T*r)const{
        T g[3]={T(gi.x()),T(gi.y()),T(gi.z())};T rot[3];
        ceres::QuaternionRotatePoint(q,g,rot);
        T nx=T(nl.x()),ny=T(nl.y()),nz=T(nl.z());
        r[0]=T(w)*(rot[1]*nz-rot[2]*ny);
        r[1]=T(w)*(rot[2]*nx-rot[0]*nz);
        r[2]=T(w)*(rot[0]*nx+rot[1]*ny+rot[2]*nz+T(1.0));
        return true;}
    static ceres::CostFunction*Create(const Eigen::Vector3d&a,const Eigen::Vector3d&b,double c){
        return new ceres::AutoDiffCostFunction<GroundNormalCost,3,4,3>(new GroundNormalCost(a,b,c));}
};

struct HeightCost {
    double ez,w;
    HeightCost(double a,double b):ez(a),w(b){}
    template<typename T>
    bool operator()(const T*const,const T*const t,T*r)const{
        r[0]=T(w)*(t[2]-T(ez));return true;}
    static ceres::CostFunction*Create(double a,double b){
        return new ceres::AutoDiffCostFunction<HeightCost,1,4,3>(new HeightCost(a,b));}
};

// ==================== Quaternion SVD matrices ====================

Eigen::Matrix4d qL(const Eigen::Quaterniond&q){Eigen::Matrix4d M;
    M<<q.w(),-q.x(),-q.y(),-q.z(),q.x(),q.w(),-q.z(),q.y(),
       q.y(),q.z(),q.w(),-q.x(),q.z(),-q.y(),q.x(),q.w();return M;}
Eigen::Matrix4d qR(const Eigen::Quaterniond&q){Eigen::Matrix4d M;
    M<<q.w(),-q.x(),-q.y(),-q.z(),q.x(),q.w(),q.z(),-q.y(),
       q.y(),-q.z(),q.w(),q.x(),q.z(),q.y(),-q.x(),q.w();return M;}

// ==================== GTSAM Hand-Eye Factor ====================

class HandEyeFactor:public gtsam::NoiseModelFactor1<gtsam::Rot3>{
    gtsam::Rot3 A_,B_;
public:
    HandEyeFactor(gtsam::Key k,const gtsam::Rot3&A,const gtsam::Rot3&B,
        const gtsam::SharedNoiseModel&m):NoiseModelFactor1<gtsam::Rot3>(m,k),A_(A),B_(B){}
    gtsam::Vector evaluateError(const gtsam::Rot3&R,
            boost::optional<gtsam::Matrix&>H=boost::none)const override{
        gtsam::Rot3 err=B_.inverse()*R.inverse()*A_*R;
        if(H){auto f=[&](const gtsam::Rot3&r){
            return gtsam::Rot3::Logmap(B_.inverse()*r.inverse()*A_*r);};
            Eigen::Matrix3d J;double d=1e-5;gtsam::Vector3 f0=f(R);
            for(int j=0;j<3;j++){gtsam::Vector3 dv=gtsam::Vector3::Zero();dv(j)=d;
                J.col(j)=(f(R*gtsam::Rot3::Expmap(dv))-f0)/d;}*H=J;}
        return gtsam::Rot3::Logmap(err);}
};

// ====================================================================================

class LidarImuCalibrator : public rclcpp::Node {
public:
    LidarImuCalibrator() : Node("lidar_imu_calibrator") {
        // Topics & frames
        this->declare_parameter<std::string>("lidar_topic","/velodyne_points");
        this->declare_parameter<std::string>("imu_topic","/imu/data");
        this->declare_parameter<std::string>("lidar_frame","velodyne_top");
        this->declare_parameter<std::string>("imu_frame","imu");
        this->declare_parameter<std::string>("output_file","lidar_imu_calibration.yaml");
        // Keyframe
        this->declare_parameter<double>("keyframe_dist",0.5);
        this->declare_parameter<double>("keyframe_angle",0.05);
        this->declare_parameter<int>("calibrate_every_n_keyframes",30);
        this->declare_parameter<int>("max_keyframes",500);
        // GICP
        this->declare_parameter<double>("voxel_size",0.2);
        this->declare_parameter<double>("gicp_max_corr_dist",1.5);
        this->declare_parameter<int>("gicp_max_iter",64);
        this->declare_parameter<double>("min_range",0.5);
        this->declare_parameter<double>("max_range",80.0);
        // SVD
        this->declare_parameter<double>("min_pair_rotation_deg",1.0);
        this->declare_parameter<double>("huber_threshold_deg",5.0);
        this->declare_parameter<int>("max_pair_stride",7);
        // Mode selection
        this->declare_parameter<std::string>("solver_mode","auto");
        this->declare_parameter<bool>("enable_ground_normal",false);
        this->declare_parameter<bool>("enable_ground_height",true);
        this->declare_parameter<bool>("enable_path_alignment",true);
        // Ground
        this->declare_parameter<double>("imu_sensor_height",1.0);
        this->declare_parameter<double>("ground_ransac_dist",0.15);
        this->declare_parameter<double>("ground_weight",5.0);
        this->declare_parameter<double>("height_weight",10.0);
        this->declare_parameter<double>("omega_weight",1.0);

        // Read params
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
        solver_mode_=this->get_parameter("solver_mode").as_string();
        en_ground_normal_=this->get_parameter("enable_ground_normal").as_bool();
        en_ground_height_=this->get_parameter("enable_ground_height").as_bool();
        en_path_align_=this->get_parameter("enable_path_alignment").as_bool();
        imu_height_=this->get_parameter("imu_sensor_height").as_double();
        ground_ransac_dist_=this->get_parameter("ground_ransac_dist").as_double();
        ground_w_=this->get_parameter("ground_weight").as_double();
        height_w_=this->get_parameter("height_weight").as_double();
        omega_w_=this->get_parameter("omega_weight").as_double();

        lidar_sub_=this->create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar_topic_,10,std::bind(&LidarImuCalibrator::lidarCb,this,std::placeholders::_1));
        imu_sub_=this->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic_,200,std::bind(&LidarImuCalibrator::imuCb,this,std::placeholders::_1));
        tf_bc_=std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
        path_pub_=this->create_publisher<nav_msgs::msg::Path>("lidar_path",10);
        imu_path_pub_=this->create_publisher<nav_msgs::msg::Path>("imu_path_calibrated",10);

        gicp_.setMaxCorrespondenceDistance(this->get_parameter("gicp_max_corr_dist").as_double());
        gicp_.setMaximumIterations(this->get_parameter("gicp_max_iter").as_int());
        gicp_.setTransformationEpsilon(1e-6);
        acc_q_=Eigen::Quaterniond::Identity();acc_t_=Eigen::Vector3d::Zero();
        calib_cnt_=0;last_calib_=0;

        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  LiDAR-IMU Calibrator (Unified)");
        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  lidar: %s  imu: %s",lidar_topic_.c_str(),imu_topic_.c_str());
        RCLCPP_INFO(get_logger(),"  mode: %s",solver_mode_.c_str());
        RCLCPP_INFO(get_logger(),"  path_align=%d ground_normal=%d ground_height=%d",
            en_path_align_,en_ground_normal_,en_ground_height_);
        if(en_ground_height_) RCLCPP_INFO(get_logger(),"  imu_height: %.3fm",imu_height_);
        RCLCPP_INFO(get_logger(),"========================================");
    }

private:
    // ==================== Common: GICP + Keyframes ====================

    CloudT::Ptr filterCloud(const CloudT::Ptr&c){
        CloudT::Ptr r(new CloudT);r->reserve(c->size());
        for(auto&p:*c){float d=std::sqrt(p.x*p.x+p.y*p.y+p.z*p.z);
            if(d>=min_range_&&d<=max_range_&&std::isfinite(p.x))r->push_back(p);}
        CloudT::Ptr o(new CloudT);pcl::VoxelGrid<PointT>v;
        v.setInputCloud(r);v.setLeafSize(voxel_,voxel_,voxel_);v.filter(*o);return o;}

    bool extractGround(const CloudT::Ptr&cloud,Eigen::Vector3d&normal,double&dist){
        pcl::SACSegmentation<PointT>seg;seg.setOptimizeCoefficients(true);
        seg.setModelType(pcl::SACMODEL_PLANE);seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(ground_ransac_dist_);seg.setMaxIterations(200);
        pcl::ModelCoefficients coeff;pcl::PointIndices inliers;
        seg.setInputCloud(cloud);seg.segment(inliers,coeff);
        if(inliers.indices.size()<100)return false;
        normal=Eigen::Vector3d(coeff.values[0],coeff.values[1],coeff.values[2]);
        dist=coeff.values[3];
        if(normal.z()<0){normal=-normal;dist=-dist;}
        return true;}

    void lidarCb(const sensor_msgs::msg::PointCloud2::SharedPtr msg){
        std::lock_guard<std::mutex>lk(mtx_);
        double t=msg->header.stamp.sec+msg->header.stamp.nanosec*1e-9;
        CloudT::Ptr raw(new CloudT);pcl::fromROSMsg(*msg,*raw);
        CloudT::Ptr f=filterCloud(raw);if(f->size()<100)return;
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
            if(dist<kf_dist_&&ang<kf_angle_){prev_=f;prev_t_=t;return;}}

        Keyframe kf;kf.time=t;kf.q=acc_q_;kf.t=acc_t_;
        if(en_ground_height_||en_ground_normal_){
            Eigen::Vector3d gn;double gd;
            kf.has_ground=extractGround(f,gn,gd);
            if(kf.has_ground){kf.ground_normal=gn;kf.ground_dist=std::abs(gd);}
        }
        // Gravity from IMU acc
        Eigen::Vector3d gyro_avg,acc_avg;
        getImuAverages(kfs_.empty()?t-0.1:kfs_.back().time,t,gyro_avg,acc_avg);
        kf.gravity_imu=acc_avg.normalized();

        kfs_.push_back(kf);
        int n=kfs_.size();
        if(n%10==0){RCLCPP_INFO(get_logger(),"[kf %d] GICP=%.3f",n,gicp_.getFitnessScore());pubPaths();}
        if(n>=calib_n_&&(n-last_calib_)>=calib_n_)calibrate();
        while((int)kfs_.size()>max_kf_)kfs_.erase(kfs_.begin());
        prev_=f;prev_t_=t;}

    void imuCb(const sensor_msgs::msg::Imu::SharedPtr msg){
        std::lock_guard<std::mutex>lk(mtx_);
        double t=msg->header.stamp.sec+msg->header.stamp.nanosec*1e-9;
        imu_.push_back({t,{msg->angular_velocity.x,msg->angular_velocity.y,msg->angular_velocity.z},
            {msg->linear_acceleration.x,msg->linear_acceleration.y,msg->linear_acceleration.z}});
        while(imu_.size()>200000)imu_.pop_front();}

    void getImuAverages(double t0,double t1,Eigen::Vector3d&g,Eigen::Vector3d&a){
        g=Eigen::Vector3d::Zero();a=Eigen::Vector3d::Zero();int c=0;
        for(auto&s:imu_){if(s.time<t0)continue;if(s.time>t1)break;g+=s.gyro;a+=s.acc;c++;}
        if(c>0){g/=c;a/=c;}else if(!imu_.empty()){a=imu_.back().acc;g=imu_.back().gyro;}}

    Eigen::Quaterniond integrateGyro(double t0,double t1){
        Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
        double pt=t0;Eigen::Vector3d pg=Eigen::Vector3d::Zero();bool s=false;
        for(auto&i:imu_){if(i.time<t0){pg=i.gyro;continue;}if(i.time>t1)break;
            if(!s){pt=i.time;pg=i.gyro;s=true;continue;}
            double dt=i.time-pt;if(dt<=0||dt>0.2){pt=i.time;pg=i.gyro;continue;}
            Eigen::Vector3d w=0.5*(pg+i.gyro)*dt;double a=w.norm();
            if(a>1e-10){q=q*Eigen::Quaterniond(Eigen::AngleAxisd(a,w.normalized()));q.normalize();}
            pt=i.time;pg=i.gyro;}return q;}

    // ==================== SVD Hand-Eye (shared) ====================

    using QPair = std::pair<Eigen::Quaterniond,Eigen::Quaterniond>;

    std::vector<QPair> buildRotPairs(int n){
        std::vector<QPair>pairs;
        for(int stride=1;stride<=max_stride_;stride++){
            for(int i=0;i+stride<n;i++){
                Eigen::Quaterniond ql=kfs_[i].q.conjugate()*kfs_[i+stride].q;ql.normalize();
                double ang=2*std::acos(std::min(1.0,std::abs(ql.w())));
                if(ang<min_pair_rot_)continue;
                Eigen::Quaterniond qi=integrateGyro(kfs_[i].time,kfs_[i+stride].time);
                double ia=2*std::acos(std::min(1.0,std::abs(qi.w())));
                double r=ang/std::max(ia,1e-6);if(r>2.5||r<0.4)continue;
                pairs.push_back({ql,qi});}}
        return pairs;}

    Eigen::Quaterniond solveSVD(const std::vector<QPair>&pairs){
        if(pairs.size()<5)return Eigen::Quaterniond::Identity();
        int N=pairs.size();Eigen::MatrixXd A(4*N,4);
        for(int i=0;i<N;i++){
            double ad=pairs[i].first.angularDistance(pairs[i].second)*180/M_PI;
            double w=(ad>huber_th_)?huber_th_/ad:1.0;
            A.block<4,4>(i*4,0)=w*(qL(pairs[i].second)-qR(pairs[i].first));}
        Eigen::JacobiSVD<Eigen::MatrixXd>svd(A,Eigen::ComputeFullV);
        Eigen::Vector4d x=svd.matrixV().col(3);
        Eigen::Quaterniond q(x(0),x(1),x(2),x(3));q.normalize();
        if(q.w()<0)q.coeffs()*=-1;return q;}

    double crossValError(const Eigen::Quaterniond&q,const std::vector<QPair>&pairs){
        double e=0;Eigen::Matrix3d R=q.toRotationMatrix();
        for(auto&p:pairs){Eigen::Matrix3d pred=R.transpose()*p.first.toRotationMatrix()*R;
            Eigen::AngleAxisd aa(p.second.toRotationMatrix().transpose()*pred);e+=aa.angle()*aa.angle();}
        return pairs.empty()?1e9:e/pairs.size();}

    // ==================== Solver A: GTSAM Path Alignment (v9) ====================

    CalibResult solveGTSAM(int n,const Eigen::Quaterniond&q_svd,const std::vector<QPair>&pairs){
        CalibResult res;res.method="GTSAM";res.t=Eigen::Vector3d::Zero();
        gtsam::Rot3 R0(q_svd.toRotationMatrix());
        gtsam::NonlinearFactorGraph graph;gtsam::Values initial;
        auto ln=gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6)<<0.01,0.01,0.01,0.05,0.05,0.05).finished());
        auto in=gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6)<<0.02,0.02,0.02,0.5,0.5,0.5).finished());
        auto cn=gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector(6)<<0.5,0.5,0.5,0.5,0.5,0.5).finished());
        gtsam::Pose3 X0(R0,gtsam::Point3(0,0,0));
        graph.addPrior(L(0),gtsam::Pose3::Identity(),gtsam::noiseModel::Constrained::All(6));
        gtsam::Pose3 lp=gtsam::Pose3::Identity(),ip=gtsam::Pose3::Identity();
        initial.insert(L(0),lp);initial.insert(I(0),X0.inverse()*lp);
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(L(0),I(0),X0,cn);
        int use_n=std::min(n,200);
        for(int i=0;i<use_n-1;i++){
            gtsam::Pose3 lr(gtsam::Rot3((kfs_[i].q.conjugate()*kfs_[i+1].q).toRotationMatrix()),
                gtsam::Point3(kfs_[i].q.conjugate().toRotationMatrix()*(kfs_[i+1].t-kfs_[i].t)));
            gtsam::Rot3 ir(integrateGyro(kfs_[i].time,kfs_[i+1].time).toRotationMatrix());
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(L(i),L(i+1),lr,ln);
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(I(i),I(i+1),gtsam::Pose3(ir,gtsam::Point3(0,0,0)),in);
            graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(L(i+1),I(i+1),X0,cn);
            lp=lp*lr;ip=ip*gtsam::Pose3(ir,gtsam::Point3(0,0,0));
            initial.insert(L(i+1),lp);initial.insert(I(i+1),X0.inverse()*lp);}
        try{gtsam::LevenbergMarquardtParams p;p.maxIterations=300;p.setVerbosity("SILENT");
            gtsam::LevenbergMarquardtOptimizer opt(graph,initial,p);
            auto result=opt.optimize();
            std::vector<gtsam::Pose3>Xs;
            for(int i=0;i<use_n;i++)Xs.push_back(result.at<gtsam::Pose3>(L(i)).inverse()*result.at<gtsam::Pose3>(I(i)));
            gtsam::Pose3 Xr=Xs[Xs.size()/2];
            res.q=Eigen::Quaterniond(Xr.rotation().matrix());res.q.normalize();
            res.error=crossValError(res.q,pairs);res.valid=true;
            RCLCPP_INFO(get_logger(),"  [GTSAM] r=%.1f p=%.1f y=%.1f (cross_err=%.4f)",
                toRPY(res.q).x()*180/M_PI,toRPY(res.q).y()*180/M_PI,toRPY(res.q).z()*180/M_PI,res.error);
        }catch(const std::exception&e){RCLCPP_WARN(get_logger(),"  GTSAM failed: %s",e.what());}
        return res;}

    // ==================== Solver B: Ceres Ground (v10) ====================

    CalibResult solveCeres(int n,const Eigen::Quaterniond&q_svd,const std::vector<QPair>&pairs){
        CalibResult res;res.method="Ceres";res.t=Eigen::Vector3d::Zero();
        double q_IL[4]={q_svd.w(),q_svd.x(),q_svd.y(),q_svd.z()};
        double t_IL[3]={0,0,0};
        ceres::Problem problem;
        problem.AddParameterBlock(q_IL,4,new ceres::QuaternionParameterization());
        problem.AddParameterBlock(t_IL,3);
        int oc=0,hc=0,gc=0;

        // Omega constraints
        for(int stride=1;stride<=max_stride_;stride++){
            for(int i=0;i+stride<n;i++){
                Eigen::Quaterniond ql=kfs_[i].q.conjugate()*kfs_[i+stride].q;
                double ang=2*std::acos(std::min(1.0,std::abs(ql.w())));
                if(ang<min_pair_rot_)continue;
                double seg_dt=kfs_[i+stride].time-kfs_[i].time;if(seg_dt<0.01)continue;
                Eigen::Quaterniond qi=integrateGyro(kfs_[i].time,kfs_[i+stride].time);
                double ia=2*std::acos(std::min(1.0,std::abs(qi.w())));
                if(ang/std::max(ia,1e-6)>2.5||ang/std::max(ia,1e-6)<0.4)continue;
                Eigen::AngleAxisd aal(ql),aai(qi);
                Eigen::Vector3d wl=aal.axis()*aal.angle()/seg_dt;
                Eigen::Vector3d wi=aai.axis()*aai.angle()/seg_dt;
                double w=omega_w_*std::min(ang/0.1,3.0);
                problem.AddResidualBlock(OmegaCost::Create(wl,wi,w),new ceres::HuberLoss(0.1),q_IL,t_IL);
                oc++;}}

        // Ground constraints
        for(int i=0;i<n;i++){
            if(!kfs_[i].has_ground)continue;
            if(en_ground_normal_&&kfs_[i].gravity_imu.norm()>0.5){
                problem.AddResidualBlock(GroundNormalCost::Create(kfs_[i].ground_normal,kfs_[i].gravity_imu,ground_w_),
                    new ceres::HuberLoss(0.5),q_IL,t_IL);gc++;}
            if(en_ground_height_){
                double ez=imu_height_-kfs_[i].ground_dist;
                problem.AddResidualBlock(HeightCost::Create(ez,height_w_),
                    new ceres::HuberLoss(0.5),q_IL,t_IL);hc++;}}

        RCLCPP_INFO(get_logger(),"  [Ceres] %d omega + %d ground + %d height",oc,gc,hc);
        if(oc<3&&hc<3&&gc<3)return res;

        ceres::Solver::Options opt;opt.max_num_iterations=200;opt.linear_solver_type=ceres::DENSE_QR;
        ceres::Solver::Summary sum;ceres::Solve(opt,&problem,&sum);

        res.q=Eigen::Quaterniond(q_IL[0],q_IL[1],q_IL[2],q_IL[3]);res.q.normalize();
        res.t=Eigen::Vector3d(t_IL[0],t_IL[1],t_IL[2]);
        res.error=crossValError(res.q,pairs);res.valid=sum.IsSolutionUsable();
        RCLCPP_INFO(get_logger(),"  [Ceres] r=%.1f p=%.1f y=%.1f tz=%.3f (cross_err=%.4f)",
            toRPY(res.q).x()*180/M_PI,toRPY(res.q).y()*180/M_PI,toRPY(res.q).z()*180/M_PI,
            res.t.z(),res.error);
        return res;}

    // ==================== Main Calibration ====================

    void calibrate(){
        int n=kfs_.size();calib_cnt_++;last_calib_=n;
        RCLCPP_INFO(get_logger(),"=== Calibration #%d (kf:%d) ===",calib_cnt_,n);

        auto pairs=buildRotPairs(n);
        Eigen::Quaterniond q_svd=solveSVD(pairs);
        auto rpy_svd=toRPY(q_svd);
        RCLCPP_INFO(get_logger(),"  [SVD] %zu pairs → r=%.1f p=%.1f y=%.1f",
            pairs.size(),rpy_svd.x()*180/M_PI,rpy_svd.y()*180/M_PI,rpy_svd.z()*180/M_PI);

        bool do_gtsam=(solver_mode_=="svd_gtsam"||solver_mode_=="auto")&&en_path_align_;
        bool do_ceres=(solver_mode_=="svd_ceres_ground"||solver_mode_=="auto");

        CalibResult r_gtsam,r_ceres;
        if(do_gtsam) r_gtsam=solveGTSAM(n,q_svd,pairs);
        if(do_ceres) r_ceres=solveCeres(n,q_svd,pairs);

        // Select best by cross-validation error
        CalibResult best;
        if(r_gtsam.valid&&r_ceres.valid)
            best=(r_gtsam.error<=r_ceres.error)?r_gtsam:r_ceres;
        else if(r_gtsam.valid) best=r_gtsam;
        else if(r_ceres.valid) best=r_ceres;
        else{best.q=q_svd;best.t=Eigen::Vector3d::Zero();best.method="SVD";best.error=0;best.valid=true;}

        // Use Ceres translation if available (GTSAM doesn't estimate it)
        if(r_ceres.valid&&en_ground_height_) best.t=r_ceres.t;

        auto rpy=toRPY(best.q);
        RCLCPP_INFO(get_logger(),"========================================");
        RCLCPP_INFO(get_logger(),"  #%d [%s]  %s -> %s",calib_cnt_,best.method.c_str(),
            lidar_frame_.c_str(),imu_frame_.c_str());
        RCLCPP_INFO(get_logger(),"  Translation: x=%.4f y=%.4f z=%.4f",best.t.x(),best.t.y(),best.t.z());
        RCLCPP_INFO(get_logger(),"  Rotation: r=%.3f p=%.3f y=%.3f deg",
            rpy.x()*180/M_PI,rpy.y()*180/M_PI,rpy.z()*180/M_PI);
        RCLCPP_INFO(get_logger(),"========================================");

        last_q_=best.q;last_t_=best.t;
        buildImuPathCache(best.q);
        bcTf(best.q,best.t);save(best,rpy,n);pubPaths();}

    Eigen::Vector3d toRPY(const Eigen::Quaterniond&q){auto R=q.toRotationMatrix();
        return{std::atan2(R(2,1),R(2,2)),std::atan2(-R(2,0),std::sqrt(R(2,1)*R(2,1)+R(2,2)*R(2,2))),
               std::atan2(R(1,0),R(0,0))};}

    void buildImuPathCache(const Eigen::Quaterniond&qx){
        imu_cache_.clear();Eigen::Matrix3d Rx=qx.toRotationMatrix();
        Eigen::Quaterniond acc=Eigen::Quaterniond::Identity();
        for(int i=0;i<(int)kfs_.size();i++){
            if(i>0){acc=acc*integrateGyro(kfs_[i-1].time,kfs_[i].time);acc.normalize();}
            Eigen::Quaterniond qv(Rx*acc.toRotationMatrix()*Rx.transpose());qv.normalize();
            geometry_msgs::msg::PoseStamped ps;
            ps.pose.position.x=kfs_[i].t.x();ps.pose.position.y=kfs_[i].t.y();ps.pose.position.z=kfs_[i].t.z();
            ps.pose.orientation.w=qv.w();ps.pose.orientation.x=qv.x();
            ps.pose.orientation.y=qv.y();ps.pose.orientation.z=qv.z();
            imu_cache_.push_back(ps);}}

    void pubPaths(){
        auto s=now();nav_msgs::msg::Path lp,ip;
        lp.header.stamp=s;lp.header.frame_id="calibration_origin";ip.header=lp.header;
        for(auto&k:kfs_){geometry_msgs::msg::PoseStamped ps;ps.header=lp.header;
            ps.pose.position.x=k.t.x();ps.pose.position.y=k.t.y();ps.pose.position.z=k.t.z();
            ps.pose.orientation.w=k.q.w();ps.pose.orientation.x=k.q.x();
            ps.pose.orientation.y=k.q.y();ps.pose.orientation.z=k.q.z();lp.poses.push_back(ps);}
        for(auto&ps:imu_cache_){ps.header=ip.header;ip.poses.push_back(ps);}
        path_pub_->publish(lp);imu_path_pub_->publish(ip);}

    void bcTf(const Eigen::Quaterniond&q,const Eigen::Vector3d&t){
        geometry_msgs::msg::TransformStamped tf;tf.header.stamp=now();
        tf.header.frame_id=lidar_frame_;tf.child_frame_id=imu_frame_+"_calibrated";
        tf.transform.translation.x=t.x();tf.transform.translation.y=t.y();tf.transform.translation.z=t.z();
        tf.transform.rotation.w=q.w();tf.transform.rotation.x=q.x();
        tf.transform.rotation.y=q.y();tf.transform.rotation.z=q.z();
        tf_bc_->sendTransform(tf);}

    void save(const CalibResult&r,const Eigen::Vector3d&rpy,int n){
        auto par=std::filesystem::path(output_file_).parent_path();
        if(!par.empty())std::filesystem::create_directories(par);
        std::ofstream f(output_file_);if(!f.is_open())return;
        auto R=r.q.toRotationMatrix();
        f<<std::fixed<<std::setprecision(6);
        f<<"# LiDAR-IMU Calibration (Unified: "<<r.method<<")\n";
        f<<"# #"<<calib_cnt_<<" "<<lidar_frame_<<" -> "<<imu_frame_<<"\n";
        f<<"# Keyframes: "<<n<<" | Cross-val error: "<<r.error<<"\n";
        f<<"\nparent_frame: \""<<lidar_frame_<<"\"\nchild_frame: \""<<imu_frame_<<"\"\n";
        f<<"\ntranslation:\n  x: "<<r.t.x()<<"\n  y: "<<r.t.y()<<"\n  z: "<<r.t.z()<<"\n";
        f<<"\nrotation_rpy:\n  roll: "<<rpy.x()<<"\n  pitch: "<<rpy.y()<<"\n  yaw: "<<rpy.z()<<"\n";
        f<<"\nrotation_quaternion:\n  x: "<<r.q.x()<<"\n  y: "<<r.q.y()
         <<"\n  z: "<<r.q.z()<<"\n  w: "<<r.q.w()<<"\n";
        f<<"\nrotation_matrix:\n";
        for(int i=0;i<3;i++)f<<"  - ["<<R(i,0)<<", "<<R(i,1)<<", "<<R(i,2)<<"]\n";
        f.close();}

    // Members
    std::string lidar_topic_,imu_topic_,lidar_frame_,imu_frame_,output_file_,solver_mode_;
    double kf_dist_,kf_angle_,voxel_,min_range_,max_range_,min_pair_rot_,huber_th_;
    double imu_height_,ground_ransac_dist_,ground_w_,height_w_,omega_w_;
    bool en_ground_normal_,en_ground_height_,en_path_align_;
    int calib_n_,max_kf_,max_stride_,calib_cnt_,last_calib_;

    pcl::GeneralizedIterativeClosestPoint<PointT,PointT>gicp_;
    CloudT::Ptr prev_;double prev_t_=0;
    Eigen::Quaterniond acc_q_;Eigen::Vector3d acc_t_;
    Eigen::Quaterniond last_q_;Eigen::Vector3d last_t_;
    std::vector<geometry_msgs::msg::PoseStamped>imu_cache_;

    std::mutex mtx_;
    std::vector<Keyframe>kfs_;
    std::deque<ImuSample>imu_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    std::shared_ptr<tf2_ros::StaticTransformBroadcaster>tf_bc_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_,imu_path_pub_;
};

int main(int argc,char**argv){
    rclcpp::init(argc,argv);rclcpp::spin(std::make_shared<LidarImuCalibrator>());rclcpp::shutdown();}
