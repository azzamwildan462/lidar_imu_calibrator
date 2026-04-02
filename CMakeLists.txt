cmake_minimum_required(VERSION 3.8)
project(lidar_imu_calibrator)

set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(GTSAM REQUIRED)
find_package(Ceres REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters registration segmentation sample_consensus)

add_executable(lidar_imu_calibrator_node src/lidar_imu_calibrator.cpp)

target_include_directories(lidar_imu_calibrator_node PRIVATE
  ${GTSAM_INCLUDE_DIR}
  ${CERES_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
)

target_link_libraries(lidar_imu_calibrator_node
  gtsam
  ${CERES_LIBRARIES}
  ${PCL_LIBRARIES}
)

ament_target_dependencies(lidar_imu_calibrator_node
  rclcpp sensor_msgs nav_msgs geometry_msgs
  tf2 tf2_ros pcl_conversions
)

install(TARGETS lidar_imu_calibrator_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
