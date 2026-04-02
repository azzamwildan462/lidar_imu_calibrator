import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('lidar_imu_calibrator')
    default_config = os.path.join(pkg_dir, 'config', 'calibrator_config.yaml')
    default_rviz = os.path.join(pkg_dir, 'rviz', 'calibrator.rviz')

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),

        # Static TF for visualization origin
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='calib_origin_broadcaster',
            arguments=['0', '0', '0', '0', '0', '0', 'map', 'calibration_origin'],
        ),

        Node(
            package='lidar_imu_calibrator',
            executable='lidar_imu_calibrator_node',
            name='lidar_imu_calibrator',
            output='screen',
            parameters=[default_config],
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', default_rviz],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
