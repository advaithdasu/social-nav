"""ROS 2 side of the SocialNav Go2 demo (the sim runs separately under Isaac Sim's python).

  ros2 launch go2_sim_bringup stack.launch.py [align_mode:=pure] [goal_blend:=0.5] [record_dir:=/path] \
      [bag:=true bag_dir:=/path] [rviz:=true] [enable:=true]
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("go2_sim_bringup")
    params = os.path.join(share, "config", "socialnav.yaml")
    rviz_cfg = os.path.join(share, "rviz", "socialnav.rviz")
    align = LaunchConfiguration("align_mode")
    record_dir = LaunchConfiguration("record_dir")
    bag_dir = LaunchConfiguration("bag_dir")

    bag_topics = ["/clock", "/odom", "/tf", "/tf_static", "/cmd_vel", "/goal_pose", "/socialnav/waypoints",
                  "/socialnav/status", "/socialnav/follower_state", "/sim/pedestrians", "/sim/episode",
                  "/camera/camera_info", "/camera/image_raw", "/joint_states", "/imu"]

    return LaunchDescription([
        DeclareLaunchArgument("align_mode", default_value="align"),
        DeclareLaunchArgument("goal_blend", default_value="0.5",
                              description="share of the steering taken from the goal bearing (0 = SocialNav only)"),
        DeclareLaunchArgument("server_url", default_value="http://127.0.0.1:18765"),
        DeclareLaunchArgument("record_dir", default_value=""),
        DeclareLaunchArgument("bag", default_value="false"),
        DeclareLaunchArgument("bag_dir", default_value="socialnav_bag"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("enable", default_value="false",
                              description="call /socialnav/enable true 3 s after start"),
        Node(package="socialnav_ros", executable="socialnav_client", name="socialnav_client",
             parameters=[params, {"server_url": LaunchConfiguration("server_url")}], output="screen"),
        Node(package="waypoint_follower", executable="waypoint_follower", name="waypoint_follower",
             parameters=[params, {"align_mode": align,
                                 "goal_blend": ParameterValue(LaunchConfiguration("goal_blend"), value_type=float)}],
             output="screen"),
        Node(package="socialnav_ros", executable="overlay_recorder", name="overlay_recorder",
             parameters=[params, {"out_dir": record_dir}], output="screen",
             condition=IfCondition(PythonExpression(["'", record_dir, "' != ''"]))),
        ExecuteProcess(cmd=["ros2", "bag", "record", "-s", "mcap", "-o", bag_dir, *bag_topics],
                       output="screen", condition=IfCondition(LaunchConfiguration("bag"))),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz_cfg],
             parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz"))),
        TimerAction(period=3.0, actions=[ExecuteProcess(
            cmd=["ros2", "service", "call", "/socialnav/enable", "std_srvs/srv/SetBool", "{data: true}"],
            output="screen", condition=IfCondition(LaunchConfiguration("enable")))]),
    ])
