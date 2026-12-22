"""Starts the navigation nodes. The simulator and the model server run separately (scripts/run_demo.sh)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    params = os.path.join(get_package_share_directory("socialnav_ros"), "config", "params.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("server_url", default_value="http://127.0.0.1:18765"),
        DeclareLaunchArgument("use_planner", default_value="true"),
        DeclareLaunchArgument("log_file", default_value="", description="write every prediction to this .jsonl"),
        DeclareLaunchArgument("overlay", default_value="false"),
        DeclareLaunchArgument("overlay_dir", default_value="overlay", description="folder for the overlay frames"),
        Node(package="socialnav_ros", executable="client", name="socialnav_client", output="screen",
             parameters=[params, {
                 "server_url": LaunchConfiguration("server_url"),
                 "use_planner": ParameterValue(LaunchConfiguration("use_planner"), value_type=bool),
                 "log_file": LaunchConfiguration("log_file")}]),
        Node(package="socialnav_ros", executable="follower", name="path_follower", output="screen",
             parameters=[params]),
        Node(package="socialnav_ros", executable="overlay", name="overlay", output="screen",
             parameters=[params, {"out_dir": LaunchConfiguration("overlay_dir")}],
             condition=IfCondition(LaunchConfiguration("overlay"))),
    ])
