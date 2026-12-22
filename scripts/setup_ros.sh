#!/usr/bin/env bash
# Installs ROS 2 Jazzy (RoboStack) into envs/ros2_jazzy and builds the workspace. Needs micromamba.
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ ! -d "$ROS_ENV/conda-meta" ]]; then
  micromamba create -y -p "$ROS_ENV" -c conda-forge -c robostack-jazzy \
    python=3.12 ros-jazzy-ros-base colcon-common-extensions setuptools=79 numpy opencv ffmpeg
fi
activate_ros
cd "$ROOT/ros2_ws"
colcon build --symlink-install
