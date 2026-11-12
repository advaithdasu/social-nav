#!/usr/bin/env bash
# One-time setup of a user-space ROS 2 Jazzy (RoboStack, conda-forge) under $WORK.
# No sudo, no apt, no system ROS: the host is Ubuntu 22.04 without ROS and Docker
# is not usable without sudo, so this replaces the "ROS 2 Jazzy container".
#   micromamba -> $WORK/tools/micromamba
#   env        -> $WORK/envs/ros2_jazzy
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p "$TOOLS_DIR"
if [[ ! -x "$MICROMAMBA" ]]; then
  sngo2_log "installing micromamba into $TOOLS_DIR"
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/2.3.3 | tar xj -C "$TOOLS_DIR" --strip-components=1 bin/micromamba
fi
"$MICROMAMBA" --version

if [[ ! -d "$ROS_ENV/conda-meta" ]]; then
  sngo2_log "creating RoboStack Jazzy env at $ROS_ENV"
  "$MICROMAMBA" create -y -p "$ROS_ENV" \
    -c conda-forge -c robostack-jazzy \
    python=3.12 \
    ros-jazzy-ros-base ros-jazzy-rosbag2 ros-jazzy-rosbag2-storage-mcap \
    ros-jazzy-rviz2 ros-jazzy-teleop-twist-keyboard ros-jazzy-tf2-ros-py \
    ros-jazzy-tf-transformations ros-jazzy-cv-bridge \
    colcon-common-extensions setuptools=79 pytest numpy opencv ffmpeg transforms3d
fi

# Smoke test (in a subshell so activation doesn't leak)
(
  sngo2_ros_env
  ros2 --help >/dev/null && echo "ros2 CLI ok"
  python -c "import rclpy, cv2, numpy; print('rclpy ok, cv2', cv2.__version__)"
  ffmpeg -hide_banner -version | head -1
)
sngo2_log "ROS 2 env ready"
