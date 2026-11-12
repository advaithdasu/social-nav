#!/usr/bin/env bash
# Build ros2_ws with colcon (RoboStack Jazzy env) and run the unit tests.
#   scripts/build_ws.sh [--test]
set -euo pipefail
source "$(dirname "$0")/common.sh"
sngo2_ros_env
cd "$WORK/ros2_ws"
colcon build --symlink-install --event-handlers console_cohesion+
if [[ "${1:-}" == "--test" ]]; then
  source install/setup.bash
  python -m pytest -q src/socialnav_ros/test src/waypoint_follower/test "$WORK/sim/tests"
fi
