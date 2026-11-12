#!/usr/bin/env bash
# Start the ROS 2 side (socialnav_client, waypoint_follower, optional overlay recorder,
# rosbag, rviz) in tmux session sngo2-stack.
#   scripts/run_stack.sh [launch args...]     e.g. align_mode:=pure bag:=true bag_dir:=/x enable:=true
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$WORK/scripts/preflight.sh" stack >/dev/null || { "$WORK/scripts/preflight.sh" stack; exit 1; }
FG=0; ARGS=()
for a in "$@"; do if [[ "$a" == "--foreground" ]]; then FG=1; else ARGS+=("$a"); fi; done
CMD="source $WORK/scripts/common.sh && sngo2_ros_env && \
  ros2 launch go2_sim_bringup stack.launch.py server_url:=http://$VLM_HOST:$VLM_PORT ${ARGS[*]:-}"
if [[ $FG == 1 ]]; then exec bash -c "$CMD"; fi
rm -f "$LOG_DIR/stack.log"
sngo2_tmux stack "bash -c '$CMD'"
