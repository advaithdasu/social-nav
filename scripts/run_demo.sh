#!/usr/bin/env bash
# Runs one scenario: starts the model server, the simulator and the ROS nodes, waits until the robot is done, and
# makes a video. Everything ends up in runs/<scenario>_<time>/.
#
#   scripts/run_demo.sh <scenario> [--seed N] [--hd] [--no-video] [--no-planner]
#
# <scenario> is a file in scenarios/ without the .yaml. --no-planner follows SocialNav's paths directly.
set -euo pipefail
source "$(dirname "$0")/common.sh"

[[ $# -gt 0 ]] || { echo "usage: $0 <scenario> [--seed N] [--hd] [--no-video] [--no-planner]"; exit 1; }
scenario="$1"; shift
video=true; planner=true; sim_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) sim_args+=(--seed "$2"); shift 2;;
    --hd) sim_args+=(--hd); shift;;
    --no-video) video=false; shift;;
    --no-planner) planner=false; shift;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
[[ "$video" == true ]] && sim_args+=(--record)
[[ -f "$ROOT/scenarios/$scenario.yaml" ]] || { echo "no scenarios/$scenario.yaml"; exit 1; }
run="$ROOT/runs/${scenario}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
echo "writing to $run"

# every program gets its own process group, so that its children are stopped with it
pids=()
stop_all() {
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 5
  for pid in "${pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  pids=()
}
trap stop_all EXIT

wait_for() {  # wait_for <pid> <log> <command...>: until the command succeeds, or fail if the program dies
  local pid="$1" log="$2"; shift 2
  until "$@" >/dev/null 2>&1; do
    kill -0 "$pid" 2>/dev/null || { echo "failed to start, see $log"; tail -n 20 "$log"; exit 1; }
    sleep 2
  done
}

echo "starting the SocialNav server"
CUDA_VISIBLE_DEVICES="$VLM_GPU" setsid "$VLM_ENV/bin/python" "$ROOT/vlm_server/server.py" --port "$VLM_PORT" \
  > "$run/vlm.log" 2>&1 &
vlm_pid=$!; pids+=("$vlm_pid")
wait_for "$vlm_pid" "$run/vlm.log" curl -sf "http://127.0.0.1:$VLM_PORT/health"

echo "starting the simulator (the first time a scene is loaded this takes several minutes)"
ros_libs="$ISAACSIM_VENV/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib"
ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp LD_LIBRARY_PATH="$ros_libs" \
  setsid "$ISAACSIM_VENV/bin/python" "$ROOT/sim/spot_sim.py" --scenario "$ROOT/scenarios/$scenario.yaml" \
  --run-dir "$run" --gpu "$SIM_GPU" "${sim_args[@]}" > "$run/sim.log" 2>&1 &
sim_pid=$!; pids+=("$sim_pid")
wait_for "$sim_pid" "$run/sim.log" grep -q "episode running" "$run/sim.log"

echo "starting the ROS nodes"
activate_ros
setsid ros2 launch socialnav_ros navigation.launch.py \
  server_url:="http://127.0.0.1:$VLM_PORT" use_planner:="$planner" log_file:="$run/predictions.jsonl" \
  overlay:="$video" overlay_dir:="$run/frames/overlay" > "$run/ros.log" 2>&1 &
pids+=("$!")

echo "running, follow it with: tail -f $run/sim.log"
wait_for "$sim_pid" "$run/sim.log" test -f "$run/metrics.json"
trap - EXIT
stop_all
cat "$run/metrics.json"; echo
if [[ "$video" == true ]]; then "$ROOT/scripts/make_video.sh" "$run"; fi
