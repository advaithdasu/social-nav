#!/usr/bin/env bash
# Stop only what this project started: tmux sessions named sngo2-* (Ctrl-C first, then kill).
# Never matches other users' or other projects' processes.
#   scripts/shutdown.sh [session-suffix ...]    (default: all sngo2-* sessions except setup-*)
set -uo pipefail
source "$(dirname "$0")/common.sh"

if [[ $# -gt 0 ]]; then
  sessions=(); for s in "$@"; do sessions+=("$SNGO2_PREFIX-$s"); done
else
  mapfile -t sessions < <(tmux ls -F '#{session_name}' 2>/dev/null | grep "^$SNGO2_PREFIX-" | grep -v "^$SNGO2_PREFIX-setup")
fi
[[ ${#sessions[@]} -eq 0 ]] && { sngo2_log "nothing to stop"; exit 0; }

for s in "${sessions[@]}"; do
  tmux has-session -t "$s" 2>/dev/null || continue
  sngo2_log "stopping $s (SIGINT)"
  tmux send-keys -t "$s" C-c 2>/dev/null
done
for _ in $(seq 1 20); do
  alive=0; for s in "${sessions[@]}"; do tmux has-session -t "$s" 2>/dev/null && alive=1; done
  (( alive == 0 )) && break; sleep 1
done
for s in "${sessions[@]}"; do
  if tmux has-session -t "$s" 2>/dev/null; then sngo2_log "killing $s"; tmux kill-session -t "$s"; fi
done
sngo2_log "stopped: ${sessions[*]}"
# The ros2 CLI may have spawned a daemon for our ROS_DOMAIN_ID; stop only that one.
if [[ $# -eq 0 && -x "$ROS_ENV/bin/ros2" ]]; then
  ( sngo2_ros_env >/dev/null 2>&1; ros2 daemon stop >/dev/null 2>&1 ) || true
fi
