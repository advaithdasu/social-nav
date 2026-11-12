#!/usr/bin/env bash
# Start the Isaac Sim Go2 runner headless in tmux session sngo2-sim, pinned to one GPU.
#   scripts/run_sim.sh <scenario-name|path.yaml> [--foreground] [go2_sim.py args...]
# Examples:
#   scripts/run_sim.sh ground --gate2 --foreground          # locomotion self-test on a bare floor
#   scripts/run_sim.sh my_splat --foreground --preview --no-ros   # check a splat's alignment, no ROS
#   scripts/run_sim.sh my_splat --record --exit-on-done --run-dir demos/runs/x
set -euo pipefail
source "$(dirname "$0")/common.sh"
sngo2_resolve_gpus
sc="${1:?scenario name or yaml}"; shift
[[ -f "$sc" ]] || sc="$WORK/demos/scenarios/$sc.yaml"
[[ -f "$sc" ]] || { echo "no scenario $sc"; exit 1; }
FG=0; ARGS=()
for a in "$@"; do if [[ "$a" == "--foreground" ]]; then FG=1; else ARGS+=("$a"); fi; done

if [[ $FG == 0 ]]; then
  # Background: re-run this script in the foreground inside tmux so the environment
  # (EULA, ROS libs, cache redirection) is set up inside the session itself.
  "$WORK/scripts/preflight.sh" sim
  rm -f "$LOG_DIR/sim.log"
  sngo2_tmux sim "SIM_GPU=$SIM_GPU $WORK/scripts/run_sim.sh $sc --foreground --skip-preflight ${ARGS[*]:-}"
  exit 0
fi
SKIP=0; A2=()
for a in "${ARGS[@]:-}"; do if [[ "$a" == "--skip-preflight" ]]; then SKIP=1; elif [[ -n "$a" ]]; then A2+=("$a"); fi; done
(( SKIP )) || "$WORK/scripts/preflight.sh" sim
sngo2_isaac_ros_env
CMD="$ISAAC_PY $WORK/sim/go2_sim.py --scenario $sc --gpu $SIM_GPU ${A2[*]:-}"
sngo2_log "sim on GPU $SIM_GPU: $CMD"
exec bash -c "$CMD"
