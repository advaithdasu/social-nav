#!/usr/bin/env bash
# Preflight checks before launching anything (section 1 of the plan).
#   scripts/preflight.sh [sim|vlm|stack|all]   (default: all)
# Refuses (exit 1) if: target GPU lacks free VRAM, free disk in $WORK is low,
# a port we need is bound by someone else, required envs are missing.
# Docker is not used on this machine (no access without sudo), so no docker check.
set -uo pipefail
source "$(dirname "$0")/common.sh"
sngo2_resolve_gpus
what="${1:-all}"
fail=0
ok()   { echo "  [ok]   $*"; }
bad()  { echo "  [FAIL] $*"; fail=1; }

echo "[preflight] $what  (SIM_GPU=$SIM_GPU VLM_GPU=$VLM_GPU ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"

free_gb=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
if (( free_gb >= MIN_FREE_DISK_GB )); then ok "disk: ${free_gb} GB free in \$WORK"; else bad "disk: only ${free_gb} GB free (< $MIN_FREE_DISK_GB)"; fi

check_gpu() {  # name idx min
  local f; f=$(sngo2_gpu_free_mib "$2")
  if (( f >= $3 )); then ok "$1 GPU $2: ${f} MiB free"; else bad "$1 GPU $2: only ${f} MiB free (< $3)"; fi
}

if [[ $what == sim || $what == all ]]; then
  check_gpu sim "$SIM_GPU" "$SIM_MIN_FREE_MIB"
  [[ -x "$ISAAC_PY" ]] && ok "isaac python: $ISAAC_PY" || bad "isaac python missing: $ISAAC_PY"
  if pgrep -u "$USER" -f "sim/go2_sim.py" >/dev/null; then bad "an sngo2 sim is already running"; fi
fi

if [[ $what == vlm || $what == all ]]; then
  # The VLM may share a GPU with the sim only if it fits. Once our server is up (run_batch.sh keeps
  # it between runs with --keep-vlm) its own memory would fail this check, so skip it then.
  if curl -sf "http://$VLM_HOST:$VLM_PORT/health" >/dev/null 2>&1; then ok "vlm GPU: our VLM server already running"
  else check_gpu vlm "$VLM_GPU" "$VLM_MIN_FREE_MIB"; fi
  [[ -x "$VLM_ENV/bin/python" ]] && ok "vlm env: $VLM_ENV" || bad "vlm env missing (scripts/setup_vlm_env.sh)"
  [[ -f "$CKPT_DIR/config.json" ]] && ok "checkpoint: $CKPT_DIR" || bad "checkpoint missing: $CKPT_DIR"
  if ss -ltn "sport = :$VLM_PORT" | grep -q LISTEN; then
    if curl -sf "http://$VLM_HOST:$VLM_PORT/health" >/dev/null; then ok "port $VLM_PORT: our VLM server already up"
    else bad "port $VLM_PORT is bound by something else"; fi
  else ok "port $VLM_PORT free"; fi
fi

if [[ $what == stack || $what == all ]]; then
  [[ -x "$ROS_ENV/bin/ros2" ]] && ok "ros2 env: $ROS_ENV" || bad "ros2 env missing (scripts/setup_ros_env.sh)"
  [[ -f "$WORK/ros2_ws/install/setup.bash" ]] && ok "ros2_ws built" || bad "ros2_ws not built (scripts/build_ws.sh)"
fi

(( fail == 0 )) && echo "[preflight] PASS" || echo "[preflight] FAILED"
exit $fail
