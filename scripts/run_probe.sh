#!/usr/bin/env bash
# Phase-1 probe of Isaac Sim on this machine (headless, pinned GPU, ~1-3 min).
set -euo pipefail
source "$(dirname "$0")/common.sh"
sngo2_resolve_gpus
sngo2_isaac_ros_env
free=$(sngo2_gpu_free_mib "$SIM_GPU")
sngo2_log "probe on GPU $SIM_GPU (free ${free} MiB), ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
exec "$ISAAC_PY" "$WORK/sim/probe_isaac.py" --gpu "$SIM_GPU" "$@"
