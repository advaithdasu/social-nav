#!/usr/bin/env bash
# One-command demo: preflight -> VLM server -> sim (recording) -> ROS stack (+ bag, overlay)
# -> contract check -> wait for the episode to end -> stop -> MP4s + metrics.
#
#   scripts/run_demo.sh <scenario> [--seed N] [--goal X Y] [--align align|pure] [--goal-blend W] [--no-bag]
#                       [--no-record] [--keep-vlm] [--timeout S] [--policy auto|sidewalkbench|flat|rough|bundled]
#                       [--torch-threads N] [--step-dz M] [--hd] [--no-people]
#   scenario: a name under demos/scenarios/ (a splat scene you set up from splat_template.yaml, or
#             `ground` for a bare floor) or a path to a yaml
#
# Outputs: demos/runs/<scenario>_<time>_s<seed>/{metrics.json, chase.mp4, head.mp4, overlay.mp4,
#          demo_side_by_side.mp4, demo_hero.mp4, bag/, contract.txt, sim.log, stack.log}; one row in demos/metrics.csv
set -euo pipefail
source "$(dirname "$0")/common.sh"
sngo2_resolve_gpus

SC="${1:?scenario}"; shift
SEED=0; GOAL=(); ALIGN=align; BAG=true; RECORD=1; KEEP_VLM=0; TIMEOUT=(); POLICY=(); BLEND=(); THREADS=(); STEPDZ=(); SIMX=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2;;
    --goal) GOAL=(--goal "$2" "$3"); shift 3;;
    --align) ALIGN="$2"; shift 2;;
    --goal-blend) BLEND=(goal_blend:="$2"); shift 2;;
    --no-bag) BAG=false; shift;;
    --no-record) RECORD=0; shift;;
    --keep-vlm) KEEP_VLM=1; shift;;
    --timeout) TIMEOUT=(--timeout "$2"); shift 2;;
    --policy) POLICY=(--policy "$2"); shift 2;;
    --torch-threads) THREADS=(--torch-threads "$2"); shift 2;;
    --hd|--no-people) SIMX+=("$1"); shift;;
    --step-dz) STEPDZ=(--step-dz "$2"); shift 2;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done
name="$(basename "$SC" .yaml)"
RUN="$WORK/demos/runs/${name}_$(date +%Y%m%d_%H%M%S)_s${SEED}_${ALIGN}${BLEND:+_gb${BLEND[0]#goal_blend:=}}"
mkdir -p "$RUN"
sngo2_log "run dir: $RUN"

for s in sim stack; do
  if sngo2_have_session "$s"; then echo "sngo2-$s already running; scripts/shutdown.sh first"; exit 1; fi
done
"$WORK/scripts/preflight.sh" all | tee "$RUN/preflight.txt"

STARTED_VLM=0
if ! curl -sf "http://$VLM_HOST:$VLM_PORT/health" >/dev/null 2>&1; then
  "$WORK/scripts/run_vlm.sh"; STARTED_VLM=1
fi

cleanup() {
  sngo2_log "stopping stack + sim"
  "$WORK/scripts/shutdown.sh" stack sim >/dev/null 2>&1 || true
  cp -f "$LOG_DIR/sim.log" "$RUN/sim.log" 2>/dev/null || true
  cp -f "$LOG_DIR/stack.log" "$RUN/stack.log" 2>/dev/null || true
  if (( STARTED_VLM && ! KEEP_VLM )); then "$WORK/scripts/shutdown.sh" vlm >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

REC=(); (( RECORD )) && REC=(--record)
"$WORK/scripts/run_sim.sh" "$SC" --exit-on-done --run-dir "$RUN" --metrics-csv "$WORK/demos/metrics.csv" \
  --seed "$SEED" "${GOAL[@]}" "${TIMEOUT[@]}" "${POLICY[@]}" "${THREADS[@]}" "${STEPDZ[@]}" "${SIMX[@]}" "${REC[@]}"

# wait for the sim to publish /clock (first start compiles shaders: can take minutes)
sngo2_log "waiting for /clock ..."
( sngo2_ros_env
  for _ in $(seq 1 120); do
    timeout 5 ros2 topic echo --once /clock >/dev/null 2>&1 && exit 0
    sngo2_have_session sim || exit 1
  done; exit 1 ) || { sngo2_log "sim never published /clock"; tail -n 40 "$LOG_DIR/sim.log"; exit 1; }
sngo2_log "sim is up"

STACK_ARGS=(align_mode:="$ALIGN" "${BLEND[@]}" bag:="$BAG" bag_dir:="$RUN/bag" enable:=true)
(( RECORD )) && STACK_ARGS+=(record_dir:="$RUN/frames/overlay")
"$WORK/scripts/run_stack.sh" "${STACK_ARGS[@]}"

sleep 4
if ! sngo2_have_session stack; then sngo2_log "ROS stack died:"; tail -n 20 "$LOG_DIR/stack.log"; exit 1; fi
( sngo2_ros_env; ros2 run contract_checker check --ros-args -p duration_s:=12.0 -p profile:=full ) \
  > "$RUN/contract.txt" 2>&1 || true
cat "$RUN/contract.txt" | tail -n 16

sngo2_log "episode running (watch: tail -f $LOG_DIR/sim.log)"
while sngo2_have_session sim; do
  grep -q "EPISODE DONE" "$LOG_DIR/sim.log" 2>/dev/null && break
  sleep 5
done
grep "EPISODE DONE" "$LOG_DIR/sim.log" || true
sleep 3
cleanup; trap - EXIT
(( RECORD )) && "$WORK/scripts/make_videos.sh" "$RUN" || true
if [[ -d "$RUN/bag" ]]; then ( sngo2_ros_env; python "$WORK/demos/analyze_run.py" "$RUN" ) > "$RUN/analysis.txt" 2>&1 || true; fi
[[ -f "$RUN/metrics.json" ]] && cat "$RUN/metrics.json"
sngo2_log "done: $RUN"
