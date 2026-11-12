#!/usr/bin/env bash
# Start the SocialNav inference server in tmux session sngo2-vlm, pinned to one GPU,
# bound to 127.0.0.1:$VLM_PORT. Waits until /health reports ok.
#   scripts/run_vlm.sh [--foreground] [extra server.py args]
set -euo pipefail
source "$(dirname "$0")/common.sh"
sngo2_resolve_gpus

FG=0
if [[ "${1:-}" == "--foreground" ]]; then FG=1; shift; fi

if curl -sf "http://$VLM_HOST:$VLM_PORT/health" >/dev/null 2>&1; then
  sngo2_log "VLM server already answering on $VLM_HOST:$VLM_PORT"; exit 0
fi
"$WORK/scripts/preflight.sh" vlm

CMD="CUDA_VISIBLE_DEVICES=$VLM_GPU PYTHONPATH=$SOCIALNAV_REPO $VLM_ENV/bin/python $WORK/vlm_server/server.py \
  --host $VLM_HOST --port $VLM_PORT --model-path $CKPT_DIR --repo $SOCIALNAV_REPO \
  --device cuda:0 --mem-fraction $VLM_MEM_FRACTION $*"
sngo2_log "VLM on GPU $VLM_GPU: $CKPT_DIR"
if [[ $FG == 1 ]]; then exec bash -c "$CMD"; fi
# Background: run this script in the foreground inside tmux (env set up inside the session).
rm -f "$LOG_DIR/vlm.log"
sngo2_tmux vlm "VLM_GPU=$VLM_GPU $WORK/scripts/run_vlm.sh --foreground $*"

for _ in $(seq 1 120); do
  if curl -sf "http://$VLM_HOST:$VLM_PORT/health" >/dev/null 2>&1; then
    sngo2_log "VLM server ready: $(curl -s "http://$VLM_HOST:$VLM_PORT/health")"
    grep -E "warm-up|peak VRAM" "$LOG_DIR/vlm.log" || true
    exit 0
  fi
  if ! sngo2_have_session vlm; then sngo2_log "VLM server died, see $LOG_DIR/vlm.log"; tail -n 30 "$LOG_DIR/vlm.log"; exit 1; fi
  sleep 2
done
sngo2_log "VLM server did not become ready in 240 s"; exit 1
