#!/usr/bin/env bash
# Remove what this project created on the machine. Default removes caches only;
# --all also removes envs, tools, checkpoints, third_party, logs and run outputs.
# Never touches anything outside $WORK.
#   scripts/teardown.sh [--all] [--dry-run] [--yes]
set -uo pipefail
source "$(dirname "$0")/common.sh"
ALL=0; DRY=0; YES=0
for a in "$@"; do case "$a" in --all) ALL=1;; --dry-run) DRY=1;; --yes) YES=1;; esac; done

targets=("$WORK/cache")
(( ALL )) && targets+=("$WORK/envs" "$WORK/tools" "$WORK/checkpoints" "$WORK/third_party" "$WORK/logs" \
                       "$WORK/demos/runs" "$WORK/ros2_ws/build" "$WORK/ros2_ws/install" "$WORK/ros2_ws/log")

echo "[teardown] tmux sessions to stop:"; tmux ls -F '  #{session_name}' 2>/dev/null | grep " $SNGO2_PREFIX-" || echo "  (none)"
echo "[teardown] directories to remove:"
for t in "${targets[@]}"; do
  case "$t" in "$WORK"/*) ;; *) echo "refusing: $t is outside \$WORK"; exit 1;; esac
  [[ -e "$t" ]] && echo "  $(du -sh "$t" 2>/dev/null | cut -f1)	$t" || echo "  (absent)	$t"
done
if (( DRY )); then echo "[teardown] dry run - nothing removed"; exit 0; fi
if (( ! YES )); then read -r -p "Remove the above? [y/N] " ans; [[ "$ans" == y || "$ans" == Y ]] || { echo aborted; exit 1; }; fi
"$WORK/scripts/shutdown.sh"
mapfile -t setup < <(tmux ls -F '#{session_name}' 2>/dev/null | grep "^$SNGO2_PREFIX-")
for s in "${setup[@]}"; do tmux kill-session -t "$s"; done
# Kit creates some directories with mode 000 (e.g. kit_portable/.../screenshots); make ours removable first.
for t in "${targets[@]}"; do [[ -e "$t" ]] && chmod -R u+rwX -- "$t" 2>/dev/null; [[ -e "$t" ]] && rm -rf -- "$t" && echo "removed $t"; done
echo "[teardown] done. (\$WORK itself, the git-tracked sources and .env are kept; rm -rf \$WORK to remove everything)"
