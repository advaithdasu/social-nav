#!/usr/bin/env bash
# Run on the dev laptop: mirror the git working tree to the remote $WORK.
# Machine-local / heavy dirs (.env, cache, envs, tools, logs, third_party,
# checkpoints, splats, run outputs, colcon build dirs) are excluded and never deleted.
# Splat files are copied by hand (docs/SPLATS.md).
#   REMOTE=gpu-box REMOTE_WORK=/path/to/social-nav scripts/sync_to_remote.sh
set -euo pipefail
REMOTE="${REMOTE:?set REMOTE to the ssh host}"
REMOTE_WORK="${REMOTE_WORK:?set REMOTE_WORK to the repo path on the remote}"
SRC="$(cd "$(dirname "$0")/.." && pwd)/"
rsync -az --delete \
  --exclude .git/ --exclude .env --exclude cache/ --exclude envs/ --exclude tools/ \
  --exclude logs/ --exclude third_party/ --exclude checkpoints/ --exclude splats/ \
  --exclude demos/runs/ --exclude demos/recordings/ --exclude "demos/*.csv" \
  --exclude ros2_ws/build/ --exclude ros2_ws/install/ --exclude ros2_ws/log/ \
  --exclude sim/policies/ --exclude __pycache__/ --exclude .pytest_cache/ \
  "$SRC" "$REMOTE:$REMOTE_WORK/"
echo "synced $SRC -> $REMOTE:$REMOTE_WORK"
