#!/usr/bin/env bash
# Stitch recorded frames of a run into MP4s (ffmpeg from the RoboStack env).
#   scripts/make_videos.sh <run_dir>
# Inputs (any that exist): frames/chase, frames/head (sim, 10 Hz sim time), frames/overlay (ROS overlay node)
set -euo pipefail
source "$(dirname "$0")/common.sh"
RUN="${1:?run dir}"
FFMPEG="$ROS_ENV/bin/ffmpeg"
for kind in chase head overlay; do
  d="$RUN/frames/$kind"
  [[ -d "$d" ]] || continue
  n=$(find "$d" -name '*.jpg' | wc -l)
  (( n > 0 )) || continue
  "$FFMPEG" -loglevel error -y -framerate 10 -i "$d/%06d.jpg" -c:v libx264 -pix_fmt yuv420p -crf 23 \
    -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" "$RUN/$kind.mp4"
  sngo2_log "$RUN/$kind.mp4 ($n frames, $(du -h "$RUN/$kind.mp4" | cut -f1))"
done
# side-by-side: chase | overlay (if both exist)
if [[ -f "$RUN/chase.mp4" && -f "$RUN/overlay.mp4" ]]; then
  "$FFMPEG" -loglevel error -y -i "$RUN/chase.mp4" -i "$RUN/overlay.mp4" -filter_complex \
    "[0:v]scale=-2:540[a];[1:v]scale=-2:540[b];[a][b]hstack=inputs=2:shortest=1" \
    -c:v libx264 -pix_fmt yuv420p -crf 23 "$RUN/demo_side_by_side.mp4" && sngo2_log "$RUN/demo_side_by_side.mp4"
fi
