#!/usr/bin/env bash
# Turns a run's frames into <run>/demo.mp4: the chase camera with the robot's own view in the corner.
#   scripts/make_video.sh runs/<run>
set -euo pipefail
source "$(dirname "$0")/common.sh"
run="$1"
chase="$run/frames/chase"
overlay="$run/frames/overlay"

fps() {  # average frame rate, from the simulated time of each frame
  awk 'NR == 1 {first = $1} {last = $1} END {printf "%.3f", (NR - 1) / (last - first)}' "$1/stamps.txt"
}

# the overlay starts a little later than the chase camera, so skip the chase frames before that
skip=$(awk 'NR == FNR {if (FNR == 1) start = $1; next} $1 < start {n++} END {print n + 0}' \
  "$overlay/stamps.txt" "$chase/stamps.txt")
"$ROS_ENV/bin/ffmpeg" -loglevel error -y \
  -framerate "$(fps "$chase")" -start_number "$skip" -i "$chase/%06d.jpg" \
  -framerate "$(fps "$overlay")" -i "$overlay/%06d.jpg" \
  -filter_complex "[0:v]scale=1920:1080[a];[1:v]scale=560:420,pad=iw+6:ih+6:3:3:white[b];[a][b]overlay=W-w-32:H-h-32:shortest=1" \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart "$run/demo.mp4"
echo "$run/demo.mp4"
