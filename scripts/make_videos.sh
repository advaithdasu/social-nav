#!/usr/bin/env bash
# Stitch recorded frames of a run into MP4s (ffmpeg from the RoboStack env).
#   scripts/make_videos.sh <run_dir>
# Inputs (any that exist): frames/chase, frames/head (sim), frames/overlay (ROS overlay node), each with
# stamps.txt (sim time per frame). Runs recorded before stamps.txt existed are taken as 10 Hz, unaligned.
# Outputs: one MP4 per input, demo_side_by_side.mp4 (chase | overlay) and demo_hero.mp4 (1080p chase with the
# overlay in the corner).
set -euo pipefail
source "$(dirname "$0")/common.sh"
RUN="${1:?run dir}"
FFMPEG="$ROS_ENV/bin/ffmpeg"

fps_of() {  # mean frame rate of frames/$1
  local s="$RUN/frames/$1/stamps.txt"
  [[ -s "$s" ]] || { echo 10; return; }
  awk 'NR==1{a=$1} {b=$1} END{if (NR>1 && b>a) printf "%.2f", (NR-1)/(b-a); else print 10}' "$s"
}

for kind in chase head overlay; do
  d="$RUN/frames/$kind"
  [[ -d "$d" ]] || continue
  n=$(find "$d" -name '*.jpg' | wc -l)
  (( n > 0 )) || continue
  fps=$(fps_of "$kind")
  crf=23; [[ $kind == chase ]] && crf=18
  "$FFMPEG" -loglevel error -y -framerate "$fps" -i "$d/%06d.jpg" -c:v libx264 -pix_fmt yuv420p -crf "$crf" \
    -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -movflags +faststart "$RUN/$kind.mp4"
  sngo2_log "$RUN/$kind.mp4 ($n frames, $fps fps, $(du -h "$RUN/$kind.mp4" | cut -f1))"
done

if [[ -f "$RUN/chase.mp4" && -f "$RUN/overlay.mp4" ]]; then
  # The overlay starts when the ROS stack is up, after the chase camera: skip the chase frames before that,
  # or the two halves show different moments.
  off=0
  if [[ -s "$RUN/frames/chase/stamps.txt" && -s "$RUN/frames/overlay/stamps.txt" ]]; then
    off=$(awk -v a="$(head -n 1 "$RUN/frames/chase/stamps.txt")" -v b="$(head -n 1 "$RUN/frames/overlay/stamps.txt")" \
      'BEGIN{d=b-a; printf "%.3f", (d > 0 ? d : 0)}')
  fi
  "$FFMPEG" -loglevel error -y -ss "$off" -i "$RUN/chase.mp4" -i "$RUN/overlay.mp4" -filter_complex \
    "[0:v]scale=-2:540[a];[1:v]scale=-2:540[b];[a][b]hstack=inputs=2:shortest=1" \
    -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "$RUN/demo_side_by_side.mp4"
  "$FFMPEG" -loglevel error -y -ss "$off" -i "$RUN/chase.mp4" -i "$RUN/overlay.mp4" -filter_complex \
    "[0:v]scale=1920:1080:flags=lanczos[a];[1:v]scale=560:420:flags=lanczos,pad=iw+6:ih+6:3:3:white[b];[a][b]overlay=W-w-32:H-h-32:shortest=1" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart "$RUN/demo_hero.mp4"
  sngo2_log "$RUN/demo_side_by_side.mp4, $RUN/demo_hero.mp4 (chase offset ${off}s)"
fi
