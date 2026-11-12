#!/usr/bin/env bash
# Create $WORK/.env from .env.example (once). Picks a random ROS_DOMAIN_ID in 40-99.
set -euo pipefail
WORK="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "$WORK/.env" ]]; then
  echo ".env already exists:"; grep -E '^(ROS_DOMAIN_ID|SIM_GPU|VLM_GPU|VLM_PORT)=' "$WORK/.env"; exit 0
fi
dom=$(( 40 + RANDOM % 60 ))
sed -e "s|^WORK=.*|WORK=$WORK|" -e "s|__RANDOM__|$dom|" "$WORK/.env.example" > "$WORK/.env"
echo "wrote $WORK/.env (ROS_DOMAIN_ID=$dom)"
