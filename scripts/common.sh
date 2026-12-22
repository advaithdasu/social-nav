# Sourced by the other scripts.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$ROOT/.env" ]]; then
  echo "no .env yet, copy .env.example to .env and edit it first" >&2
  exit 1
fi
set -a
source "$ROOT/.env"
set +a

VLM_ENV="$ROOT/envs/socialnav"
ROS_ENV="$ROOT/envs/ros2_jazzy"
CHECKPOINT="$ROOT/checkpoints/SocialNav-Qwen2.5-VL-SAFE-GRPO"

activate_ros() {
  set +u        # the ROS setup files use unset variables
  eval "$(micromamba shell hook -s bash)"
  micromamba activate "$ROS_ENV"
  if [[ -f "$ROOT/ros2_ws/install/setup.bash" ]]; then source "$ROOT/ros2_ws/install/setup.bash"; fi
  set -u
}
