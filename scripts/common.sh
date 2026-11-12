#!/usr/bin/env bash
# Shared environment for every sngo2 script. Source it, don't execute it.
#   source "$(dirname "$0")/common.sh"
#
# Everything we create is namespaced "sngo2" and lives under $WORK. Caches that
# tools would normally drop into $HOME (~/.cache, ~/.local/share/ov, ~/.nv, ...)
# are redirected into $WORK/cache so cleanup is a single rm -rf.

SNGO2_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK="${WORK:-$(cd "$SNGO2_SCRIPTS/.." && pwd)}"

if [[ ! -f "$WORK/.env" ]]; then
  echo "[sngo2] $WORK/.env missing - run scripts/init_env.sh first" >&2
  return 1 2>/dev/null || exit 1
fi
# GPU picks passed in by a parent script (e.g. into a tmux session) win over .env
_pre_sim_gpu="${SIM_GPU:-}"; _pre_vlm_gpu="${VLM_GPU:-}"
set -a
# shellcheck disable=SC1091
source "$WORK/.env"
set +a
[[ -n "$_pre_sim_gpu" ]] && SIM_GPU="$_pre_sim_gpu"
[[ -n "$_pre_vlm_gpu" ]] && VLM_GPU="$_pre_vlm_gpu"

export SNGO2_PREFIX=sngo2
export LOG_DIR="$WORK/logs"
export RUN_DIR="$WORK/logs/run"          # pid files of things we started
mkdir -p "$LOG_DIR" "$RUN_DIR"

# ---- cache redirection (keep $HOME and /tmp clean) ---------------------------
export XDG_CACHE_HOME="$WORK/cache/xdg_cache"
export XDG_DATA_HOME="$WORK/cache/xdg_data"
export XDG_CONFIG_HOME="$WORK/cache/xdg_config"
export CUDA_CACHE_PATH="$WORK/cache/cuda"
export HF_HOME="$WORK/cache/hf"
export TORCH_HOME="$WORK/cache/torch"
export TRITON_CACHE_DIR="$WORK/cache/triton"
export PIP_CACHE_DIR="$WORK/cache/pip"
export UV_CACHE_DIR="$WORK/cache/pip/uv"
export UV_PYTHON_INSTALL_DIR="$WORK/cache/uv-python"
export MAMBA_ROOT_PREFIX="$WORK/cache/mamba"
export CONDA_PKGS_DIRS="$WORK/cache/mamba/pkgs"
export MPLCONFIGDIR="$WORK/cache/mpl"
export ROS_HOME="$WORK/logs/ros"
export ROS_LOG_DIR="$WORK/logs/ros/log"
export TMPDIR="$WORK/cache/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_CONFIG_HOME" "$CUDA_CACHE_PATH" \
         "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$PIP_CACHE_DIR" "$MAMBA_ROOT_PREFIX" \
         "$MPLCONFIGDIR" "$ROS_LOG_DIR" "$TMPDIR"

# ---- tool locations -----------------------------------------------------------
export TOOLS_DIR="$WORK/tools"
export UV="$TOOLS_DIR/uv"
export MICROMAMBA="$TOOLS_DIR/micromamba"
export VLM_ENV="$WORK/envs/socialnav"           # Python 3.11 venv for the model server
export ROS_ENV="$WORK/envs/ros2_jazzy"          # RoboStack ROS 2 Jazzy (conda prefix)
export ISAAC_PY="$ISAACSIM_VENV/bin/python"
export SOCIALNAV_REPO="$WORK/third_party/SocialNav"
export CKPT_DIR="$WORK/checkpoints/$SOCIALNAV_CKPT"

sngo2_log() { echo "[sngo2 $(date +%H:%M:%S)] $*"; }

# Pick the GPU with the most free memory, optionally excluding one index.
#   sngo2_pick_gpu [exclude_index]
sngo2_pick_gpu() {
  local exclude="${1:-}"
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
    awk -F', ' -v ex="$exclude" '$1 != ex {print $2, $1}' | sort -rn | head -1 | awk '{print $2}'
}

sngo2_gpu_free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '
}

# Resolve SIM_GPU / VLM_GPU ("auto" -> live pick). Sim gets the emptiest GPU,
# the VLM gets the emptiest of the rest.
sngo2_resolve_gpus() {
  if [[ "${SIM_GPU}" == "auto" ]]; then SIM_GPU="$(sngo2_pick_gpu)"; fi
  if [[ "${VLM_GPU}" == "auto" ]]; then VLM_GPU="$(sngo2_pick_gpu "$SIM_GPU")"; fi
  export SIM_GPU VLM_GPU
}

# Environment for the ROS 2 (RoboStack Jazzy) side. Call in a subshell or a
# script; it activates the conda prefix without touching ~/.bashrc.
sngo2_ros_env() {
  set +u
  eval "$("$MICROMAMBA" shell hook -s bash)"
  micromamba activate "$ROS_ENV"
  if [[ -f "$WORK/ros2_ws/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$WORK/ros2_ws/install/setup.bash"
  fi
  export ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_LOCALHOST_ONLY RMW_IMPLEMENTATION
}

# Environment for Isaac Sim's bundled ROS 2 Jazzy libs (must be set before the
# process starts; see Isaac Sim ros2-bridge docs).
sngo2_isaac_ros_env() {
  local ext="$ISAACSIM_VENV/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy"
  export ROS_DISTRO=jazzy
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  export LD_LIBRARY_PATH="$ext/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_LOCALHOST_ONLY
  export OMNI_KIT_ACCEPT_EULA=YES
  export ACCEPT_EULA=Y
  export PRIVACY_CONSENT=Y
  # Kit writes logs/pycache to ~/.nvidia-omniverse regardless of XDG_*; give the Isaac
  # process its own HOME inside $WORK so nothing lands in the shared account's home.
  export HOME="$WORK/cache/isaac_home"
  mkdir -p "$HOME"
}

# Start a detached tmux session named sngo2-<name> running a command; output
# goes to $LOG_DIR/<name>.log.   sngo2_tmux <name> <command string>
sngo2_tmux() {
  local short="$1"; shift
  local name="$SNGO2_PREFIX-$short" log="$LOG_DIR/$short.log"
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "[sngo2] tmux session $name already exists" >&2; return 1
  fi
  # Write the command to a script so redirection covers all of it (incl. && chains).
  local script="$RUN_DIR/$short.sh"
  printf '#!/usr/bin/env bash\n%s\n' "$*" > "$script"
  chmod +x "$script"
  tmux new-session -d -s "$name" "bash '$script' >> '$log' 2>&1; echo \"[sngo2] exited with \$?\" >> '$log'"
  sngo2_log "started tmux session $name (log: $log)"
}

sngo2_have_session() { tmux has-session -t "$SNGO2_PREFIX-$1" 2>/dev/null; }
