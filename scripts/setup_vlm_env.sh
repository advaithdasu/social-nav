#!/usr/bin/env bash
# One-time setup of the SocialNav inference environment, entirely under $WORK:
#   - uv (standalone binary)            -> $WORK/tools/uv
#   - CPython 3.11 (uv-managed)         -> $WORK/cache/uv-python
#   - venv                              -> $WORK/envs/socialnav
#   - SocialNav repo (pinned commit)    -> $WORK/third_party/SocialNav
#   - checkpoint (inference files only) -> $WORK/checkpoints/<SOCIALNAV_CKPT>
#
# Checkpoint source: CKPT_SRC (a local directory to copy from, read-only) or,
# if unset, Hugging Face / ModelScope download.
set -euo pipefail
source "$(dirname "$0")/common.sh"

SOCIALNAV_COMMIT=b958f0683521a024d14d183593750bddac7f75b5
UV_VERSION=0.9.7

mkdir -p "$TOOLS_DIR" "$WORK/envs" "$WORK/third_party" "$WORK/checkpoints"

# ---- uv -----------------------------------------------------------------------
if [[ ! -x "$UV" ]]; then
  sngo2_log "installing uv $UV_VERSION into $TOOLS_DIR"
  curl -fsSL "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" |
    tar xz -C "$TOOLS_DIR" --strip-components=1
fi
"$UV" --version

# ---- SocialNav repo -----------------------------------------------------------
if [[ ! -d "$SOCIALNAV_REPO/.git" ]]; then
  git clone https://github.com/AMAP-EAI/SocialNav.git "$SOCIALNAV_REPO"
fi
git -C "$SOCIALNAV_REPO" checkout -q "$SOCIALNAV_COMMIT"
sngo2_log "SocialNav at $(git -C "$SOCIALNAV_REPO" rev-parse HEAD)"

# ---- venv + deps --------------------------------------------------------------
if [[ ! -x "$VLM_ENV/bin/python" ]]; then
  "$UV" venv --python 3.11 "$VLM_ENV"
fi
# Inference-only subset of SocialNav's requirements.txt (training deps such as
# deepspeed / mpi4py / bitsandbytes / liger_kernel / trl are intentionally left
# out). Versions match a known-good install of the same commit on this machine.
VIRTUAL_ENV="$VLM_ENV" "$UV" pip install \
  -r "$WORK/vlm_server/requirements.txt" \
  -e "$SOCIALNAV_REPO/transformers"

"$VLM_ENV/bin/python" - <<'EOF'
import torch, transformers, diffusers
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      "devices", torch.cuda.device_count())
print("transformers", transformers.__version__, transformers.__file__)
assert "third_party/SocialNav/transformers" in transformers.__file__, "patched transformers not active"
EOF

# ---- checkpoint ---------------------------------------------------------------
NEEDED=(config.json generation_config.json model.safetensors.index.json
        model-00001-of-00002.safetensors model-00002-of-00002.safetensors
        preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt
        added_tokens.json special_tokens_map.json chat_template.jinja)
mkdir -p "$CKPT_DIR"
if [[ -n "${CKPT_SRC:-}" ]]; then
  sngo2_log "copying checkpoint from $CKPT_SRC (read-only source)"
  for f in "${NEEDED[@]}"; do
    [[ -f "$CKPT_DIR/$f" ]] && cmp -s "$CKPT_SRC/$f" "$CKPT_DIR/$f" && continue
    cp "$CKPT_SRC/$f" "$CKPT_DIR/$f"
  done
else
  sngo2_log "downloading checkpoint from ModelScope (zjugyn/$SOCIALNAV_CKPT)"
  for f in "${NEEDED[@]}"; do
    [[ -s "$CKPT_DIR/$f" ]] && continue
    curl -fL --retry 3 -o "$CKPT_DIR/$f" \
      "https://www.modelscope.cn/models/zjugyn/$SOCIALNAV_CKPT/resolve/master/$f"
  done
fi
( cd "$CKPT_DIR" && ls -la && du -sh . )
sngo2_log "VLM env ready"
