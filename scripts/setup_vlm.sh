#!/usr/bin/env bash
# Sets up the Python 3.11 environment for the SocialNav server and downloads the model (about 8 GB). Needs uv.
set -euo pipefail
source "$(dirname "$0")/common.sh"

repo="$ROOT/third_party/SocialNav"
[[ -d "$repo" ]] || git clone https://github.com/AMAP-EAI/SocialNav.git "$repo"
git -C "$repo" checkout -q b958f0683521a024d14d183593750bddac7f75b5

[[ -d "$VLM_ENV" ]] || uv venv --python 3.11 "$VLM_ENV"
VIRTUAL_ENV="$VLM_ENV" uv pip install -r "$ROOT/vlm_server/requirements.txt" -e "$repo/transformers"

mkdir -p "$CHECKPOINT"
for f in config.json generation_config.json model.safetensors.index.json model-00001-of-00002.safetensors \
         model-00002-of-00002.safetensors preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json \
         merges.txt added_tokens.json special_tokens_map.json chat_template.jinja; do
  [[ -s "$CHECKPOINT/$f" ]] && continue
  curl -fL --retry 3 -o "$CHECKPOINT/$f.part" \
    "https://www.modelscope.cn/models/zjugyn/SocialNav-Qwen2.5-VL-SAFE-GRPO/resolve/master/$f"
  mv "$CHECKPOINT/$f.part" "$CHECKPOINT/$f"
done
