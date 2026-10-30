#!/usr/bin/env bash
# Đặt toàn bộ cache Hugging Face vào trong repo này (tanlm/.hf_cache).
# Dùng:  source env.sh
# Muốn cố định luôn khi mở terminal mới, thêm dòng này vào ~/.bashrc:
#   source /path/to/ZaloAI/tanlm/env.sh

_TANLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

export HF_HOME="${HF_HOME:-$_TANLM_ROOT/.hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-$HF_HOME/assets}"

# Biến cũ, vẫn được một số lib đọc; trỏ về cùng chỗ để không sinh cache thứ 2
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"

mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_ASSETS_CACHE"

echo "HF_HOME=$HF_HOME"
