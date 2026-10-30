#!/usr/bin/env bash
# Đặt toàn bộ cache Hugging Face vào trong repo này (tanlm/.cache/huggingface).
# Dùng:  source env.sh
# Muốn cố định luôn khi mở terminal mới, thêm dòng này vào ~/.bashrc:
#   source /path/to/ZaloAI/tanlm/env.sh
#
# Muốn dùng cache khác cho riêng shell này:
#   TANLM_HF_HOME=/path/to/cache source env.sh
#
# Lưu ý: infer.py và các model plug-in cũng tự gọi
# configure_hf_environment() trước khi import transformers, nên biến này chỉ
# cần thiết khi chạy các lệnh Hugging Face bên ngoài (huggingface-cli, ...).
# Thư mục .hf_cache/ là cấu hình cũ, không còn được dùng.

_TANLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

export HF_HOME="${TANLM_HF_HOME:-$_TANLM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_XET_CACHE="$HF_HOME/xet"

# Biến cũ, vẫn được một số lib đọc; trỏ về cùng chỗ để không sinh cache thứ 2
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"

mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_ASSETS_CACHE" "$HF_XET_CACHE"

echo "HF_HOME=$HF_HOME"
