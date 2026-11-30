#!/usr/bin/env bash
# Moi truong YOLO / anh test (WSL, torch CPU). Chay lai duoc. Sau do:
#   ~/vlu/venv-yolo/bin/python -I colab/make_test_images.py   # T02
#   ~/vlu/venv-yolo/bin/python colab/yolo_export.py           # T05
#   ~/vlu/venv-yolo/bin/python -I colab/yolo_ref.py           # mAP tham chieu
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ~/vlu/venv-yolo ] || uv venv -q -p 3.12 ~/vlu/venv-yolo
uv pip install -q -p ~/vlu/venv-yolo/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "torch==2.14.1+cpu" "torchvision==0.29.1+cpu" ultralytics==8.4.222 litert-torch==0.10.0 \
  ai-edge-litert opencv-python remotezip numpy pillow
