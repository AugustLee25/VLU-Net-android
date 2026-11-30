#!/usr/bin/env bash
# T01 - moi truong ML chay local trong WSL (thay cho Colab). Chay lai duoc.
#   wsl -d Ubuntu -- bash /mnt/f/PTUDDD/colab/T01_setup.sh
# Weights tai phia Windows:  uvx gdown 1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P -O weights/pretrained_ckpt.7z
#   cd weights && 7z e pretrained_ckpt.7z -o. 5task_vlunet.ckpt clip_tuned.pth -r
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/vlu
[ -d ~/vlu/VLU-Net ] || git clone -q https://github.com/xianggkl/VLU-Net.git ~/vlu/VLU-Net
git -C ~/vlu/VLU-Net log -1 --format='VLU-Net %h %ad' --date=short
[ -d ~/vlu/venv-ml ] || uv venv -q -p 3.12 ~/vlu/venv-ml
~/vlu/venv-ml/bin/python --version
