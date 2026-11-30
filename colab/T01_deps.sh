#!/usr/bin/env bash
# T01 - cai thu vien vao venv ML (KHONG dung requirements.txt goc cua repo).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
uv pip install -p ~/vlu/venv-ml/bin/python \
  litert-torch torch torchvision einops ftfy regex tqdm timm huggingface_hub scikit-image pillow numpy
~/vlu/venv-ml/bin/python -c "import torch,torchvision,litert_torch; print('torch',torch.__version__,'tv',torchvision.__version__,'cuda',torch.cuda.is_available())"
uv pip list -p ~/vlu/venv-ml/bin/python 2>/dev/null | grep -iE "^(torch|torchvision|litert|ai-edge|numpy|torchao) "
df -h / | tail -1; du -sh ~/vlu/venv-ml
