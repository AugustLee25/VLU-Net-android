#!/usr/bin/env bash
# Chay trong WSL: bash colab/T03_check.sh [so_anh_haze]
set -eo pipefail
cd "$(dirname "$0")"
~/.local/bin/uv pip install -q --python ~/vlu/venv-ml/bin/python remotezip
~/vlu/venv-ml/bin/python T03_check.py "$@" > /tmp/t03_check.log 2>&1 || echo "exit $?"
tail -12 /tmp/t03_check.log
