#!/usr/bin/env bash
# T04 trong WSL: export CLIP + VLU-Net roi doi chieu voi PyTorch.  bash colab/T04_run.sh
set -o pipefail
cd "$(dirname "$0")"
~/vlu/venv-ml/bin/python T04_export.py > /tmp/t04.log 2>&1 || { tail -15 /tmp/t04.log; exit 1; }
grep -E "vs goc|tflite [0-9]" /tmp/t04.log | cut -c1-160
~/vlu/venv-ml/bin/python T04_verify.py > /tmp/t04v.log 2>&1 || { tail -15 /tmp/t04v.log; exit 1; }
grep -E "worst|PSNR\(|cos|dB \(|^\| (haze|rain|noise|blur|lowlight)" /tmp/t04v.log | grep -vi warn | cut -c1-160 | head -14
