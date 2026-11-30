#!/usr/bin/env bash
# Chay lai trong WSL sau khi doi anh test: PSNR PyTorch (T03), TFLite (T04_verify), mAP YOLO (T05).
# bash colab/run_reference.sh   (tao lai anh test: ~/vlu/venv-yolo/bin/python -I colab/make_test_images.py)
set -eo pipefail
cd "$(dirname "$0")"
~/vlu/venv-ml/bin/python T03_reference.py > /tmp/t03.log 2>&1 || { tail -15 /tmp/t03.log; exit 1; }
grep -E "^\| *(loai|haze|rain|noise|blur|lowlight)|blur" /tmp/t03.log | grep -vi warn | cut -c1-200 | tail -14
~/vlu/venv-ml/bin/python T04_verify.py > /tmp/t04v.log 2>&1 || { tail -15 /tmp/t04v.log; exit 1; }
grep -vi -E "warn|XNNPACK|Traceback" /tmp/t04v.log | cut -c1-200 | tail -12
cd ..
~/vlu/venv-yolo/bin/python -I colab/yolo_ref.py 2>&1 | grep -E "^(loai|haze|rain|noise|blur|lowlight|all)"
ls data/ref/tflite_tiled/blur
