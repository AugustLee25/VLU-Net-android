#!/usr/bin/env bash
# Chay trong WSL: bash colab/T08_overlap.sh [--heldout]
cd "$(dirname "$0")"
~/vlu/venv-ml/bin/python T08_overlap.py "$@" > /tmp/t08.log 2>&1 || { tail -8 /tmp/t08.log; exit 1; }
tail -9 /tmp/t08.log
