"""T05: export YOLO11n and YOLO11n-seg to LiteRT (TFLite) fp32 with NHWC image input.
Run (WSL): ~/vlu/venv-yolo/bin/python colab/yolo_export.py
"""
import shutil
from pathlib import Path

import litert_torch
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path.home() / "vlu" / "dl-yolo" / "weights"


class NHWC(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        y = self.model(x.permute(0, 3, 1, 2))
        if isinstance(y, (tuple, list)):  # seg: det [1,116,8400], proto [1,32,160,160] -> NHWC
            return y[0], y[1].permute(0, 2, 3, 1)
        return y


# keep Ultralytics' export preparation, only change the image layout at the final conversion step
_convert = litert_torch.convert
litert_torch.convert = lambda model, args, **kw: _convert(NHWC(model).eval(), (args[0].permute(0, 2, 3, 1),), **kw)

for src, dst in (("yolo11n", "yolo11n_fp32"), ("yolo11n-seg", "yolo11n-seg_fp32")):
    exported = YOLO(str(WEIGHTS / f"{src}.pt")).export(format="litert", imgsz=640)
    shutil.copy(exported, ROOT / "models" / f"{dst}.tflite")
    print("->", ROOT / "models" / f"{dst}.tflite")
