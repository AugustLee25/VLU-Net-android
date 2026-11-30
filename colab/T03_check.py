"""Kiem lai diem yeu cua T03 o KICH THUOC GOC (khong resize):
  1) haze: PSNR tren mau ngau nhien SOTS-outdoor (4 anh test duoc chon theo vat the, khong ngau nhien).
  2) blur: 4 anh GoPro da chon, xem anh te hon input co phai do resize ve 640 khong.
Chay (WSL): ~/vlu/venv-ml/bin/python colab/T03_check.py [so_anh_haze]
"""
import io
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from remotezip import RemoteZip

from vlu_common import ROOT, clip_input, load_models, load_rgb, psnr_ssim, restore_full, restore_tiled, to_uint8, torch_tile_runner

URL = "https://huggingface.co/datasets/desonglll/reside-SOTS/resolve/main/SOTS.zip"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
dev = "cuda" if torch.cuda.is_available() else "cpu"
net, deg = load_models(dev)


def score(inp, gt, tiled=False):
    with torch.no_grad():
        d = deg.get_image_features(clip_input(inp).to(dev))
    x = inp.astype(np.float32) / 255
    # 1280x720 ca anh khong vua 12 GB VRAM -> chia tile (giong app)
    out = to_uint8(restore_tiled(x, torch_tile_runner(net, d)) if tiled else restore_full(net, x, d))
    return psnr_ssim(inp, gt)[0], *psnr_ssim(out, gt)


def crop16(a):  # giong test.py
    h, w = a.shape[:2]
    return a[(h % 16) // 2:h - (h % 16 - (h % 16) // 2), (w % 16) // 2:w - (w % 16 - (w % 16) // 2)]


z = RemoteZip(URL)
names = z.namelist()
hazy = sorted(n for n in names if "outdoor/hazy/" in n and n.lower().endswith((".jpg", ".png")))
gts = {Path(n).stem: n for n in names if re.search(r"outdoor/gt/[^/]+\.(png|jpg)$", n)}
pick = np.random.default_rng(0).choice(len(hazy), N, replace=False)
rgb = lambda m: np.asarray(Image.open(io.BytesIO(z.read(m))).convert("RGB"))
rows = []
for i in sorted(pick):
    inp, gt = rgb(hazy[i]), rgb(gts[Path(hazy[i]).stem.split("_")[0]])
    assert inp.shape == gt.shape, (hazy[i], inp.shape, gt.shape)
    rows.append(score(crop16(inp), crop16(gt)))
a = np.array(rows)
print(f"haze SOTS-outdoor {len(hazy)} anh, mau {N}: input {a[:,0].mean():.2f} dB, restored {a[:,1].mean():.2f} dB / "
      f"{a[:,2].mean():.3f} (min {a[:,1].min():.2f}, max {a[:,1].max():.2f}); paper 30.84/0.980")

dl = Path.home() / "vlu" / "dl-yolo" / "gopro"
for p in sorted((ROOT / "data" / "test_images" / "blur" / "input").glob("*.png")):
    inp_p, gt_p = dl / "input" / p.name, dl / "gt" / p.name
    if not inp_p.exists():
        print("blur: khong co anh goc", p.name)
        continue
    i_db, o_db, _ = score(crop16(load_rgb(inp_p)), crop16(load_rgb(gt_p)), tiled=True)
    print(f"blur goc 1280x720 (tiled) {p.stem}: input {i_db:.2f} -> restored {o_db:.2f} dB")
