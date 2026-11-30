"""T03 - chay PyTorch goc lam tham chieu (full + tiled), do PSNR/SSIM, so CLIP bicubic vs bilinear.
Chay: ~/vlu/venv-ml/bin/python /mnt/f/PTUDDD/colab/T03_reference.py
"""
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from vlu_common import (ROOT, clip_input, load_models, load_rgb, psnr_ssim, restore_full,
                        restore_tiled, test_pairs, to_uint8, torch_tile_runner)

dev = "cuda" if torch.cuda.is_available() else "cpu"
net, deg = load_models(dev, verbose=True)
ref = ROOT / "data" / "ref"
res = defaultdict(list)  # loai -> [(psnr_in, psnr_full, ssim_full, psnr_tiled, ssim_tiled, psnr_tiled_bil, cos)]


def save(kind, loai, name, img):
    d = ref / kind / loai
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(d / name)


for loai, name, inp, gt in test_pairs():
    x8, g8 = load_rgb(inp), load_rgb(gt)
    assert x8.shape == g8.shape, f"{loai}/{name}: {x8.shape} != {g8.shape}"
    x = x8.astype(np.float32) / 255
    with torch.no_grad():
        d = deg.get_image_features(clip_input(x8).to(dev))
        d_bil = deg.get_image_features(clip_input(x8, "bilinear").to(dev))
    full = to_uint8(restore_full(net, x, d))
    tiled = to_uint8(restore_tiled(x, torch_tile_runner(net, d)))
    tiled_bil = to_uint8(restore_tiled(x, torch_tile_runner(net, d_bil)))
    save("pytorch_full", loai, name, full)
    save("pytorch_tiled", loai, name, tiled)
    (ref / "clip_vec" / loai).mkdir(parents=True, exist_ok=True)
    np.save(ref / "clip_vec" / loai / name.replace(".png", ".npy"), d.cpu().numpy())
    cos = torch.nn.functional.cosine_similarity(d, d_bil).item()
    row = (psnr_ssim(x8, g8)[0], *psnr_ssim(full, g8), *psnr_ssim(tiled, g8), psnr_ssim(tiled_bil, g8)[0], cos)
    res[loai].append(row)
    print(f"{loai}/{name} {x8.shape[1]}x{x8.shape[0]} in={row[0]:.2f} full={row[1]:.2f} tiled={row[3]:.2f} "
          f"tiledBil={row[5]:.2f} cos={cos:.4f}", flush=True)

lines = ["| loai | n | PSNR input | PSNR/SSIM full | PSNR/SSIM tiled | PSNR tiled (CLIP bilinear) | cos min |",
         "|---|---|---|---|---|---|---|"]
for loai, rows in res.items():
    m = np.mean(rows, axis=0)
    lines.append(f"| {loai} | {len(rows)} | {m[0]:.2f} | {m[1]:.2f}/{m[2]:.3f} | {m[3]:.2f}/{m[4]:.3f} | {m[5]:.2f} "
                 f"| {min(r[6] for r in rows):.4f} |")
table = "\n".join(lines)
(ref / "psnr_pytorch.md").write_text(table + "\n")
print(table)
