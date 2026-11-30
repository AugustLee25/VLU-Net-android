"""Chon do chong lan khi chia tile: PSNR tung loai va so tile voi O = 32/64/96/128.
Chay (WSL): ~/vlu/venv-ml/bin/python colab/T08_overlap.py
"""
import math

import numpy as np
import torch

from vlu_common import (LOAI, T, clip_input, load_models, load_rgb, psnr_ssim, test_pairs, to_uint8,
                        torch_tile_runner)


def restore(img, run, overlap):
    s = T - overlap
    h, w = img.shape[:2]
    tl = lambda n: T if n <= T else T + math.ceil((n - T) / s) * s
    pad = np.pad(img, ((0, tl(h) - h), (0, tl(w) - w), (0, 0)), mode="reflect")
    i = np.arange(T)
    ramp = np.minimum(1.0, (np.minimum(i, T - 1 - i) + 1) / (overlap + 1)).astype(np.float32)
    win = (ramp[:, None] * ramp[None, :])[..., None]
    acc, wsum, n = np.zeros(pad.shape, np.float32), np.zeros(pad.shape[:2] + (1,), np.float32), 0
    for y in range(0, tl(h) - T + 1, s):
        for x in range(0, tl(w) - T + 1, s):
            acc[y:y + T, x:x + T] += run(pad[y:y + T, x:x + T]) * win
            wsum[y:y + T, x:x + T] += win
            n += 1
    return (acc / wsum)[:h, :w], n


OVERLAPS = [32, 64, 96, 128]
net, deg = load_models("cuda")
res = {(l, o): [] for l in LOAI for o in OVERLAPS}
tiles = {o: 0 for o in OVERLAPS}
for loai, name, inp, gt in test_pairs():
    rgb, ref = load_rgb(inp), load_rgb(gt)
    with torch.no_grad():
        run = torch_tile_runner(net, deg.get_image_features(clip_input(rgb).cuda()))
    for o in OVERLAPS:
        out, n = restore(rgb.astype(np.float32) / 255, run, o)
        res[loai, o].append(psnr_ssim(to_uint8(out), ref))
        tiles[o] += n
print("loai     " + "  ".join(f"O={o:<3}      " for o in OVERLAPS))
for l in LOAI + ["tat_ca"]:
    cells = []
    for o in OVERLAPS:
        v = np.array(res[l, o] if l != "tat_ca" else [x for k in LOAI for x in res[k, o]])
        cells.append(f"{v[:, 0].mean():.2f}/{v[:, 1].mean():.3f}")
    print(f"{l:8} " + "  ".join(cells))
print("so tile  " + "  ".join(f"{tiles[o]:<11}" for o in OVERLAPS))
