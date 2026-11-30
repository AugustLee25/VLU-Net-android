"""Chon do chong lan khi chia tile: PSNR tung loai va so tile voi O = 32/64/96/128.
Chay (WSL): ~/vlu/venv-ml/bin/python colab/T08_overlap.py            # 20 anh test cua du an
            ~/vlu/venv-ml/bin/python colab/T08_overlap.py --heldout  # anh KHAC cua cung tap test (kiem lai lua chon)
"""
import io
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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


HF = "https://huggingface.co/datasets"


def heldout(n=8):
    """n anh moi loai, KHONG trung voi data/test_images; cung tap test, cung cach resize/cat nhu T02."""
    from remotezip import RemoteZip

    used = {loai: {name[:-4] for l, name, _, _ in test_pairs() if l == loai} for loai in LOAI}
    rng = np.random.default_rng(1)
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]
    img = lambda b: Image.open(io.BytesIO(b)).convert("RGB")
    web = lambda u: img(urllib.request.urlopen(u, timeout=120).read())

    def fit(im):  # nhu T02: canh dai > 640 thi thu nho
        s = 640 / max(im.size)
        return np.asarray(im if s >= 1 else im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC))

    z = RemoteZip(f"{HF}/desonglll/reside-SOTS/resolve/main/SOTS.zip")
    gts = {Path(m).stem: m for m in z.namelist() if re.search(r"outdoor/gt/[^/]+\.(png|jpg)$", m)}
    used_ids = {u.split("_")[1] for u in used["haze"]}
    hazy = sorted(m for m in z.namelist() if "outdoor/hazy/" in m and m.endswith((".jpg", ".png"))
                  and Path(m).stem.split("_")[0] not in used_ids)
    for m in pick(hazy):
        yield "haze", fit(img(z.read(m))), fit(img(z.read(gts[Path(m).stem.split("_")[0]])))

    api = "https://huggingface.co/api/datasets/dronefreak/Rain13K/tree/main/test/Rain100L/target"
    names = [Path(f["path"]).name for f in json.load(urllib.request.urlopen(api, timeout=60))]
    base = f"{HF}/dronefreak/Rain13K/resolve/main/test/Rain100L"
    for m in pick(sorted(x for x in names if x[:-4] not in used["rain"])):
        yield "rain", fit(web(f"{base}/input/{m}")), fit(web(f"{base}/target/{m}"))

    base = "https://raw.githubusercontent.com/clausmichele/CBSD68-dataset/master/CBSD68/original_png"
    noise_rng = np.random.default_rng(1)
    for i in pick([i for i in range(68) if f"cbsd68_{i:04d}" not in used["noise"]]):
        gt = fit(web(f"{base}/{i:04d}.png"))
        noisy = np.clip(gt / 255 + noise_rng.normal(0, 25 / 255, gt.shape), 0, 1)
        yield "noise", np.floor(noisy * 255 + 0.5).astype(np.uint8), gt

    z = RemoteZip(f"{HF}/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip")
    sharp = sorted(m for m in z.namelist() if re.search(r"test/[^/]+/sharp/[^/]+\.png$", m) and "__MACOSX" not in m
                   and f"{m.split('/')[-3]}_{Path(m).stem}" not in used["blur"])
    center = lambda im: np.asarray(im.crop((320, 180, 960, 540)))  # cat giua o do phan giai goc
    for m in pick(sharp):
        yield "blur", center(img(z.read(m.replace("/sharp/", "/blur/")))), center(img(z.read(m)))

    z = RemoteZip(f"{HF}/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip")
    high = sorted(m for m in z.namelist() if re.search(r"eval15/high/[^/]+\.png$", m) and "__MACOSX" not in m
                  and f"lol_{Path(m).stem}" not in used["lowlight"])
    for m in pick(high):
        yield "lowlight", fit(img(z.read(m.replace("/high/", "/low/")))), fit(img(z.read(m)))


def pairs():
    if "--heldout" in sys.argv:
        yield from heldout()
    else:
        for loai, _, inp, gt in test_pairs():
            yield loai, load_rgb(inp), load_rgb(gt)


OVERLAPS = [32, 64, 96, 128]
net, deg = load_models("cuda")
res = {(l, o): [] for l in LOAI for o in OVERLAPS}
tiles = {o: 0 for o in OVERLAPS}
count = {}
for loai, rgb, ref in pairs():
    count[loai] = count.get(loai, 0) + 1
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
print("so anh moi loai:", count)
