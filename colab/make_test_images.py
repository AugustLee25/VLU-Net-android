"""T02: build data/test_images/<type>/{input,gt}/*.png from public mirrors of the paper's test sets.
Run (WSL): ~/vlu/venv-yolo/bin/python -I colab/make_test_images.py
"""
import json, re, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from remotezip import RemoteZip
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "test_images"
DL = Path.home() / "vlu" / "dl-yolo"
HF = "https://huggingface.co/datasets"
N_PICK, MAX_SIDE = 4, 640


def get(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    return dest


def from_zip(z, member, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(member))
    return dest


# each loader returns [(name, group, gt_path, input_path_getter)]
def rain():
    base = f"{HF}/dronefreak/Rain13K/resolve/main/test/Rain100L"
    api = "https://huggingface.co/api/datasets/dronefreak/Rain13K/tree/main/test/Rain100L/target"
    names = [Path(f["path"]).name for f in json.load(urllib.request.urlopen(api, timeout=60))]
    d = DL / "rain100l"
    return [(Path(n).stem, n, get(f"{base}/target/{n}", d / "gt" / n),
             lambda n=n: get(f"{base}/input/{n}", d / "input" / n)) for n in names], f"{HF}/dronefreak/Rain13K (test/Rain100L)"


def noise():
    base = "https://raw.githubusercontent.com/clausmichele/CBSD68-dataset/master/CBSD68/original_png"
    d = DL / "cbsd68"
    out = []
    for i in range(68):
        n = f"{i:04d}.png"
        gt = get(f"{base}/{n}", d / n)
        out.append((f"cbsd68_{i:04d}", n, gt, None))  # input = gt + noise, made after selection
    return out, "https://github.com/clausmichele/CBSD68-dataset (original_png) + N(0,25/255), np.random.seed(0), per image in saved order"


def zipped(url, tag, gt_re, in_name, step=1, limit=10**9):
    z = RemoteZip(url)  # HF: suffix ranges work; HEAD-based sizing (support_suffix_range=False) does not
    hits = sorted(n for n in z.namelist() if re.search(gt_re, n) and "__MACOSX" not in n)
    d = DL / tag
    out = []
    for m in hits[::step][:limit]:
        in_m, name, group = in_name(m, z)
        out.append((name, group, from_zip(z, m, d / "gt" / (name + Path(m).suffix)),
                    lambda in_m=in_m, name=name: from_zip(z, in_m, d / "input" / (name + Path(in_m).suffix))))
    return out


def haze():
    url = f"{HF}/desonglll/reside-SOTS/resolve/main/SOTS.zip"

    def pair(m, z):
        stem = Path(m).stem
        hazy = sorted(n for n in z.namelist() if "outdoor/hazy/" in n and Path(n).name.startswith(stem + "_"))[0]
        return hazy, f"sots_{Path(hazy).stem}", stem

    return zipped(url, "sots", r"outdoor/gt/[^/]+\.(png|jpg)$", pair, step=3, limit=80), url + " (outdoor)"


def blur():
    url = f"{HF}/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip"

    def pair(m, z):
        seq, frame = m.split("/")[-3], Path(m).stem
        return m.replace("/sharp/", "/blur/"), f"{seq}_{frame}", seq

    return zipped(url, "gopro", r"test/[^/]+/sharp/[^/]+\.png$", pair, step=30), url + " (test)"


def lowlight():
    url = f"{HF}/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip"

    def pair(m, z):
        return m.replace("/high/", "/low/"), f"lol_{Path(m).stem}", m

    return zipped(url, "lol", r"eval15/high/[^/]+\.png$", pair), url + " (eval15)"


def best_crop(model, path, w=640, h=360):
    """GoPro: cat o do phan giai goc, KHONG thu nho (thu nho lam mat do nhoe -> khoi phuc te hon input, xem T03_check.py).
    Chon vung theo so vat the tren anh GT (khong nhin ket qua khoi phuc)."""
    im = Image.open(path).convert("RGB")
    W, H = im.size
    boxes = [(x, y, x + w, y + h) for y in (0, (H - h) // 2, H - h) for x in (0, (W - w) // 2, W - w)]
    return max(boxes, key=lambda b: len(model.predict(im.crop(b), conf=0.5, imgsz=640, verbose=False)[0].boxes))


def fit(path, box=None):
    im = Image.open(path).convert("RGB")
    orig = im.size
    if box:
        im = im.crop(box)
    elif max(orig) > MAX_SIDE:
        s = MAX_SIDE / max(orig)
        im = im.resize((round(orig[0] * s), round(orig[1] * s)), Image.BICUBIC)
    return im, orig


def main():
    model = YOLO(str(DL / "weights" / "yolo11n.pt"))
    lines = ["Anh test T02 (tao boi colab/make_test_images.py). Dem vat the: YOLO11n .pt tren anh GT, conf>=0.5, imgsz 640."]
    for kind, loader in [("rain", rain), ("noise", noise), ("lowlight", lowlight), ("haze", haze), ("blur", blur)]:
        cands, src = loader()
        scored, crops = [], {}
        for name, group, gt, get_in in cands:
            if kind == "blur":
                crops[name] = best_crop(model, gt)
            im, _ = fit(gt, crops.get(name))
            b = model.predict(im, conf=0.5, imgsz=640, verbose=False)[0].boxes
            n = len(b)
            if n:
                # prefer 2..6 objects, then more objects, then higher confidence
                scored.append(((2 <= n <= 6, min(n, 6), float(b.conf.mean())), n,
                               sorted({model.names[int(c)] for c in b.cls}), name, group, gt, get_in))
        scored.sort(key=lambda r: r[0], reverse=True)
        picked, groups = [], set()
        for unique_group in (True, False):  # one per scene first
            for r in scored:
                if len(picked) < N_PICK and r not in picked and not (unique_group and r[4] in groups):
                    picked.append(r)
                    groups.add(r[4])
        for sub in ("input", "gt"):
            (OUT / kind / sub).mkdir(parents=True, exist_ok=True)
            for f in (OUT / kind / sub).glob("*.png"):
                f.unlink()
        rng_seeded = False
        lines.append(f"\n[{kind}] nguon: {src} ; {len(cands)} ung vien, {len(scored)} co vat the")
        for _, n, classes, name, _, gt, get_in in picked:
            gt_im, orig = fit(gt, crops.get(name))
            if get_in is None:
                if not rng_seeded:
                    np.random.seed(0)
                    rng_seeded = True
                a = np.asarray(gt_im, np.float64) / 255
                noisy = np.clip(a + np.random.normal(0, 25 / 255, a.shape), 0, 1)
                in_im = Image.fromarray(np.floor(noisy * 255 + 0.5).astype(np.uint8))
            else:
                in_im, in_orig = fit(get_in(), crops.get(name))
                assert in_orig == orig, f"{name}: input {in_orig} != gt {orig}"
            assert in_im.size == gt_im.size
            gt_im.save(OUT / kind / "gt" / f"{name}.png")
            in_im.save(OUT / kind / "input" / f"{name}.png")
            how = f"cat vung {crops[name]} tu" if name in crops else "resize bicubic tu"
            resized = f" ({how} {orig[0]}x{orig[1]})" if gt_im.size != orig else ""
            lines.append(f"  {name}.png {gt_im.width}x{gt_im.height}{resized}: {n} vat the {classes}")
        print("\n".join(lines[-len(picked) - 1:]), flush=True)
    (OUT / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")  # done marker, written last


if __name__ == "__main__":
    main()
