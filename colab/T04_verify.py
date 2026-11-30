"""T04 - doi chieu TFLite voi PyTorch (1 tile + CLIP), roi chay tflite tiled tren toan bo anh test.
Chay sau T03_reference.py va T04_export.py:  ~/vlu/venv-ml/bin/python /mnt/f/PTUDDD/colab/T04_verify.py
"""
import time
from collections import defaultdict

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

from vlu_common import ROOT, clip_input, load_rgb, psnr_ssim, restore_tiled, test_pairs, to_uint8


def load(name):
    it = Interpreter(model_path=str(ROOT / "models" / name), num_threads=8)
    it.allocate_tensors()
    for kind, det in (("in ", it.get_input_details()), ("out", it.get_output_details())):
        for t in det:
            print(f"{name} {kind} index={t['index']} shape={t['shape'].tolist()} {t['dtype'].__name__} name={t['name']}")
    return it


def run(it, *arrays):
    """map input theo SHAPE, khong theo thu tu."""
    det = it.get_input_details()
    for a in arrays:
        t = next(t for t in det if tuple(t["shape"]) == a.shape)
        it.set_tensor(t["index"], np.ascontiguousarray(a, np.float32))
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


clip_it, vlu_it = load("clip_encoder_fp32.tflite"), load("vlunet_256_fp32.tflite")

ref = np.load(ROOT / "data" / "ref" / "tile_ref.npz")
d = run(clip_it, ref["clip"])
y = run(vlu_it, ref["tile"], ref["d"])
cos = float((d * ref["d"]).sum() / np.linalg.norm(d) / np.linalg.norm(ref["d"]))
mse = float(np.mean((y - ref["y"]) ** 2))
psnr = 10 * np.log10(1 / mse)
print(f"TILE tflite vs torch: PSNR={psnr:.2f} dB (nguong >45) max|diff|={np.abs(y - ref['y']).max():.2e}; "
      f"CLIP cosine={cos:.6f} (nguong >0.999)")
assert psnr > 45 and cos > 0.999

res = defaultdict(list)
times = []
for loai, name, inp, gt in test_pairs():
    x8, g8 = load_rgb(inp), load_rgb(gt)
    deg = run(clip_it, clip_input(x8).permute(0, 2, 3, 1).numpy().copy())

    def tile_fn(tile):
        t0 = time.time()
        out = run(vlu_it, tile[None], deg)[0].clip(0, 1)  # model khong tu clamp (nhu app)
        times.append(time.time() - t0)
        return out

    out = to_uint8(restore_tiled(x8.astype(np.float32) / 255, tile_fn))
    d_out = ROOT / "data" / "ref" / "tflite_tiled" / loai
    d_out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(d_out / name)
    torch_img = load_rgb(ROOT / "data" / "ref" / "pytorch_tiled" / loai / name)
    p_tfl, p_torch = psnr_ssim(out, g8), psnr_ssim(torch_img, g8)
    maxd = int(np.abs(out.astype(int) - torch_img.astype(int)).max())
    res[loai].append((psnr_ssim(x8, g8)[0], p_torch[0], p_tfl[0], p_tfl[1], maxd))
    print(f"{loai}/{name} torch={p_torch[0]:.3f} tflite={p_tfl[0]:.3f} maxdiff8bit={maxd}", flush=True)

lines = ["| loai | n | PSNR input | PSNR pytorch_tiled | PSNR/SSIM tflite_tiled | max |dPSNR| | max diff 8-bit |",
         "|---|---|---|---|---|---|---|"]
worst = 0.0
for loai, rows in res.items():
    m = np.mean(rows, axis=0)
    dp = max(abs(r[1] - r[2]) for r in rows)
    worst = max(worst, dp)
    lines.append(f"| {loai} | {len(rows)} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f}/{m[3]:.3f} | {dp:.3f} | {max(r[4] for r in rows)} |")
table = "\n".join(lines)
(ROOT / "data" / "ref" / "psnr_tflite.md").write_text(table + "\n")
print(table)
print(f"worst |dPSNR| = {worst:.4f} dB (nguong 0.05); tile CPU 8 luong: mean {np.mean(times):.2f}s, n={len(times)}")
assert worst <= 0.05
(ROOT / "data" / "ref" / "DONE.txt").write_text("pytorch_full, pytorch_tiled, tflite_tiled da xong\n")
