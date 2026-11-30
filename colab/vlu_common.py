"""Dung chung cho T03/T04: nap VLU-Net + CLIP adapter, tiling, tien xu ly CLIP, metric."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
REPO = Path(os.environ.get("VLU_REPO", Path.home() / "vlu" / "VLU-Net"))
sys.path.insert(0, str(REPO))

LOAI = ["haze", "rain", "noise", "blur", "lowlight"]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
T, S = 256, 128  # chong lan T - S = 128, chon theo T08_overlap.py


def load_models(device="cpu", verbose=False):
    """-> (net: VLUNet(7), deg: DA_adapter; deg.get_image_features(x) -> [1,512])."""
    import open_clip  # ban vendored trong repo
    from net.clip import DA_adapter
    from net.Final import VLUNet

    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    deg, net = DA_adapter(clip), VLUNet(7)
    # weights_only=True: khong unpickle doi tuong Python tuy y
    ck = torch.load(ROOT / "weights" / "5task_vlunet.ckpt", map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("net.")}, strict=True)

    # adapter fine-tune da nam trong ckpt (trung clip_tuned.pth) nen nap strict duoc
    p = "model_degradation."
    deg.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
    if verbose:
        from collections import Counter
        print("ckpt keys:", list(ck.keys()))
        print("tien to state_dict:", dict(Counter(k.split(".")[0] for k in sd)))
    return net.eval().to(device), deg.eval().to(device)


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def to_uint8(x):
    return np.floor(np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def clip_input(rgb_u8, mode="bicubic"):
    """uint8 HWC -> float32 [1,3,224,224] da normalize.
    bicubic  = torchvision Resize(224, BICUBIC, antialias) nhu test.py (chuan tham chieu).
    bilinear = mo phong Bitmap.createScaledBitmap(filter=true): bilinear, khong antialias, luong tu 8-bit.
    """
    h, w = rgb_u8.shape[:2]
    nh, nw = (224, int(224 * w / h)) if h <= w else (int(224 * h / w), 224)
    x = torch.from_numpy(rgb_u8.copy()).permute(2, 0, 1)[None].float() / 255
    if (nh, nw) != (h, w):
        x = F.interpolate(x, (nh, nw), mode=mode, align_corners=False, antialias=(mode == "bicubic"))
        if mode == "bilinear":
            x = torch.floor(x.clamp(0, 1) * 255 + 0.5) / 255
    top, left = round((nh - 224) / 2), round((nw - 224) / 2)  # lam tron nua ve so chan (nhu torchvision)
    x = x[:, :, top:top + 224, left:left + 224]
    return (x - torch.from_numpy(MEAN).view(1, 3, 1, 1)) / torch.from_numpy(STD).view(1, 3, 1, 1)


def tile_len(n):
    return T if n <= T else T + math.ceil((n - T) / S) * S


def ramp():
    i = np.arange(T)
    return np.minimum(1.0, (np.minimum(i, T - 1 - i) + 1) / (T - S + 1)).astype(np.float32)


def restore_tiled(img, run_tile):
    """img: float32 HWC [0,1]; run_tile: float32 [256,256,3] -> [256,256,3] da clamp [0,1]."""
    h, w = img.shape[:2]
    hp, wp = tile_len(h), tile_len(w)
    pad = np.pad(img, ((0, hp - h), (0, wp - w), (0, 0)), mode="reflect")
    win = (ramp()[:, None] * ramp()[None, :])[..., None]
    acc = np.zeros((hp, wp, 3), np.float32)
    wsum = np.zeros((hp, wp, 1), np.float32)
    for y in range(0, hp - T + 1, S):
        for x in range(0, wp - T + 1, S):
            acc[y:y + T, x:x + T] += run_tile(pad[y:y + T, x:x + T]) * win
            wsum[y:y + T, x:x + T] += win
    return (acc / wsum)[:h, :w]


def torch_tile_runner(net, d):
    dev = d.device

    def run(tile):
        x = torch.from_numpy(np.ascontiguousarray(tile)).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            return net(x, d).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

    return run


def restore_full(net, img, d):
    """Ca anh mot lan (pad reflect len boi so 8 roi cat lai, giu nguyen kich thuoc)."""
    h, w = img.shape[:2]
    pad = np.pad(img, ((0, -h % 8), (0, -w % 8), (0, 0)), mode="reflect")
    return torch_tile_runner(net, d)(pad)[:h, :w]


def psnr_ssim(a_u8, b_u8):
    return (peak_signal_noise_ratio(b_u8, a_u8, data_range=255),
            structural_similarity(b_u8, a_u8, data_range=255, channel_axis=2))


def test_pairs():
    """[(loai, ten, input_path, gt_path)] theo thu tu co dinh."""
    out = []
    for loai in LOAI:
        base = ROOT / "data" / "test_images" / loai
        for p in sorted((base / "input").glob("*.png")):
            out.append((loai, p.name, p, base / "gt" / p.name))
    return out


def demo():
    rng = np.random.default_rng(0)
    for h, w, n in [(256, 256, 1), (480, 480, 9), (300, 457, 6), (100, 80, 1)]:
        img = rng.random((h, w, 3), np.float32)
        calls = []
        out = restore_tiled(img, lambda t: (calls.append(1), t)[1])
        assert out.shape == img.shape and len(calls) == n, (out.shape, len(calls))
        assert np.abs(out - img).max() < 1e-5
    print("tiling OK")


if __name__ == "__main__":
    demo()
