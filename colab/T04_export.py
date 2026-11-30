"""T04 - export CLIP image encoder + VLU-Net sang TFLite fp32 (litert-torch), graph 4D cho GPU delegate.
Khong sua file goc cua repo: chi monkeypatch / thay module, moi buoc thay deu doi chieu so hoc.
Chay: ~/vlu/venv-ml/bin/python /mnt/f/PTUDDD/colab/T04_export.py
"""
import os

# lower thang sang op tfl.* (GELU builtin; mac dinh GELU phan ra thanh vhlo.fma -> convert loi)
os.environ["LITERT_TORCH_FULL_TFL_DECOMPS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vlu_common import ROOT, clip_input, load_models, load_rgb, test_pairs

torch.backends.mha.set_fastpath_enabled(False)


# ---------------------------------------------------------------- VLU-Net patches
def gdm_forward(self, x, img, d):
    """GDM goc dung tensor 5D [1,7,C,H,W]; tuong duong 4D."""
    h, w = x.shape[-2:]
    de = torch.softmax(self.linear(d), dim=1)  # [1,7]
    p = self.prompt_param[0]  # [7,pc,ph,pw]
    prompt = (de @ p.reshape(p.shape[0], -1)).reshape(1, p.shape[1], p.shape[2], p.shape[3])
    prompt = F.interpolate(prompt, (h, w), mode="bilinear")
    return x - self.r * self.phit(self.phi(x, prompt) - img)


def layernorm_nchw(x, weight, bias):
    mu = x.mean(1, keepdim=True)
    var = ((x - mu) * (x - mu)).mean(1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * weight.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)


def ln_forward(self, x):  # net.Final.LayerNorm: bo reshape 'b c h w -> b (h w) c'
    return layernorm_nchw(x, self.body.weight, self.body.bias)


def l2norm(x, p=2.0, dim=1, eps=1e-12):
    """= F.normalize(x, dim=dim). F.normalize thanh op L2_NORMALIZATION ma GPU delegate khong ho tro:
    chi 109/2943 op chay tren GPU (thay khi chay tren thiet bi; TFLite Analyzer KHONG bao)."""
    return x * torch.rsqrt(torch.clamp((x * x).sum(dim, keepdim=True), min=eps * eps))


def mdta(self, q, k, v, h, w):
    """Attention theo kenh, TUNG DAU MOT: q,k,v [1, heads*c, h, w]. GPU delegate doi moi tensor batch = 1; dang goc
    [1,head,c,hw] bi converter gop head vao batch ("Batch size mismatch, expected 1 but got ...")."""
    c = q.shape[1] // self.num_heads
    out = []
    for i, t in enumerate(self.temps):
        qi, ki, vi = (x[:, i * c:(i + 1) * c].reshape(1, c, h * w) for x in (q, k, v))
        qi, ki = l2norm(qi, dim=-1), l2norm(ki, dim=-1)
        attn = torch.softmax((qi @ ki.transpose(1, 2)) * t, dim=-1)
        out.append(attn @ vi)
    return self.project_out(torch.cat(out, dim=1).reshape(1, q.shape[1], h, w))


def attn_forward(self, x):
    q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
    return mdta(self, q, k, v, x.shape[-2], x.shape[-1])


def cross_forward(self, x, de):
    q, v = self.qv_dwconv(self.qv(x)).chunk(2, dim=1)
    return mdta(self, q, self.k_dwconv(self.k(de)), v, x.shape[-2], x.shape[-1])


class Unshuffle4D(nn.Module):
    """PixelUnshuffle(2) = depthwise conv 2x2 stride 2, trong so co dinh (converter goc sinh batch=4)."""

    def __init__(self, c):
        super().__init__()
        w = torch.zeros(c * 4, 1, 2, 2)
        for k in range(4):
            w[k::4, 0, k // 2, k % 2] = 1
        self.register_buffer("w", w)
        self.c = c

    def forward(self, x):
        return F.conv2d(x, self.w, stride=2, groups=self.c)


class Shuffle4D(nn.Module):
    """PixelShuffle(2) [c*4 -> c] = transposed conv 2x2 stride 2, trong so co dinh."""

    def __init__(self, c):
        super().__init__()
        w = torch.zeros(c * 4, c, 2, 2)
        for o in range(c):
            for k in range(4):
                w[o * 4 + k, o, k // 2, k % 2] = 1
        self.register_buffer("w", w)

    def forward(self, x):
        return F.conv_transpose2d(x, self.w, stride=2)


def patch_vlunet(net):
    import net.Final as final

    torch.nn.functional.normalize = l2norm  # Attention / CrossAttention goi qua torch.nn.functional
    final.GDM.forward = gdm_forward
    final.Attention.forward = attn_forward
    final.CrossAttention.forward = cross_forward
    for m in net.modules():
        if isinstance(m, (final.Attention, final.CrossAttention)):
            m.temps = [float(t) for t in m.temperature.detach().flatten()]
    final.LayerNorm.forward = ln_forward
    for m in net.modules():
        if isinstance(m, nn.Sequential) and len(m) == 2:
            if isinstance(m[1], nn.PixelShuffle):
                m[1] = Shuffle4D(m[0].out_channels // 4)
            elif isinstance(m[1], nn.PixelUnshuffle):
                m[1] = Unshuffle4D(m[0].out_channels)
    return net


# ---------------------------------------------------------------- CLIP ViT-B/32 dang 4D
def conv1x1(weight, bias=None):
    c = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
    c.weight = nn.Parameter(weight.detach().clone()[:, :, None, None])
    if bias is not None:
        c.bias = nn.Parameter(bias.detach().clone())
    return c


class Block4D(nn.Module):
    def __init__(self, blk):
        super().__init__()
        a = blk.attn
        self.heads, self.dim = a.num_heads, a.embed_dim
        self.ln1, self.ln2 = blk.ln_1, blk.ln_2
        w, b = a.in_proj_weight, a.in_proj_bias
        n = self.dim
        self.q, self.k, self.v = (conv1x1(w[i * n:(i + 1) * n], b[i * n:(i + 1) * n]) for i in range(3))
        self.out = conv1x1(a.out_proj.weight, a.out_proj.bias)
        self.fc1 = conv1x1(blk.mlp.c_fc.weight, blk.mlp.c_fc.bias)
        self.fc2 = conv1x1(blk.mlp.c_proj.weight, blk.mlp.c_proj.bias)

    def forward(self, x):  # [1, C, 1, L]
        c, l = x.shape[1], x.shape[3]
        d = c // self.heads
        y = layernorm_nchw(x, self.ln1.weight, self.ln1.bias)
        q, k, v = self.q(y), self.k(y), self.v(y)  # [1,C,1,L]
        heads = []
        for i in range(self.heads):  # tung dau mot de batch luon = 1 (xem mdta)
            qi, ki, vi = (t[:, i * d:(i + 1) * d].reshape(1, d, l) for t in (q, k, v))
            attn = torch.softmax((qi.transpose(1, 2) @ ki) * (d ** -0.5), dim=-1)  # [1,L,L]
            heads.append(vi @ attn.transpose(1, 2))
        y = torch.cat(heads, dim=1).reshape(1, c, 1, l)
        x = x + self.out(y)
        y = layernorm_nchw(x, self.ln2.weight, self.ln2.bias)
        return x + self.fc2(F.gelu(self.fc1(y)))


class Adapter4D(nn.Module):
    """Adapter 3 lop tren [1,512,1,1]. Dang [1,512] goc sinh ADD/MUL broadcast [1,1,512]x[1,512] (GPU khong ho tro)."""

    def __init__(self, adapter):
        super().__init__()
        self.layers = nn.ModuleList(conv1x1(m.weight, m.bias) if isinstance(m, nn.Linear) else m for m in adapter)

    def forward(self, x):
        for m in self.layers:
            if isinstance(m, nn.Conv2d):
                x = m(x)
            elif isinstance(m, nn.LayerNorm):
                x = layernorm_nchw(x, m.weight, m.bias)
            else:
                assert isinstance(m, nn.GELU), m
                x = F.gelu(x)
        return x


class Clip4D(nn.Module):
    """[1,224,224,3] da normalize -> [1,512] (CLIP visual + adapter)."""

    def __init__(self, deg):
        super().__init__()
        enc = deg.ad_imageEncoder
        v = enc.clip_model.visual
        self.conv1, self.ln_pre, self.ln_post = v.conv1, v.ln_pre, v.ln_post
        self.register_buffer("cls", v.class_embedding.detach().reshape(1, -1, 1, 1))
        self.register_buffer("pos", v.positional_embedding.detach().t()[None, :, None, :])  # [1,C,1,L]
        self.blocks = nn.ModuleList(Block4D(b) for b in v.transformer.resblocks)
        self.proj = conv1x1(v.proj.t())
        self.adapter = Adapter4D(enc.adapter)

    def forward(self, image):
        x = self.conv1(image.permute(0, 3, 1, 2))  # [1,768,7,7]
        x = x.reshape(1, x.shape[1], 1, x.shape[2] * x.shape[3])
        x = torch.cat([self.cls, x], dim=3) + self.pos
        x = layernorm_nchw(x, self.ln_pre.weight, self.ln_pre.bias)
        for blk in self.blocks:
            x = blk(x)
        x = layernorm_nchw(x[:, :, :, :1], self.ln_post.weight, self.ln_post.bias)
        return self.adapter(self.proj(x)).reshape(1, -1)


class VluWrap(nn.Module):
    """image [1,256,256,3] [0,1] NHWC + deg [1,512] -> [1,256,256,3], CHUA clamp.

    Clamp [0,1] nam o phia goi (Kotlin readTile, T04_verify): trong graph no thanh op RELU_0_TO_1,
    op duy nhat GPU delegate khong chay duoc.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, deg):
        return self.net(image.permute(0, 3, 1, 2), deg).permute(0, 2, 3, 1)


def main():
    import litert_torch

    net, deg = load_models("cpu")
    loai, name, inp, _ = next(p for p in test_pairs() if p[0] == "haze")
    rgb = load_rgb(inp)
    tile = torch.from_numpy(rgb[:256, :256].astype(np.float32) / 255)[None]
    clip_nchw = clip_input(rgb)
    with torch.no_grad():
        d0 = deg.get_image_features(clip_nchw)
        y0 = VluWrap(net)(tile, d0)

    # 1) CLIP 4D == goc
    clip4d = Clip4D(deg).eval()
    clip_nhwc = clip_nchw.permute(0, 2, 3, 1).contiguous()
    with torch.no_grad():
        d1 = clip4d(clip_nhwc)
    cos = F.cosine_similarity(d0, d1).item()
    print(f"CLIP4D vs goc: max|diff|={(d0 - d1).abs().max().item():.2e} cos={cos:.7f}")
    assert cos > 0.9999 and (d0 - d1).abs().max().item() < 1e-3

    # 2) VLU-Net patch == goc
    patch_vlunet(net)
    with torch.no_grad():
        y1 = VluWrap(net)(tile, d0)
    diff = (y0 - y1).abs().max().item()
    print(f"VLUNet patch vs goc: max|diff|={diff:.2e}")
    assert diff < 1e-4

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    print("convert CLIP ...", flush=True)
    litert_torch.convert(clip4d, (clip_nhwc,)).export(str(out / "clip_encoder_fp32.tflite"))
    print("convert VLU-Net ...", flush=True)
    litert_torch.convert(VluWrap(net).eval(), (tile, d0)).export(str(out / "vlunet_256_fp32.tflite"))
    # tensor tham chieu cho T04_verify (va debug Android)
    (ROOT / "data" / "ref").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "data" / "ref" / "tile_ref.npz", tile=tile.numpy(), clip=clip_nhwc.numpy(), d=d0.numpy(), y=y0.numpy())
    for f in sorted(out.glob("*.tflite")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
