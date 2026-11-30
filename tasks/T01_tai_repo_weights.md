# T01 – Tải repo VLU-Net và pretrained weights (Colab)

**Mục tiêu:** Trên Colab có repo + `5task_vlunet.ckpt` + `clip_tuned.pth`, lưu bền trên Google Drive để các task sau không phải tải lại.

## Bước làm (notebook `colab/T01_setup.ipynb`)
1. Mount Google Drive, tạo `/content/drive/MyDrive/PTUDDD_N28/`.
2. `git clone https://github.com/xianggkl/VLU-Net.git` vào thư mục đó.
3. Tải weights (6.1 GB): `pip install gdown && gdown 1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P -O pretrained_ckpt.7z`
   - Bị giới hạn quota → thử lại sau, hoặc "Add shortcut to Drive" rồi copy, nếu vẫn không được thì báo thầy (Drive của thầy không có VLU-Net).
4. Giải nén: `apt-get install -y p7zip-full && 7z x pretrained_ckpt.7z -oVLU-Net/` → phải có `VLU-Net/pretrained_ckpt/`.
5. Liệt kê file + kích thước. Mở `5task_vlunet.ckpt` bằng `torch.load(path, map_location='cpu', weights_only=False)`: in `ckpt.keys()`, đếm key trong `ckpt['state_dict']` theo tiền tố (`net.`, `model_degradation.` …).
6. Thư viện tối thiểu (KHÔNG dùng `requirements.txt` gốc – quá nặng, có detectron2/mamba): `pip install einops ftfy regex timm`. Torch/torchvision dùng bản có sẵn của Colab. Dùng `open_clip` vendored trong repo (thêm repo vào `sys.path`, chạy từ thư mục repo).

## Hoàn thành khi
- Có `pretrained_ckpt/5task_vlunet.ckpt` và `pretrained_ckpt/clip_tuned.pth` trên Drive.
- `NHAT_KY.md` ghi danh sách file ckpt, các tiền tố key và số lượng key mỗi tiền tố.

## Lưu ý
- Model 5 loại: `5task_vlunet.ckpt`, `de_dim=7` (lệnh test gốc `--task NHRBL --de_dim 7`).
- CLIP backbone: `open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')` – lần đầu tự tải từ HuggingFace.
