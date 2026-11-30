# T03 – Chạy VLU-Net PyTorch gốc làm tham chiếu (Colab GPU)

**Mục tiêu:** Xác nhận checkpoint chạy đúng (PSNR gần paper) và lưu output tham chiếu để so với TFLite/Android.

## Bước làm (`colab/T03_reference.ipynb`)
1. Không dùng `LightningModule.load_from_checkpoint` (phụ thuộc biến global `options` trong `test.py`). Tự dựng:
   ```python
   from net.Final import VLUNet; from net.clip import DA_adapter; import open_clip, torch
   clip, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
   deg = DA_adapter(clip); net = VLUNet(7)
   sd = torch.load('pretrained_ckpt/5task_vlunet.ckpt', map_location='cpu', weights_only=False)['state_dict']
   net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('net.')}, strict=True)
   p = 'model_degradation.'
   print(deg.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=False))
   # thiếu key adapter -> nạp thêm torch.load('pretrained_ckpt/clip_tuned.pth')['learnable_params'] (strict=False), giống test.py
   ```
2. Tiền xử lý giống `utils/dataset_utils_clip.py`: RGB → crop về bội số 16 (`utils.image_utils.crop_img(base=16)`) → ToTensor [0,1]. CLIP input = Resize(224, BICUBIC) → CenterCrop(224) → Normalize(OPENAI mean/std).
3. Suy luận: `d = deg.get_image_features(clip_in); out = net(x, d).clamp(0, 1)` – cả ảnh, GPU, `eval()`, `torch.no_grad()`.
4. PSNR/SSIM so với GT (`utils/val_utils.compute_psnr_ssim`), in bảng theo loại.
5. Lưu output: `PTUDDD_N28/ref_pytorch_full/<loai>/<ten>.png`.
6. Viết `restore_tiled(img, tile=256, overlap=32)` đúng thuật toán T08 (pad reflect, stride 224, trung bình trọng số, cắt về gốc; vector `d` tính 1 lần trên toàn ảnh) → `ref_pytorch_tiled/`. So PSNR full vs tiled.
7. Lưu vector `d` mỗi ảnh ra `.npy` để debug Android.
8. Đưa hàm `restore_tiled` vào `colab/vlu_common.py` để T04 dùng lại.

## Hoàn thành khi
- PSNR mỗi loại hợp lý so với Bảng III (ảnh đã resize nên lệch vài dB là chấp nhận được; lệch > 5 dB → kiểm tra cách nạp key / tiền xử lý).
- Có `ref_pytorch_full/`, `ref_pytorch_tiled/`; bảng PSNR ghi vào NHAT_KY.
