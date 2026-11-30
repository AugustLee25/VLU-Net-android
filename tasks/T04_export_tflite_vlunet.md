# T04 – Export CLIP encoder và VLU-Net sang TFLite fp32 (Colab GPU)

**Mục tiêu:** `clip_encoder_fp32.tflite` và `vlunet_256_fp32.tflite`, NHWC, fp32, khớp PyTorch.

## Bước làm (`colab/T04_export.ipynb`, dùng lại model + `vlu_common.py` của T03)
1. **Vá `GDM.forward` sang 4D** (bắt buộc cho GPU delegate; không sửa file gốc, monkeypatch):
   ```python
   import net.Final as F_, torch.nn.functional as Fn
   def gdm_forward(self, x, img, d):
       b, c, h, w = x.shape
       de = torch.softmax(self.linear(d), dim=1)                 # [1,7]
       P = self.prompt_param[0]                                   # [7,pc,ph,pw]
       prompt = (de @ P.reshape(P.shape[0], -1)).reshape(1, *P.shape[1:])
       prompt = Fn.interpolate(prompt, (h, w), mode='bilinear')
       return x - self.r * self.phit(self.phi(x, prompt) - img)
   F_.GDM.forward = gdm_forward
   ```
   Trước khi vá, lưu output gốc của 1 tile; sau khi vá so lại: `max|diff| < 1e-4`.
2. Wrapper NHWC:
   ```python
   class VluWrap(nn.Module):          # image [1,256,256,3] in [0,1], deg [1,512] -> [1,256,256,3]
       def forward(self, image, deg):
           return net(image.permute(0, 3, 1, 2), deg).clamp(0, 1).permute(0, 2, 3, 1)
   class ClipWrap(nn.Module):         # [1,224,224,3] đã normalize -> [1,512]
       def forward(self, x): return deg_model.get_image_features(x.permute(0, 3, 1, 2))
   ```
3. Convert bằng **ai-edge-torch** (`pip install ai-edge-torch`; nếu gói đã đổi tên – kiểm tra PyPI – dùng tên mới):
   `ai_edge_torch.convert(VluWrap().eval(), (torch.rand(1,256,256,3), torch.rand(1,512))).export('vlunet_256_fp32.tflite')`; tương tự ClipWrap. **Không quantize** (yêu cầu fp32).
   - Fallback nếu lỗi: `torch.onnx.export(..., opset_version=17)` → `onnx2tf -i model.onnx -o out` → lấy `*_float32.tflite`. Giữ input NHWC.
   - `einops.rearrange` gây lỗi → thay bằng `reshape/permute` trong monkeypatch `Attention.forward`/`CrossAttention.forward`.
4. Kiểm chứng `tf.lite.Interpreter` (CPU Colab) trên 1 tile thật + CLIP ảnh thật: PSNR(tflite vs torch) > 45 dB; cosine(deg) > 0.999.
5. Tương thích GPU: `tf.lite.experimental.Analyzer.analyze(model_path=..., gpu_compatibility=True)`; ghi op không tương thích (nếu có).
6. Chạy bộ ảnh test bằng TFLite + `restore_tiled` → `ref_tflite_tiled/`; PSNR ≈ `ref_pytorch_tiled` (±0.05 dB).
7. Thử resize CLIP bằng **bilinear** (Android dùng `Bitmap.createScaledBitmap`): nếu cosine và PSNR cuối chênh không đáng kể → Android dùng bilinear; ghi kết luận.
8. Tải 2 file về `F:\PTUDDD\models\`; ghi kích thước file, tên/index/shape/dtype input & output (`get_input_details()/get_output_details()`) vào NHAT_KY.

## Hoàn thành khi
- 2 file .tflite fp32 đúng shape như README mục 3.2; ngưỡng ở bước 1, 4, 6 đạt; kết quả Analyzer ghi vào NHAT_KY.

## Lưu ý
- Thứ tự input trong tflite có thể bị đảo (deg trước image) → ghi rõ index để Android map đúng.
- CLIP ViT-B/32 fp32 ≈ 350 MB, VLU-Net ≈ 140 MB là bình thường.
