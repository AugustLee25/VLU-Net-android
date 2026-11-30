# Kế hoạch ban đầu – BTL Phát triển Ứng dụng Di động, Nhóm 28

> Tài liệu lập trước khi làm. Những điểm đã đổi khi thực hiện: chạy local trong WSL thay Colab; tiling chồng lấn 128 px (không phải 32); CLIP trên Android dùng bicubic anti-alias; ảnh blur cắt ở độ phân giải gốc. Số liệu và hướng dẫn hiện hành xem `README.md`; nhật ký xem `tasks/NHAT_KY.md`.

**Đề tài:** Ứng dụng Android khôi phục ảnh "All-in-One" bằng mô hình **VLU-Net** chạy on-device (TFLite fp32), đánh giá chất lượng khôi phục bằng **YOLO** (Object Detection + Instance Segmentation) và benchmark tốc độ GPU / GPU+CPU / CPU.

| | |
|---|---|
| Nhóm | **ID_Nhom = 28** (theo sheet của thầy) |
| Mô hình | VLU-Net [153] – Bảng III của survey *A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends* |
| Paper | *Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks*, CVPR 2025 (Zeng, Wang, Chen, Su, Liu) – arXiv 2503.16930 |
| Code gốc | https://github.com/xianggkl/VLU-Net (branch `master`) |
| Weights gốc | https://drive.google.com/file/d/1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P/view – file `pretrained_ckpt.7z` (6.1 GB, công khai) |
| Drive của thầy | (link nội bộ lớp, không đưa lên repo công khai) – checkpoint cho 3 mô hình đánh dấu [*] (DCPT_Restormer/NafNet/Swinir), **không phải VLU-Net**; chỉ tham khảo |
| Nền tảng | Android 10+ (minSdk 29), Kotlin + Jetpack Compose, LiteRT (TensorFlow Lite) |

---

## 1. Kết quả kiểm tra ban đầu (đã xác minh 30/11/2026)

- ✅ **Repo GitHub tồn tại và có code đầy đủ**: `net/Final.py` (kiến trúc VLUNet), `net/clip.py` (CLIP adapter), `test.py`, `train.py`, `open_clip/` (bản vendored), `utils/`.
- ✅ **Pretrained weights có sẵn và tải được công khai**: `pretrained_ckpt.7z` 6.1 GB trên Google Drive. Theo README repo, bên trong có:
  - `5task_vlunet.ckpt` ← **dùng cái này** (5 loại suy giảm, `de_dim=7`)
  - `3task_vlunet.ckpt`, `single_*_vlunet.ckpt`
  - `clip_tuned.pth` (adapter CLIP đã fine-tune)
- ➡️ **Không cần báo thầy đổi mô hình.** Nếu file 7z không tải được (lỗi/quota kéo dài) → báo thầy; Drive của thầy chỉ có checkpoint cho các mô hình [*], không có VLU-Net.

Số liệu paper/survey (Bảng III, Setting 2 – 5 suy giảm, PSNR/SSIM):

| Dehazing SOTS | Deraining Rain100L | Denoising BSD68 σ=25 | Deblurring GoPro | Low-light LOL | Trung bình |
|---|---|---|---|---|---|
| 30.84/0.980 | 38.54/0.982 | 31.43/0.891 | 27.46/0.840 | 22.29/0.833 | 30.11/0.905 |

Số tham số: **35M (VLU-Net) + 88M (CLIP ViT-B/32 image encoder)**.

---

## 2. Yêu cầu của thầy (tóm tắt)

1. Tìm GitHub + pretrained weights của mô hình được giao. Không có thì báo thầy đổi (đã có → bỏ qua).
2. Xây dựng ứng dụng **Android (tối thiểu Android 10)** chạy mô hình để khôi phục ảnh cho **cả 5 loại suy giảm**: haze, rain, noise, blur, low-light. Dùng **một số ảnh test mỗi loại** lấy từ tập test trong paper.
3. Đánh giá ảnh khôi phục bằng **YOLO**, hai thao tác **độc lập**: **segmentation** và **object detection**; so sánh **mAP trước/sau** khôi phục. **Tất cả chạy trên Android.**
4. Chuyển mô hình sang **TFLite fp32**, đầu vào **256×256** (được dùng Colab GPU để convert).
5. Ảnh lớn hơn 256×256: **chia tile 256×256 → khôi phục từng tile → ghép lại đúng kích thước gốc → hiển thị**.
6. Benchmark 3 trường hợp: **toàn GPU**, **một phần GPU/CPU**, **toàn CPU**; **warm-up 5 lần, lấy trung bình 50 lần**; hiển thị thời gian trong app.
7. Nộp **trước kỳ thi cuối kỳ 7 ngày**: file zip source code, link chia sẻ APK, một số ảnh test, đặt trong thư mục Teams **tên theo ID nhóm (28)**; tùy chọn thêm file txt hướng dẫn sử dụng.

---

## 3. Hiểu mô hình VLU-Net (đủ để convert và chạy trên Android)

### 3.1 Luồng suy luận gốc (`test.py`)

```
ảnh suy giảm x (RGB, [0,1], NCHW, kích thước bội số 16)
   │
   ├─► CLIP branch:  Resize(224, bicubic) → CenterCrop(224) → Normalize(OpenAI mean/std)
   │                 → open_clip ViT-B-32 (laion2b_s34b_b79k).encode_image → adapter MLP 3 lớp
   │                 → vector suy giảm d ∈ R^512
   │
   └─► VLUNet(de_dim=7)(x, d)  → ảnh khôi phục (= output + x, residual)
```

- OpenAI mean = `[0.48145466, 0.4578275, 0.40821073]`, std = `[0.26862954, 0.26130258, 0.27577711]`.
- VLUNet là U-Net 4 tầng kiểu Restormer (channel attention MDTA, GDFN, PixelShuffle/Unshuffle), mỗi tầng là một bước **Proximal Gradient Descent** (module `GDM`) trong đó vector `d` qua `Linear(512→7) + softmax` để trộn 7 "prompt" học được.
- Kích thước vào phải chia hết cho 8 (3 lần downsample) → 256 thoả mãn.

### 3.2 Chiến lược trên Android: **2 model TFLite**

| Model | Input | Output | Ghi chú |
|---|---|---|---|
| `clip_encoder_fp32.tflite` | `[1,224,224,3]` NHWC float32 đã normalize | `[1,512]` | Chạy **1 lần cho cả ảnh** (đúng như code gốc: CLIP nhìn toàn ảnh) |
| `vlunet_256_fp32.tflite` | `image [1,256,256,3]` NHWC float32 [0,1] + `deg [1,512]` | `[1,256,256,3]` | Chạy **cho từng tile**, cùng một vector `deg` |

Lý do tách: CLIP cần nhìn toàn ảnh để nhận diện loại suy giảm; tile chỉ là cục bộ. Tách ra cũng cho phép benchmark từng phần và chế độ "một phần GPU/CPU".

### 3.3 Điểm cần sửa khi export (đã phân tích code `net/Final.py`)

1. **Tensor 5 chiều trong `GDM.forward`** (`prompt_param` shape `[1,7,C,H,W]`, `repeat` + `sum(dim=1)`): GPU delegate của TFLite không hỗ trợ tensor 5D. → Viết lại tương đương 4D: `prompt = (softmax(linear(d)) @ P.view(7,-1)).view(1,C,H,W)`. Kiểm tra sai số với bản gốc < 1e-4.
2. Nhánh `if degradation_vertor == "":` (so sánh tensor với chuỗi) → bỏ trong bản export, luôn dùng nhánh có vector.
3. `einops.rearrange` trace được, nhưng nếu converter báo lỗi thì thay bằng `reshape/permute`.
4. Bọc wrapper NHWC ↔ NCHW trong PyTorch để Android chỉ làm việc với NHWC.

### 3.4 Chia tile & ghép (yêu cầu 5)

- Pad reflect ảnh lên tối thiểu 256 và khớp lưới tile.
- Tile 256×256, **stride 224 (chồng lấn 32 px)**, ghép bằng trung bình có trọng số → không thấy đường nối. (Không chồng lấn vẫn đúng yêu cầu nhưng sẽ lộ đường nối do mô hình attention.)
- Cắt bỏ phần pad → ảnh đúng kích thước gốc.

---

## 4. Đánh giá bằng YOLO (yêu cầu 3)

- Model: **YOLO11n** (detect) và **YOLO11n-seg** (segment) của Ultralytics, pretrain COCO, export `tflite` fp32, imgsz 640.
- Tập test của paper **không có nhãn COCO** → dùng **pseudo ground-truth**: chạy YOLO trên **ảnh sạch (GT)**, giữ box/mask có conf ≥ 0.5 làm nhãn chuẩn. Sau đó chạy YOLO trên **ảnh suy giảm** và **ảnh đã khôi phục**, tính mAP@0.5 và mAP@0.5:0.95 so với pseudo-GT.
- Kỳ vọng: mAP(khôi phục) > mAP(suy giảm), tiến gần 1.0 (= mAP của chính ảnh sạch).
- Hai thao tác **độc lập**: màn hình Detection (box IoU) và màn hình Segmentation (mask IoU), mỗi cái có model, hậu xử lý và bảng mAP riêng.
- Chọn ảnh test **có vật thể COCO** (xe, người, ghế, chai…) – ảnh không có vật thể nào sẽ làm mAP vô nghĩa.

---

## 5. Benchmark (yêu cầu 6)

| Chế độ | CLIP encoder | VLU-Net | Ghi chú |
|---|---|---|---|
| **GPU** | GPU delegate | GPU delegate | Toàn bộ trên GPU |
| **GPU+CPU (Hybrid)** | CPU (XNNPACK) | GPU delegate | Chia theo model; ngoài ra GPU delegate tự đẩy op không hỗ trợ về CPU |
| **CPU** | CPU (XNNPACK, 4 luồng) | CPU (XNNPACK, 4 luồng) | |

- Đầu vào benchmark: 1 tile 256×256 cố định (+ CLIP 224×224).
- Mỗi chế độ: **5 lần warm-up** (không tính) → **50 lần đo** → hiển thị trung bình, min, max, độ lệch chuẩn (ms) cho CLIP, VLU-Net và tổng. Kèm thời gian khôi phục toàn ảnh (số tile × thời gian).
- Nếu thiết bị không hỗ trợ GPU delegate → hiển thị "Không hỗ trợ", không crash.

---

## 6. Kiến trúc ứng dụng Android

```
app/  (Kotlin, Jetpack Compose, minSdk 29, targetSdk 35)
├── assets/
│   ├── models/  clip_encoder_fp32.tflite, vlunet_256_fp32.tflite, yolo11n_fp32.tflite, yolo11n-seg_fp32.tflite
│   └── test_images/{haze,rain,noise,blur,lowlight}/{input,gt}/*.png
├── ml/
│   ├── Backend.kt          enum GPU / HYBRID / CPU + tạo Interpreter.Options
│   ├── VluNetRestorer.kt   CLIP preprocess + chạy CLIP + tiling + chạy VLU-Net + ghép
│   ├── Tiler.kt            chia tile / ghép (thuần Kotlin, có unit test)
│   ├── YoloDetector.kt     letterbox, decode [1,84,8400], NMS
│   ├── YoloSegmenter.kt    decode [1,116,8400] + proto [1,160,160,32] → mask
│   ├── Metrics.kt          IoU, AP/mAP (VOC-style all-point, COCO 0.5:0.95), PSNR
│   └── Benchmark.kt        warm-up 5 / đo 50
└── ui/  RestoreScreen, DetectionScreen, SegmentationScreen, BenchmarkScreen (Navigation Compose)
```

Lưu ý kích thước: 4 model fp32 ≈ 500–600 MB → đặt trong `assets` với `noCompress "tflite"`, đọc bằng `MappedByteBuffer`; bật `android:largeHeap="true"`. APK lớn nhưng vẫn hợp lệ để chia sẻ qua link Drive.

---

## 7. Cấu trúc thư mục dự án (F:\PTUDDD)

```
F:\PTUDDD\
├── README.md                 ← file này
├── tasks\                    ← các work stream nhỏ, làm lần lượt T00 → T14
├── colab\                    ← notebook/script chạy trên Colab (export TFLite, reference PyTorch, YOLO)
├── data\test_images\         ← ảnh test 5 loại (input + gt)
├── models\                   ← file .tflite sau khi convert (không commit lên git)
├── android\                  ← project Android Studio
├── deliverables\             ← zip source, APK, HUONG_DAN.txt, ảnh nộp Teams
└── tai_lieu\                 ← tài liệu môn học (hoclieu.zip, OneDrive zip, survey PDF)
```

---

## 8. Danh sách work stream (thứ tự thực hiện)

| # | File | Nội dung | Chạy ở | Phụ thuộc |
|---|---|---|---|---|
| T00 | `tasks/T00_moi_truong.md` | Cài Android Studio/SDK, kiểm tra công cụ | Máy local | – |
| T01 | `tasks/T01_tai_repo_weights.md` | Tải repo + weights lên Colab/Drive, xác nhận checkpoint | Colab | – |
| T02 | `tasks/T02_anh_test.md` | Chuẩn bị 3–5 ảnh test × 5 loại (input + GT) | Colab/local | T01 |
| T03 | `tasks/T03_reference_pytorch.md` | Chạy PyTorch gốc, đo PSNR, lưu output tham chiếu | Colab GPU | T01, T02 |
| T04 | `tasks/T04_export_tflite_vlunet.md` | Export CLIP + VLU-Net sang TFLite fp32, kiểm chứng | Colab GPU | T03 |
| T05 | `tasks/T05_export_yolo.md` | Export YOLO11n / YOLO11n-seg, mAP tham chiếu Python | Colab | T02, T04 |
| T06 | `tasks/T06_android_khung.md` | Tạo project Android, dependencies, điều hướng | Local | T00 |
| T07 | `tasks/T07_android_backend_vlunet.md` | Backend GPU/HYBRID/CPU, chạy CLIP + VLU-Net 1 tile | Local | T04, T06 |
| T08 | `tasks/T08_tiling.md` | Chia tile / ghép + unit test | Local | T07 |
| T09 | `tasks/T09_man_hinh_khoi_phuc.md` | Màn hình khôi phục, trước/sau, PSNR, thời gian | Local | T08 |
| T10 | `tasks/T10_yolo_detection.md` | Detection + mAP trước/sau trên Android | Local | T05, T09 |
| T11 | `tasks/T11_yolo_segmentation.md` | Segmentation + mask mAP trước/sau trên Android | Local | T05, T09 |
| T12 | `tasks/T12_benchmark.md` | Benchmark 3 chế độ, 5 warm-up + 50 lần | Local | T07 |
| T13 | `tasks/T13_kiem_chung.md` | So khớp kết quả Android với Python, chạy trên máy thật | Local + điện thoại | T09–T12 |
| T14 | `tasks/T14_nop_bai.md` | Build APK release, zip source, thư mục Teams "28" | Local | T13 |

T00 và T01–T05 có thể chạy song song (local vs Colab). T10, T11, T12 độc lập với nhau.

**Quy ước cho người/agent thực hiện mỗi task:** đọc README này trước, chỉ làm đúng phạm vi task, kết thúc bằng phần "Hoàn thành khi" của task, ghi lại kết quả/số liệu vào `tasks/NHAT_KY.md` (tạo nếu chưa có) để task sau dùng.

---

## 9. Skill / MCP hỗ trợ (cho Claude)

| Skill / MCP | Dùng cho |
|---|---|
| `ponytail` (đã cài) | Viết code tối giản, đúng yêu cầu – bật cho mọi task |
| `terse-output` (đã cài) | Báo cáo ngắn gọn, tiết kiệm token |
| `colab-proxy-mcp` (đã có) | Mở/điều khiển Colab từ Claude cho T01–T05 |
| `kotlin-lsp` (đã cài: plugin `kotlin-lsp@claude-plugins-official` + server JetBrains 271.3588.0 tại `%LOCALAPPDATA%\kotlin-lsp`, đã thêm vào PATH) | Chẩn đoán lỗi Kotlin khi viết app T06–T12 |
| `Android Emulator QA` (plugin directory – tuỳ chọn) | Chạy app trên emulator, chụp màn hình, đọc logcat |

---

## 10. Rủi ro đã biết & phương án

| Rủi ro | Phương án |
|---|---|
| Không tải được `pretrained_ckpt.7z` (quota Drive) | Dùng `gdown` trong Colab; nếu vẫn lỗi kéo dài → báo thầy (Drive thầy không có VLU-Net) |
| Converter lỗi với CLIP ViT (MultiheadAttention) | Thử `ai-edge-torch` → fallback `torch.onnx.export` + `onnx2tf` |
| GPU delegate không chạy được toàn bộ graph | Đã viết lại GDM sang 4D; kiểm tra bằng `tf.lite.experimental.Analyzer(gpu_compatibility=True)`; op còn lại tự fallback CPU (ghi rõ trong báo cáo) |
| Chạy chậm trên điện thoại (~vài giây/tile CPU) | Benchmark chạy nền (coroutine) có thanh tiến độ; ảnh test nên ≤ 512×512 |
| Thiếu RAM khi nạp 4 model | Nạp lười (lazy), giải phóng `Interpreter` khi rời màn hình |
| mAP vô nghĩa do ảnh không có vật thể | Chỉ chọn ảnh mà YOLO tìm được ≥ 1 vật thể trên ảnh sạch |

