# VLU-Net All-in-One Image Restoration trên Android

Ứng dụng Android khôi phục ảnh bị suy giảm (sương mù, mưa, nhiễu, nhoè, thiếu sáng) bằng **một mô hình duy nhất, VLU-Net** (CVPR 2025), chạy hoàn toàn trên máy bằng TFLite/LiteRT fp32; đánh giá chất lượng khôi phục bằng **YOLO** (object detection và instance segmentation) và đo tốc độ ở ba chế độ GPU / GPU+CPU / CPU.

Bài tập lớn môn Phát triển Ứng dụng Di động, Nhóm 28.

| Khôi phục | Phát hiện vật thể | Phân đoạn | Benchmark |
|---|---|---|---|
| <img src="deliverables/screenshots/01_khoi_phuc.png" width="200"> | <img src="deliverables/screenshots/03_phat_hien_anh.png" width="200"> | <img src="deliverables/screenshots/05_phan_doan_anh.png" width="200"> | <img src="deliverables/screenshots/06_benchmark.png" width="200"> |

## Tính năng

| Yêu cầu | Cách đáp ứng | Trạng thái |
|---|---|---|
| Android 10+ | `minSdk 29`, `targetSdk 35`, Kotlin + Jetpack Compose | Đã chạy trên emulator Android 10 và 15 |
| Khôi phục 5 loại suy giảm, có ảnh test | 20 cặp ảnh từ tập test của paper trong `data/test_images/`, hoặc chọn ảnh từ máy | Đã kiểm |
| TFLite fp32, đầu vào 256×256 | `vlunet_256_fp32.tflite` + `clip_encoder_fp32.tflite` | Đã kiểm |
| Ảnh lớn: chia tile, khôi phục, ghép đúng kích thước gốc | Tile 256, chồng lấn 128 px, trộn theo trọng số | Đã kiểm (unit test + so với Python) |
| So sánh mAP trước/sau (detection, segmentation, độc lập) | YOLO11n và YOLO11n-seg chạy trên máy, hai màn hình riêng | Đã kiểm |
| Benchmark 3 chế độ, warm-up 5 + trung bình 50 lần | Màn Benchmark, xuất CSV | Đã chạy đủ 3 chế độ trên emulator (GPU của PC). **Số trên điện thoại thật chưa đo** |

## Kết quả

### Chất lượng khôi phục (PSNR dB / SSIM, 4 ảnh mỗi loại)

| Loại | Ảnh suy giảm | Chia tile (như trong app) | Cả ảnh (PyTorch gốc) | Paper |
|---|---|---|---|---|
| Sương mù (SOTS-outdoor) | 14.32 | 25.20 / 0.971 | 24.58 / 0.968 | 30.84 / 0.980 |
| Mưa (Rain100L) | 27.23 | 37.98 / 0.975 | 38.12 / 0.975 | 38.54 / 0.982 |
| Nhiễu σ=25 (CBSD68) | 20.54 | 32.04 / 0.885 | 32.01 / 0.884 | 31.43 / 0.891 |
| Nhoè (GoPro) | 23.72 | 27.23 / 0.854 | 26.88 / 0.842 | 27.46 / 0.840 |
| Thiếu sáng (LOL) | 8.14 | 21.90 / 0.826 | 22.12 / 0.824 | 22.29 / 0.833 |

Số của paper là trung bình trên toàn tập test; số của dự án là trên 4 ảnh được chọn vì **có vật thể COCO** (để mAP có ý nghĩa). Riêng sương mù, 4 ảnh này là ảnh khó: trên mẫu ngẫu nhiên 50 ảnh SOTS-outdoor ở kích thước gốc, pipeline đạt **31.69 dB / 0.978** (`colab/T03_check.py`).

### mAP của YOLO trước và sau khôi phục (mAP@0.5 / mAP@0.5:0.95)

Chuẩn so sánh (pseudo ground-truth) là kết quả YOLO trên ảnh sạch với độ tin cậy ≥ 0.5, vì tập test của paper không có nhãn COCO.

| Loại | Detection: trước | Detection: sau | Segmentation: trước | Segmentation: sau |
|---|---|---|---|---|
| Sương mù | 0.962 / 0.923 | 0.979 / 0.977 | 0.949 / 0.738 | 1.000 / 0.989 |
| Mưa | 0.600 / 0.507 | 1.000 / 0.958 | 0.750 / 0.605 | 1.000 / 0.983 |
| Nhiễu | 0.760 / 0.721 | 1.000 / 0.888 | 0.861 / 0.600 | 0.901 / 0.812 |
| Nhoè | 0.216 / 0.152 | 0.305 / 0.219 | 0.244 / 0.170 | 0.341 / 0.254 |
| Thiếu sáng | 0.500 / 0.500 | 0.750 / 0.725 | 1.000 / 0.900 | 1.000 / 1.000 |
| **Tất cả** | **0.569 / 0.529** | **0.763 / 0.728** | **0.643 / 0.490** | **0.759 / 0.725** |

Loại thiếu sáng chỉ có 4 vật thể chuẩn (detection) và 1 (segmentation), nên con số của riêng loại này không có ý nghĩa thống kê.

### Khớp giữa Android và Python

- Ảnh khôi phục trên Android so với TFLite chạy bằng Python (1 ảnh mỗi loại), PSNR càng cao càng giống: CPU **≥ 94 dB**, GPU và GPU+CPU **≥ 92 dB** (gần như trùng từng pixel).
- mAP tổng trên Android lệch Python không quá 0.001.
- TFLite so với PyTorch: lệch PSNR tối đa 0.006 dB.

### Tốc độ

Đo trong app: 5 lần warm-up, trung bình 50 lần, 1 tile 256×256. Thiết bị đo là **emulator** Android 15 x86_64 (4 nhân CPU) trên PC i5-13600KF, GPU là **RTX 4070 của PC**, nên **không đại diện cho điện thoại**. Số gốc: [`deliverables/benchmark_emulator_android15.csv`](deliverables/benchmark_emulator_android15.csv).

| Chế độ | CLIP (ms) | VLU-Net (ms) | Tổng 1 tile (ms) | Khởi tạo (ms) |
|---|---|---|---|---|
| GPU | 16.4 ± 4.3 | 185.1 ± 2.1 | 201.5 ± 4.8 | 3419 |
| GPU+CPU | 85.6 ± 2.7 | 186.7 ± 2.4 | 272.3 ± 3.6 | 1952 |
| CPU | 90.4 ± 4.7 | 4909 ± 46 | 4999 ± 46 | 501 |

Ảnh 480×640 (12 tile) mất khoảng 3 giây ở chế độ GPU, khoảng 1 phút ở chế độ CPU.

## Kiến trúc

```
ảnh suy giảm ─┬─► resize bicubic + crop 224 ─► CLIP ViT-B/32 + adapter ─► vector suy giảm [512]   (1 lần / ảnh)
              │                                                                    │
              └─► chia tile 256×256 (chồng lấn 128) ─► VLU-Net(tile, vector) ◄─────┘          (mỗi tile)
                                                           │
                                                           └─► ghép có trọng số ─► ảnh đúng kích thước gốc
```

| Model | Input | Output | Dung lượng |
|---|---|---|---|
| `clip_encoder_fp32.tflite` | `[1,224,224,3]` đã chuẩn hoá | `[1,512]` | 355 MB |
| `vlunet_256_fp32.tflite` | `[1,256,256,3]` trong [0,1] + `[1,512]` | `[1,256,256,3]`, chưa clamp | 147 MB |
| `yolo11n_fp32.tflite` | `[1,640,640,3]` | `[1,84,8400]` | 11 MB |
| `yolo11n-seg_fp32.tflite` | `[1,640,640,3]` | `[1,116,8400]` + `[1,160,160,32]` | 12 MB |

Để hai model chạy trọn trên GPU, lúc export đã viết lại các phép (không sửa mã của tác giả, sai số kiểm < 1e-4):

- GDM từ tensor 5D sang 4D, CLIP ViT sang 4D, LayerNorm tính trực tiếp trên NCHW.
- PixelShuffle/Unshuffle thành convolution trọng số cố định.
- L2 normalize thành nhân với `rsqrt`; attention nhiều head tính từng head để mọi tensor có batch = 1; CLIP adapter thành conv 1×1 để không cần broadcasting.
- Bỏ phép clamp [0,1] cuối model (nó thành op `RELU_0_TO_1` mà GPU không chạy được); app tự clamp.

Cả hai model được GPU nhận toàn bộ (CLIP 2148/2148 node, VLU-Net 6302/6302 node) trên emulator Android 15; **chưa chạy trên GPU điện thoại**.

Ba chế độ benchmark:

| Chế độ | CLIP | VLU-Net |
|---|---|---|
| GPU | GPU (fp32) | GPU (fp32) |
| GPU+CPU | CPU (XNNPACK, 4 luồng) | GPU (fp32) |
| CPU | CPU (XNNPACK, 4 luồng) | CPU (XNNPACK, 4 luồng) |

Thư viện là LiteRT 2.4.1. CPU dùng `Interpreter`; GPU dùng `CompiledModel` (OpenCL, máy không có OpenCL thì OpenGL/WebGPU) và **tắt tự chuyển về CPU**: chế độ GPU hoặc chạy trọn trên GPU, hoặc báo "Không hỗ trợ".

## Cấu trúc thư mục

```
android/        App (ml/: tiling, VLU-Net, YOLO, mAP, benchmark; ui/: 4 màn hình)
colab/          Script chuẩn bị dữ liệu, export, kiểm chứng (chạy local trong WSL)
data/           Ảnh test: test_images/<loại>/{input,gt}/
deliverables/   Hướng dẫn sử dụng, script đóng gói, ảnh chụp màn hình
docs/           Kế hoạch ban đầu
tasks/          Mô tả từng đầu việc và nhật ký thực hiện (NHAT_KY.md)
models/         (không nằm trong git) 4 file .tflite
weights/        (không nằm trong git) checkpoint gốc
```

## Cài đặt và chạy

**Cần có:** Android Studio (SDK 35), thiết bị Android 10+ (arm64) hoặc emulator x86_64 còn trống khoảng 2 GB. Để tạo lại model: Linux hoặc WSL, GPU NVIDIA (khuyến nghị), khoảng 25 GB đĩa.

### 1. Tạo model

File `.tflite` quá lớn nên không nằm trong git. Tải weights của tác giả (6.1 GB) rồi export:

```bash
mkdir -p weights models
uvx gdown 1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P -O weights/pretrained_ckpt.7z
cd weights && 7z e pretrained_ckpt.7z -o. 5task_vlunet.ckpt clip_tuned.pth -r && cd ..

bash colab/T01_setup.sh && bash colab/T01_deps.sh            # venv ~/vlu/venv-ml
~/vlu/venv-ml/bin/python colab/T04_export.py                 # VLU-Net + CLIP
bash colab/T05_setup.sh                                      # venv ~/vlu/venv-yolo
~/vlu/venv-yolo/bin/python colab/yolo_export.py              # YOLO11n, YOLO11n-seg
bash colab/run_reference.sh                                  # PSNR tham chiếu, kiểm TFLite, mAP
```

### 2. Build app

Đặt 4 file `.tflite` vào `models/`. Gradle tự chép model và ảnh test vào assets.

```bash
cd android
./gradlew assembleDebug          # APK: app/build/outputs/apk/debug/
./gradlew installDebug
```

APK release được ký nếu có file properties keystore (đường dẫn trong biến môi trường `NHOM28_KEYSTORE_PROPS`). Đóng gói bài nộp: `bash deliverables/dong_goi.sh`. Hướng dẫn cho người dùng: [`deliverables/HUONG_DAN.txt`](deliverables/HUONG_DAN.txt).

### 3. Chạy test

```bash
cd android
./gradlew testDebugUnitTest              # tiling, mAP/IoU/PSNR, resize bicubic (7 test)
./gradlew connectedDebugAndroidTest      # trên thiết bị: so với Python (CPU, GPU, GPU+CPU), ảnh nhỏ/trong suốt (8 test)
```

Test trên thiết bị cần `data/ref/` (do `run_reference.sh` tạo). Hai test GPU tự bỏ qua (skipped) nếu thiết bị không chạy được GPU. Nếu emulator tạo bằng `avdmanager` báo `OutOfMemoryError` (heap 16 MB), chạy sau mỗi lần boot:

```bash
adb root
adb shell "setprop dalvik.vm.heapgrowthlimit 256m; setprop dalvik.vm.heapsize 576m; stop; start"
```

### GPU trên emulator

Chỉ chạy được với system image Android 14 trở lên và cho guest dùng ANGLE; với cấu hình mặc định (và trên image Android 10) chế độ GPU báo "Không hỗ trợ":

```bash
emulator -avd <tên AVD API 35> -gpu host -feature GLESDynamicVersion,Vulkan,GuestAngle
```

## Giới hạn

- Chưa chạy trên điện thoại thật. Số GPU trong bảng đo trên emulator dùng GPU của PC; điện thoại sẽ chậm hơn nhiều và thường đi qua OpenCL, một backend chưa được kiểm ở đây.
- Chạy CPU chậm (vài giây mỗi tile). Chồng lấn 128 px cho PSNR cao hơn 32 px nhưng nhiều tile hơn khoảng 53%. Đo lại trên 40 ảnh không nằm trong bộ test: 32 / 64 / 96 / 128 px cho 28.24 / 28.40 / 28.70 / 28.90 dB (`colab/T08_overlap.py --heldout`).
- Bộ ảnh test nhỏ (4 ảnh mỗi loại), chọn theo việc có vật thể.
- APK khoảng 580 MB vì chứa model fp32; khi khôi phục bằng CPU app dùng khoảng 2 GB RAM (nên có máy 6 GB trở lên).

## Công việc đã thực hiện

Mô tả từng task ở `tasks/T00…T14`, số liệu chi tiết ở [`tasks/NHAT_KY.md`](tasks/NHAT_KY.md). "Xong" nghĩa là đã chạy kiểm trên PC hoặc emulator (Android 10 và 15); chưa có gì được chạy trên điện thoại thật.

| Task | Nội dung đã làm | Bằng chứng kiểm | Trạng thái |
|---|---|---|---|
| T00 | Android Studio, SDK 35, emulator API 29 và 35; môi trường Python trong WSL (thay Colab) | Build debug và release được | Xong; thiếu điện thoại thật |
| T01 | Tải repo + weights, nạp `5task_vlunet.ckpt` (`strict=True`, 615 + 628 key) | `colab/T01_*.sh` | Xong |
| T02 | 20 cặp ảnh test 5 loại; ảnh blur cắt ở độ phân giải gốc | `data/test_images/README.txt` | Xong |
| T03 | PSNR/SSIM tham chiếu PyTorch; kiểm haze trên 50 ảnh ngẫu nhiên | `T03_reference.py`, `T03_check.py` | Xong |
| T04 | Export CLIP + VLU-Net sang TFLite fp32, viết lại các phép để chạy trọn trên GPU | Lệch so PyTorch ≤ 0.006 dB; GPU nhận 100% node | Xong |
| T05 | Export YOLO11n / seg, decode + mAP bằng numpy | Trùng ultralytics 123/123 (det), 118/118 (seg) | Xong |
| T06 | Khung app Compose, 4 màn hình, model đặt trong assets | Build được | Xong |
| T07 | Backend GPU / GPU+CPU / CPU, fp32, suy luận trên 1 thread riêng | Android 15: ảnh GPU và GPU+CPU khớp Python ≥ 92 dB; đổi chế độ 10 lần không tăng bộ nhớ | Xong trên emulator; GPU điện thoại chưa thử |
| T08 | Chia tile 256, chồng lấn 128, ghép về kích thước gốc; CLIP bicubic anti-alias | Unit test; ảnh trên Android khớp Python; đo chồng lấn trên 40 ảnh tách riêng | Xong |
| T09 | Màn khôi phục: trước/sau, PSNR, thời gian, huỷ, lưu ảnh, chọn ảnh từ máy; giao diện làm lại | 29 ca thử giao diện bằng adb trên Android 10, đạt cả 29 (ảnh lớn, nhỏ, dài, xám, trong suốt, hỏng; xoay, đổi tab, huỷ, bị giết tiến trình, chọn GPU khi không hỗ trợ, bấm ngẫu nhiên); script tạm, không nằm trong repo | Xong |
| T10, T11 | Detection và segmentation, mAP trước/sau trên máy | `ParityTest`: mAP tổng lệch Python ≤ 0.001 | Xong |
| T12 | Benchmark warm-up 5 + 50 lần, bảng và xuất CSV | Chạy đủ 3 chế độ trên emulator Android 15 | Xong trên emulator; chờ số điện thoại thật |
| T13 | 7 unit test + 8 test trên thiết bị; bộ ca thử tay cho Android 10 và cho GPU trên Android 15 | `testDebugUnitTest`, `connectedDebugAndroidTest` | Một phần: chưa có máy thật |
| T14 | APK release, zip source, ảnh test, hướng dẫn | `deliverables/dong_goi.sh`; APK release cài và khôi phục được trên emulator (Android 10 CPU, Android 15 GPU); build lại được từ bản clone mới và từ zip source | Một phần: chưa upload Drive/Teams, `HUONG_DAN.txt` còn 2 link trống |

## Điểm cần soát (dành cho người review)

1. **GPU trên điện thoại thật.** Mới chạy trên emulator (OpenGL qua ANGLE). Điện thoại thường dùng OpenCL, chưa kiểm. Vì đã tắt tự chuyển về CPU, máy nào thiếu một phép sẽ báo "Không hỗ trợ" thay vì chạy lẫn CPU.
2. **Định nghĩa "một phần GPU/CPU"** đang là CLIP trên CPU, VLU-Net trên GPU. Cần chắc thầy chấp nhận cách hiểu này.
3. **Phương pháp mAP.** Chuẩn so sánh là YOLO trên ảnh sạch (pseudo ground-truth), mỗi loại 4 ảnh chọn theo vật thể; thiếu sáng quá ít vật thể.
4. **Soát code.** Phần lớn Kotlin do agent viết rồi được đọc lại; không phải do người đọc từng dòng.
5. **Nguyên nhân chưa xác nhận:** lỗi mọi box bằng 0 ở lần detect đầu (đã né, nghi do ART).
6. **Tài nguyên:** APK khoảng 580 MB, khoảng 2 GB RAM khi chạy CPU.
7. **Bản quyền:** repo công khai chứa ảnh từ các bộ dữ liệu nghiên cứu, dùng YOLO11 (AGPL-3.0), chưa có file `LICENSE`.

## Lỗi gặp phải và cách sửa

| Task | Lỗi | Nguyên nhân | Cách sửa | Trạng thái |
|---|---|---|---|---|
| T00 | `kotlin-lsp` và `colab-proxy-mcp` ghi ở mục 9 không có trên máy | Thông tin mục 9 đã cũ | Chạy T01–T05 trong WSL thay Colab; kiểm lỗi Kotlin bằng Gradle; sửa mục 9 khi viết lại README | Đã sửa (viết lại README) |
| T00 | `sdkmanager` báo `Package platforms not found` / `The syntax of the command is incorrect` khi cài SDK | cmdline-tools 23 đã bỏ `sdkmanager` (chuyển tiếp sang `android.exe`), cmd tách tên gói ở dấu `;` | Dùng `android.exe sdk install platforms/android-35` (tên gói dạng `/`) | Đã sửa |
| T01 | Lệnh `wsl -d Ubuntu -- bash -lc '...'` gọi từ PowerShell báo `syntax error near unexpected token '('` | PowerShell + login shell trộn PATH Windows (có dấu ngoặc) vào lệnh, quoting bị vỡ | Viết lệnh thành file `.sh` rồi chạy từ Git Bash: `MSYS_NO_PATHCONV=1 wsl -d Ubuntu -- bash /mnt/f/...` | Đã sửa |
| T01 | 7-Zip giải nén vào thư mục lạ `weights\PTUDDDweights` thay vì `weights\` | Truyền `-oF:\PTUDDD\weights` không đặt trong nháy từ Git Bash: dấu `\` bị mất, thành đường dẫn tương đối theo ổ `F:` | Chạy 7z ngay trong thư mục đích với `-o.` (hoặc đặt đường dẫn trong nháy đơn); đã chuyển 2 file về đúng chỗ | Đã sửa |
| T01 | In `exit $?` sau lệnh qua `wsl -d Ubuntu -- bash -c` luôn ra 0 / rỗng dù script có thể lỗi | `wsl --` chạy qua một shell trung gian, `$?`/`$rc` bị nở trước khi tới bash | Dùng `wsl -d Ubuntu -e bash -c '...'`; đã kiểm tra lại kết quả T03/T04 bằng file đầu ra (`DONE.txt` chỉ ghi sau các assert) | Đã sửa |
| T02 | `make_test_images.py` dừng ở bộ LOL: `zipfile.BadZipFile: File is not a zip file` khi đọc zip từ xa trên HuggingFace | `RemoteZip(support_suffix_range=False)` lấy kích thước bằng HEAD, không theo chuyển hướng 302 của HF nên sai kích thước | Bỏ tham số, dùng suffix range mặc định (CDN của HF hỗ trợ) | Đã sửa |
| T02 | Blur: ảnh khôi phục tệ hơn ảnh vào (vd. GOPR0410: 25.3 → 17.2 dB), trung bình 24.34 → 24.23 dB | Thu GoPro 1280×720 xuống 640×360 làm mất độ nhoè mà model được huấn luyện | Cắt vùng 640×360 ở độ phân giải gốc (chọn theo vật thể trên ảnh sạch); cả 4 ảnh tốt lên, 23.72 → 26.61 dB; đã tạo lại ref và mAP | Đã sửa |
| T03 | `T03_check.py` hết VRAM (`torch.OutOfMemoryError`) khi khôi phục cả ảnh GoPro 1280×720 trên RTX 4070 12 GB | Suy luận cả ảnh cần hơn 12 GB | Phần GoPro chạy theo tile 256 như app | Đã sửa |
| T03 | Haze PSNR 24.58 dB, thấp hơn paper 30.84 dB quá ngưỡng 5 dB | Không phải lỗi pipeline: 4 ảnh chọn theo vật thể là ảnh khó. Mẫu ngẫu nhiên 50 ảnh SOTS-outdoor ở kích thước gốc đạt 31.69 dB / 0.978 (`colab/T03_check.py`) | Giữ ảnh, ghi rõ trong báo cáo | Đã kiểm, không phải lỗi |
| T04 | litert-torch convert CLIP lỗi `failed to legalize operation 'vhlo.fma_v1'` | GELU exact bị phân rã thành phép FMA mà StableHLO 1.19 của converter không serialize được | Đặt `LITERT_TORCH_FULL_TFL_DECOMPS=1` trong `colab/T04_export.py` để lower thẳng sang op `GELU` builtin | Đã sửa |
| T04 | `T04_verify.py` lỗi `FileNotFoundError: /tmp/vlu_ref.npz` | Ubuntu 26.04 đặt `/tmp` là tmpfs; WSL tắt giữa 2 lệnh thì mất file | Lưu tensor tham chiếu vào `data/ref/tile_ref.npz` thay vì `/tmp` | Đã sửa |
| T06 | Gradle 8.14.3 dừng với `What went wrong: 25.0.4.1` | JBR của Android Studio 2026.2 là Java 25, Gradle 8.14 không hỗ trợ | Nâng wrapper lên Gradle 9.1.0 (giữ AGP 8.13.2, Kotlin 2.2.20) | Đã sửa |
| T10 | Lần detect đầu tiên sau khi mở app ra 60 vật thể thay vì 6, mọi box là [0,0,0,0] nên NMS không gộp (pseudo-GT haze 78 thay vì 24) | Biến `scale` chọn theo nhánh nhận 0.0 ở lần thực thi đầu dù `maxCoord`=0.996 (nghi ART trên emulator API 29 biên dịch giữa vòng lặp – OSR) | Bỏ nhánh, nhân thẳng 640 vì model luôn trả box chuẩn hoá (`YoloDetector.kt`); kiểm bằng `ParityTest` | Đã sửa |
| T10 | det mAP haze trên Android lệch Python 0.0204 (> ngưỡng 0.02) | Letterbox dùng Canvas của Android, nội suy khác `cv2.INTER_LINEAR` | Tự nội suy bilinear giống cv2 trong `letterbox()`; lệch còn ≤ 0.01 | Đã sửa |
| T10 | Sau khi có model VLU, mAP detect haze (ảnh khôi phục) trên Android là 0.979, Python 1.000 (lệch 0.021 > 0.02) | Letterbox Kotlin nội suy float, lệch ±1 mức ở ~12% pixel so với `cv2` (fixed-point); hai box `car` sát score (0.511/0.509) bị đảo thứ hạng | `letterbox()` dùng fixed-point 11 bit như `cv2.INTER_LINEAR`; test lại khớp 1.0000/0.9981 | Đã sửa |
| T13 | `ParityTest` trên emulator báo `OutOfMemoryError ... growth limit 16777216` | AVD tạo bằng `avdmanager` cho zygote heap 16 MB (máy thật ≥ 256 MB) | `adb root` rồi `setprop dalvik.vm.heapgrowthlimit 256m; setprop dalvik.vm.heapsize 576m; stop; start` (làm lại sau mỗi lần boot emulator) | Đã sửa |
| T13 | Kịch bản test giao diện bấm nhầm tab "Khôi phục" ở thanh dưới thay vì nút, nên không khôi phục gì và ảnh chụp trống | Hai phần tử cùng chữ, kịch bản lấy phần tử cuối | Lấy đúng nút, kiểm trạng thái từng bước, chụp lại; xoay màn hình / đổi tab / huỷ / bấm liên tục đều đạt | Đã sửa |
| T14 | `dong_goi.sh` không tạo file zip khi shell đang đặt `MSYS_NO_PATHCONV=1` (zip bị ghi vào `F:\f\...`) | 7-Zip nhận đường dẫn kiểu `/f/...` không được chuyển đổi | Script tự `unset MSYS_NO_PATHCONV`; đóng gói lại đúng chỗ | Đã sửa |
| T14 | Tạo repo GitHub qua API bị `403 Resource not accessible by personal access token` | Token fine-grained không có quyền Administration (tạo repo) | Chủ tài khoản tạo repo trống `VLU-Net-android` rồi push | Đã sửa |
| T14 | `git push` bị `403 Permission denied` (cả token cũ và token mới) | Token fine-grained không có quyền `Contents: Read and write` trên repo | Đưa commit vào bản clone của chủ repo và đẩy bằng đăng nhập của chủ repo | Đã né |
| T07 | GPU Analyzer báo tương thích nhưng chạy thật thì VLU-Net chỉ đưa được 109/2943 phép lên GPU, CLIP bị từ chối | Delegate không có `L2_NORMALIZATION`, không broadcasting `[1,1,512]×[1,512]`, đòi mọi tensor batch = 1 | Viết lại trong `T04_export.py` (nhân `rsqrt`, conv 1×1, attention từng head); lệch so mã gốc ≈ 2e-6 | Đã sửa |
| T07 | Emulator `-gpu host`: `GL_INVALID_ENUM ... glGetBufferParameteri64v`, cả với model 1 lớp conv | Bộ mã hoá GL phía guest của emulator từ chối lời gọi mà delegate dùng | Dùng image Android 15 với `-feature GuestAngle` | Đã né (chỉ ở emulator) |
| T07 | TFLite 1.4.2 trên OpenGL: `No shader implementation for transpose` | Backend OpenGL cũ không có `TRANSPOSE` (điện thoại không có OpenCL cũng bị) | Nâng LiteRT 2.4.1, GPU chạy qua `CompiledModel`; nâng Kotlin 2.4.0 để đọc được thư viện | Đã sửa |
| T07 | `RELU_0_TO_1: Not supported op`, 1 phép của VLU-Net không chạy được trên GPU | Phép clamp [0,1] cuối model | Bỏ clamp khỏi graph; app và `T04_verify.py` tự clamp | Đã sửa |
| T09 | Chọn PNG trong suốt: ảnh khôi phục có mảng đen | Model chỉ nhận RGB, alpha bị bỏ | Trải lên nền trắng khi đọc ảnh (`loadFromUri`), thêm test | Đã sửa |
| T09 | File ảnh hỏng báo lỗi lẫn tiếng Anh của hệ thống | In thẳng `exception.message` | Thông báo tiếng Việt | Đã sửa |
| T12 | Bảng benchmark: số cột CPU gãy dòng giữa chừng | Số 4 chữ số kèm phần thập phân quá rộng | Từ 1000 ms trở lên bỏ phần thập phân | Đã sửa |

## Nguồn tham khảo và bản quyền

- H. Zeng và cộng sự, *Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks*, CVPR 2025 ([arXiv 2503.16930](https://arxiv.org/abs/2503.16930)). Mã và weights: [xianggkl/VLU-Net](https://github.com/xianggkl/VLU-Net).
- *A Survey on All-in-One Image Restoration: Taxonomy, Evaluation and Future Trends*, IEEE TPAMI 2025: [Harbinzzy/All-in-One-Image-Restoration-Survey](https://github.com/Harbinzzy/All-in-One-Image-Restoration-Survey). Số "Paper" trong bảng PSNR khớp bảng 5 loại suy giảm của survey.
- [LiteRT](https://github.com/google-ai-edge/LiteRT) (chạy TFLite trên Android).
- CLIP ViT-B/32 (`laion2b_s34b_b79k`) qua [open_clip](https://github.com/mlfoundations/open_clip).
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (giấy phép AGPL-3.0).
- Ảnh test: SOTS (RESIDE), Rain100L, CBSD68, GoPro, LOL; nguồn từng ảnh trong [`data/test_images/README.txt`](data/test_images/README.txt). Chỉ dùng cho mục đích học tập.
