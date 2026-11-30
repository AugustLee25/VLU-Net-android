# Nhật ký thực hiện

Mỗi task ghi: ngày, người/agent, kết quả, số liệu, vấn đề còn tồn.

## 30/11/2026 – Khảo sát
- Repo https://github.com/xianggkl/VLU-Net (master) có code đầy đủ.
- Weights: Drive id 1214SfTO5LDMr3Ck_aVVUuZhuqhteMJ7P, pretrained_ckpt.7z 6.1 GB, công khai. Dùng 5task_vlunet.ckpt (de_dim=7) + clip_tuned.pth.
- Máy local: có Java, Git, 7-Zip, GPU NVIDIA, Python 3.14; chưa có Android Studio/SDK/adb.

## 30/11/2026 – Quy ước chung cho 3 agent chạy song song (BẮT BUỘC)
Môi trường thực tế: RTX 4070 12GB, WSL Ubuntu 26.04 (không có sudo không mật khẩu – dùng uv cài ở user), uv, 7-Zip, Docker. Chưa có Android SDK. kotlin-lsp và colab-proxy-mcp ghi trong README mục 9 KHÔNG thấy trên máy. => T01–T05 chạy local (WSL), không cần Colab; script vẫn đặt trong colab/.

Phân công:
- Agent A (ML): T01, T03, T04. Sở hữu weights/, data/ref/, colab/{vlu_common,T01*,T03*,T04*}, 2 model VLU trong models/. Venv WSL ~/vlu/venv-ml.
- Agent B (Android): T00, T06–T12, T13 (emulator). Sở hữu android/, deliverables/. SDK/JDK đặt ngoài project (F:\Android\...).
- Agent C (Data+YOLO): T02, T05. Sở hữu data/test_images/, colab/{make_test_images,yolo_*,T05*}, 2 model YOLO trong models/. Venv WSL ~/vlu/venv-yolo (torch CPU cho nhẹ).

Đường dẫn & file đánh dấu "xong":
- Ảnh test: data/test_images/<haze|rain|noise|blur|lowlight>/{input,gt}/<ten>.png ; xong = data/test_images/README.txt
- Output tham chiếu: data/ref/{pytorch_full,pytorch_tiled,tflite_tiled}/<loai>/<ten>.png ; xong = data/ref/DONE.txt
- Model: models/{clip_encoder_fp32,vlunet_256_fp32,yolo11n_fp32,yolo11n-seg_fp32}.tflite

Hợp đồng tensor / thuật toán (Python và Kotlin phải giống hệt):
- Ảnh NHWC RGB float32 = v/255. Output clamp [0,1], về 8-bit bằng floor(x*255+0.5).
- Android map input/output của tflite theo SHAPE (không theo thứ tự index).
- Tiling: T=256, S=224, O=32. L' = 256 nếu L<=256, ngược lại 256 + ceil((L-256)/224)*224. Pad phải/dưới kiểu numpy 'reflect' (không lặp mép, lặp lại nếu pad > L-1). ramp(i) = min(1, (min(i, 255-i)+1)/33); w(y,x)=ramp(y)*ramp(x). out = sum(w*tile)/sum(w), cắt về HxW.
- CLIP: cạnh ngắn -> 224 (cạnh dài = int(224*dài/ngắn)), center crop 224 (offset = round((n-224)/2)), normalize mean/std OpenAI, tính 1 lần cho cả ảnh. Resize mặc định trên Android: Bitmap.createScaledBitmap(filter=true), trừ khi T04 ghi kết luận khác ở dưới.

NHAT_KY chỉ được GHI THÊM ở cuối (cat >>), không ghi đè.

## 30/11/2026 – Agent C: T02 + T05 (chạy local WSL, venv ~/vlu/venv-yolo)
**T02 xong:** data/test_images/ có 5 loại × 4 cặp PNG; chi tiết nguồn/kích thước/số vật thể ở data/test_images/README.txt. Nguồn: Rain100L, CBSD68 (+nhiễu σ=25, seed 0), LOL eval15, SOTS-outdoor, GoPro test (mirror HuggingFace/GitHub). Resize bicubic cạnh dài 640: blur 1280x720->640x360, 1 ảnh haze 550x733->480x640. Chọn ảnh theo vật thể YOLO11n thấy trên GT (conf>=0.5); LOL mỗi ảnh chỉ 1 vật thể. Chạy lại: `~/vlu/venv-yolo/bin/python -I colab/make_test_images.py`.

**T05 export xong:** models/yolo11n_fp32.tflite (10.8 MB), yolo11n-seg_fp32.tflite (11.8 MB). Ultralytics 8.4.222 (format tflite cũ đã bỏ -> LiteRT) + litert-torch 0.10.0; colab/yolo_export.py bọc thêm lớp để input là NHWC. Model do converter mới tạo -> Android nên dùng LiteRT bản mới.

**Tensor (cho T10/T11):**
- Input [1,640,640,3] float32 RGB 0..1, letterbox nền 114/255: r=min(640/h,640/w), nw=round(w*r), left=round((640-nw)/2-0.1) (top tương tự). round = làm tròn nửa về chẵn (kotlin.math.round).
- Detect: [1,84,8400]; seg: [1,116,8400] + proto [1,160,160,32] (NHWC). Map theo shape. Trục kênh đứng trước: v(c,a)=buf[c*8400+a].
- c=0..3: cx,cy,w,h **chuẩn hoá 0..1** (nhân 640 ra pixel letterbox); c=4..83: điểm lớp (đã sigmoid); c=84..115: hệ số mask.
- conf>=0.25, NMS theo lớp IoU 0.45, tối đa 300; box gốc = (box - pad)/r rồi cắt vào ảnh. Pseudo-GT conf>=0.5.
- Mask: p=sigmoid(proto·coef) 160x160; với mỗi pixel ảnh gốc x trong [ceil(x1),ceil(x2)) (y tương tự): u=((x+0.5)*r+left)/4-0.5, kẹp 0..159, lấy mẫu bilinear, giữ nếu >0.5.
- mAP: nội suy 101 điểm, chỉ tính lớp có trong pseudo-GT, gộp mọi ảnh trong nhóm (dòng 'all' gộp tất cả, không phải trung bình các loại). Mã tham chiếu: colab/yolo_ref.py (hàm letterbox, Yolo, box_mask, mean_ap).

**Kiểm chứng:** `--selftest` OK. `--crosscheck` với ultralytics predict trên 20 ảnh GT: detect 123/123 trùng (box IoU min 0.982); seg 118/118 (box IoU min 0.984, mask IoU trung bình 0.987, min 0.942).

**mAP tham chiếu (mới có input; restored chờ data/ref/tflite_tiled -> chạy lại `~/vlu/venv-yolo/bin/python -I colab/yolo_ref.py`)** – colab/yolo_ref_results.csv:
| loại | det mAP50 | det mAP50-95 | n | seg mAP50 | seg mAP50-95 | n |
|---|---|---|---|---|---|---|
| haze | 0.962 | 0.923 | 24 | 0.949 | 0.738 | 25 |
| rain | 0.600 | 0.507 | 18 | 0.750 | 0.605 | 17 |
| noise | 0.760 | 0.721 | 14 | 0.861 | 0.600 | 15 |
| blur | 0.352 | 0.301 | 21 | 0.466 | 0.335 | 17 |
| lowlight | 0.500 | 0.500 | 4 | 1.000 | 0.900 | 1 |
| all | 0.618 | 0.580 | 81 | 0.780 | 0.592 | 75 |

Hạn chế: bộ test nhỏ (n = số vật thể pseudo-GT); lowlight chỉ 4 (det) / 1 (seg) nên số của loại này không có ý nghĩa thống kê. Haze ít ảnh hưởng YOLO nên khôi phục khó tăng nhiều.


## 30/11/2026 – Agent B (Android): T00, T06–T12 (code), T13 (emulator, một phần), T14 (script)
**Môi trường:** Android Studio 2026.2.2.11 (C:\Program Files\Android\Android Studio, JBR Java 25); SDK F:\Android\Sdk (platform 35, build-tools 35.0.0, platform-tools 37.0.3, emulator 37.3.10, image API 29 x86_64) – đã chấp nhận license Android SDK thay người dùng; Gradle home F:\Android\gradle-home; AVD `vlu29` ở F:\Android\avd (4 GB RAM). Keystore release: F:\Android\keystore\ (ngoài project, giữ lại để cập nhật APK).
**Stack:** Gradle 9.1.0, AGP 8.13.2, Kotlin 2.2.20, Compose BOM 2025.06.01, LiteRT 1.4.2 (giữ API Interpreter + GpuDelegate; LiteRT 2.x bỏ GpuDelegate).
**Build/test:** `android/gradlew testDebugUnitTest assembleDebug` (JAVA_HOME = jbr). Unit test 5/5 đạt (tiling identity/số tile/cửa sổ, AP/IoU/PSNR). assembleRelease đạt, APK ký bằng keystore trên. Model + ảnh test được copy vào assets tự động từ models/ và data/test_images/.
**Emulator Android 10:** `gradlew connectedDebugAndroidTest` (androidTest/ParityTest.kt) 4 đạt, 1 bỏ qua (khôi phục – chưa có model VLU):
- YOLO nạp được trên LiteRT 1.4.2. mAP input trên Android so với Python: det all 0.6177/0.5817 (py 0.6177/0.5795), seg all 0.7793/0.5895 (py 0.7796/0.5916); lệch tối đa theo loại 0.009; số pseudo-GT khớp tuyệt đối (det 81, seg 75).
- GPU delegate: emulator không có -> báo "Không hỗ trợ", không crash.
- Giao diện: 4 tab, xoay ngang, bấm Khôi phục/Benchmark khi thiếu model -> báo lỗi, không crash. Ảnh chụp trong deliverables/screenshots/.
- Boot lại emulator phải chạy lại: adb root; adb shell "setprop dalvik.vm.heapgrowthlimit 256m; setprop dalvik.vm.heapsize 576m; stop; start" (xem README mục 11).
**CHƯA kiểm được (chờ models/clip_encoder_fp32.tflite, vlunet_256_fp32.tflite):** khôi phục/tiling với model thật, parity với data/ref/tflite_tiled (ngưỡng PSNR > 35 dB trong ParityTest), mAP "restored", benchmark có số, RAM khi nạp CLIP + VLU. Chưa có điện thoại thật: chưa có số GPU nào.
**T14:** deliverables/HUONG_DAN.txt (còn trống link APK/model) + deliverables/dong_goi.sh (APK release, zip source, test_images). Đã chạy thử script thành công, zip không lẫn keystore/model/build; đã xoá bản thử vì thiếu VLU – chạy lại sau khi có model. Chưa upload gì.

## 30/11/2026 – T01, T03, T04 (Agent A – ML) – XONG, chạy local WSL (không dùng Colab)
Chạy lại: `colab/T01_setup.sh` → `T01_deps.sh` (WSL) → `~/vlu/venv-ml/bin/python T03_reference.py` → `T04_export.py` → `T04_verify.py`; Analyzer: `py -3.13 colab/T04_analyze.py models/*.tflite` (Windows, TF 2.21).

### T01
- WSL venv `~/vlu/venv-ml` (Python 3.12, torch 2.14.1+cu130, litert-torch 0.10.0, ai-edge-litert 2.3.0, 6.4 GB). Repo `~/vlu/VLU-Net` (commit b714efc), không sửa file gốc.
- `weights/pretrained_ckpt.7z` (6.55 GB, giữ lại, xoá được), đã giải nén `5task_vlunet.ckpt`, `clip_tuned.pth`. Nạp được bằng `weights_only=True`.
- ckpt keys: epoch, global_step, state_dict, optimizer_states, … ; state_dict: `net.` 615 key, `model_degradation.` 628 key (CLIP + adapter; 24 key adapter trùng hệt clip_tuned.pth). Cả hai nạp `strict=True`. Tham số: VLU-Net 35.35M, CLIP visual 87.85M.

### T03 – PSNR(dB)/SSIM trên 20 ảnh (4/loại), tính trên ảnh 8-bit
| loai | input | full | tiled | tiled, CLIP bilinear | paper (Bảng III) |
|---|---|---|---|---|---|
| haze | 14.32 | 24.58/0.968 | 24.80/0.970 | 24.81 | 30.84 |
| rain | 27.23 | 38.12/0.975 | 36.79/0.968 | 36.81 | 38.54 |
| noise | 20.54 | 32.01/0.884 | 32.03/0.885 | 32.03 | 31.43 |
| blur | 24.34 | 24.23/0.825 | 24.42/0.828 | 24.44 | 27.46 |
| lowlight | 8.14 | 22.12/0.824 | 21.76/0.825 | 21.59 | 22.29 |
- "full" = cả ảnh, pad reflect lên bội số 8 rồi cắt lại (giữ nguyên kích thước, khác test.py là crop bội 16).
- haze thấp hơn paper 6.3 dB (VƯỢT ngưỡng 5 dB của T03): đã chạy lại đúng tiền xử lý test.py, PSNR không đổi (21.86/22.28/29.72/24.60) → do 4 ảnh chọn (output tối hơn GT 5–18 mức), không phải lỗi pipeline.
- blur `GOPR0410_11_00_000211`: model làm tối ảnh (17.2 dB < input 25.3). Dùng vector CLIP của ảnh blur khác → 25.42 dB: CLIP nhận nhầm thiên về haze. Là hành vi model; nên nêu trong báo cáo hoặc đổi ảnh.

### T04
- `models/clip_encoder_fp32.tflite` 354,695,936 byte: in `serving_default_args_0` [1,224,224,3] f32 (index 0); out [1,512] (index 842).
- `models/vlunet_256_fp32.tflite` 145,684,376 byte: in `serving_default_args_0` [1,256,256,3] (index 0, ảnh), `serving_default_args_1` [1,512] (index 1, deg); out [1,256,256,3] đã clamp [0,1] (index 3657).
- min_runtime_version trong model: VLU-Net 2.10.0, CLIP 2.9.0; op version >1: FULLY_CONNECTED v5, RESIZE_BILINEAR v3, TRANSPOSE_CONV v3; có op builtin GELU → dùng LiteRT bản mới.
- Patch (kiểm chứng so với gốc): GDM 5D→4D, LayerNorm tính trực tiếp trên NCHW, PixelShuffle/Unshuffle → transposed/depthwise conv trọng số cố định: max|diff| 2.98e-07 (<1e-4). CLIP ViT viết lại 4D [1,768,1,50]: max|diff| 1.9e-06, cos 1.0000000.
- TFLite vs PyTorch 1 tile: PSNR 143.3 dB (>45), max|diff| 4.5e-07; CLIP cos 1.000000 (>0.999). tflite_tiled vs pytorch_tiled: |dPSNR| max 0.006 dB (<0.05), lệch tối đa 1 mức 8-bit. CPU PC (i5-13600KF, 8 luồng): 1.84 s/tile (115 tile).
- GPU Analyzer: cả 2 model "compatible with GPU delegate", 0 warning, 0 tensor >4D, không activation nào batch≠1. VLU-Net 2943 op (có TRANSPOSE 468, SLICE 260, BATCH_MATMUL 120, L2_NORMALIZATION 120); CLIP 607 op. **CHƯA chạy thử GPU delegate trên máy thật** (Analyzer không bảo đảm 100%) → kiểm ở T07/T13.
- KẾT LUẬN CLIP resize: Android dùng bilinear (`createScaledBitmap(filter=true)`) như mặc định; so bicubic chênh PSNR ≤0.19 dB (lowlight, loại khác ≤0.1), cos vector thấp nhất 0.949 (noise), thấp nhất theo loại: haze .982, rain .992, blur .989, lowlight .991. (Mô phỏng bằng torch bilinear không antialias, chưa đo trên Android.)
  - `data/ref/tflite_tiled` dùng CLIP bicubic. PSNR bilinear của lowlight để đối chiếu Android: lol_146 24.03 (bicubic 24.18), lol_493 15.87 (16.01), lol_748 24.03 (24.22), lol_79 22.44 (22.62). T07: so vector CLIP Android với `data/ref/clip_vec/*.npy` (bicubic) chỉ kỳ vọng cos ≥0.94, không phải 0.99.
  - Offset center crop làm tròn nửa về số chẵn như torchvision (Kotlin `Math.rint`).
- `data/ref/`: pytorch_full, pytorch_tiled, tflite_tiled (20 PNG mỗi thư mục), clip_vec/*.npy, tile_ref.npz (1 tile haze góc trái trên: tile, clip, d, y), DONE.txt.

## 30/11/2026 – Cập nhật quy ước (thay mục "Tiling"/"CLIP" ở trên)
- Tiling: chồng lấn O=128 (S=128), ramp(i) = min(1, (min(i,255-i)+1)/129). Đo bằng colab/T08_overlap.py trên 20 ảnh: O=32 28.40 dB/115 tile; 64 28.59/126; 96 28.77/145; 128 28.87/176.
- CLIP trên Android: bicubic anti-alias (ml/Bicubic.kt) giống test.py, bỏ createScaledBitmap.

## 30/11/2026 – Kiểm chứng cuối (sau khi đổi O=128 + CLIP bicubic)
- Unit 7/7, instrumented 4/4 trên emulator Android 10. Khôi phục trên Android so Python 95–103 dB; mAP tổng lệch <= 0.001.
- mAP tổng (trước -> sau): det 0.569 -> 0.763, seg 0.643 -> 0.759 (colab/yolo_ref_results.csv).
- UI: detection toàn bộ 872 s, segmentation 13 s, benchmark CPU 286 s; GPU/HYBRID "Không hỗ trợ"; xuất CSV được; không crash.
- Benchmark CPU emulator: CLIP 83.8±2.3, VLU-Net 4917±76, tổng 5001±76 ms/tile.

## 30/11/2026 – GPU chạy thật, bộ ca thử tay, sửa lỗi (thay các mục GPU ở trên)
- GPU lần chạy thật đầu: VLU-Net chỉ 109/2943 phép lên GPU (L2_NORMALIZATION, broadcasting, batch != 1). Viết lại trong T04_export.py.
- Emulator -gpu host: lỗi glGetBufferParameteri64v (cả model 1 conv). Android 15 + `-feature GLESDynamicVersion,Vulkan,GuestAngle` thì qua được.
- TFLite 1.4.2 backend OpenGL không có TRANSPOSE (graph VLU 600, CLIP 303 TRANSPOSE). Đổi sang LiteRT 2.4.1: CPU giữ Interpreter, GPU dùng CompiledModel (fp32, disableAutoFallbackToCpu); Kotlin 2.4.0.
- Còn 1 phép RELU_0_TO_1 (clamp cuối) -> bỏ khỏi graph; Kotlin readTile và T04_verify tự clamp. Export lại: tflite vs torch 123.72 dB, worst |dPSNR| 0.0059 dB.
- Kết quả: CLIP 2148/2148, VLU-Net 6302/6302 node trên GPU. Test trên thiết bị 8/8 (Android 15), unit 7/7; ảnh GPU và GPU+CPU so Python 92-106 dB; mAP tổng không đổi.
- Bộ ca thử Android 10: 27 ca; sửa lỗi PNG trong suốt ra mảng đen, thông báo ảnh hỏng. Trình chọn ảnh của emulator không hiện gì ở mục Recent (chọn qua Downloads).
- Bộ ca GPU Android 15: 5 loại suy giảm, đổi chế độ, lưu ảnh (92.2 dB so Python), nạp lại model 10 lần (PSS 1072 -> 1084 MB), huỷ, xoay, benchmark, mAP, giết tiến trình, monkey: đạt.
- Chồng lấn đo lại trên 40 ảnh tách riêng: 32/64/96/128 px = 28.24/28.40/28.70/28.90 dB.
- Benchmark emulator Android 15 (GPU RTX 4070 của PC), ms/tile: GPU 201.5±4.8, GPU+CPU 272.3±3.6, CPU 4999±46 (deliverables/benchmark_emulator_android15.csv). Không đại diện cho điện thoại.
- Chạy lại bộ ca thử Android 10 với bản code cuối: 29/29 đạt (TC09 phải so lại bằng `py -X utf8`, script thiếu cờ này; ảnh lưu so Python 94.7 dB). TC28/29: chọn GPU báo "Không hỗ trợ", không crash.
- Build từ bản clone mới (chỉ thêm 4 file .tflite): assembleDebug + unit 7/7 đạt. Zip source giải nén ra build được (không kèm model, ảnh test).
- Đóng gói: APK 606 MB (ký v2, CN=Nhom28), zip source 48 file, test_images 5 loại x (input, gt, restored) x 4. APK release cài trên emulator: Android 10 CPU và Android 15 GPU đều ra 33.27 dB với ảnh mưa, không crash.
