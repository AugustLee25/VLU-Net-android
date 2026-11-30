# T14 – Đóng gói và nộp bài

**Hạn:** trước ngày thi cuối kỳ **7 ngày** (điền ngày cụ thể: `____`).

## Bước làm
1. **APK release**: tạo keystore riêng của nhóm (không commit keystore), `gradlew assembleRelease`, đặt tên `VLUNet_Nhom28_v1.0.apk`. Không bật minify cho lớp LiteRT (nếu bật R8 phải thêm keep rule cho `org.tensorflow.lite.**` / `com.google.ai.edge.litert.**`). Cài thử APK release trên máy thật.
2. Upload APK lên Google Drive/OneDrive, chia sẻ "Anyone with the link – Viewer", lấy link.
3. **Zip source**: `deliverables/Nhom28_source.zip` gồm `android/` (bỏ `build/`, `.gradle/`, `.idea/`, `local.properties`, `*.jks`), `colab/` (notebook + script), `README.md`. Model .tflite quá lớn → không đưa vào zip; ghi link Drive tới thư mục `models/` trong HUONG_DAN.
4. **HUONG_DAN.txt** (tuỳ chọn nhưng nên có): cách cài APK, cách dùng 4 màn hình, định nghĩa 3 chế độ benchmark, nguồn model/weights, cách tái tạo TFLite (chạy notebook T04/T05), link APK, link model.
5. **Thư mục Teams** tên `28` (ID_Nhom trong sheet của thầy): đặt
   - `Nhom28_source.zip`
   - `APK_link.txt` (link chia sẻ APK)
   - `test_images/` (một số ảnh test 5 loại: input, gt, restored)
   - `HUONG_DAN.txt`
6. Chuẩn bị sẵn trong `deliverables/` bản sao đúng cấu trúc trên trước khi upload.

## Hoàn thành khi
- Thư mục `deliverables/` đủ file; thư mục Teams đã upload; link APK mở được ở chế độ ẩn danh.
