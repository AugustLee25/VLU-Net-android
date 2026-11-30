# T00 – Chuẩn bị môi trường máy local

**Mục tiêu:** Máy Windows có đủ công cụ để build app Android và chạy lên điện thoại.

**Hiện trạng (kiểm tra 30/11/2026):** có Java, Git, 7-Zip (`C:\Program Files\7-Zip\7z.exe`), GPU NVIDIA, Python 3.14. **Chưa có** Android Studio, Android SDK, `adb`. Ổ F: còn ~132 GB.

## Bước làm
1. Cài **Android Studio** bản ổn định mới nhất (`winget install Google.AndroidStudio`).
2. Android Studio → SDK Manager: cài SDK Platform 35, Build-Tools 35, Platform-Tools; (tuỳ chọn) Emulator + system image API 29 x86_64 để thử Android 10.
3. Thêm `%LOCALAPPDATA%\Android\Sdk\platform-tools` vào PATH; đặt `ANDROID_HOME`.
4. Dùng JDK 17 đi kèm Android Studio (JBR) cho Gradle.
5. Điện thoại thật: bật Developer options + USB debugging, `adb devices` thấy máy.
6. Tạo các thư mục theo README mục 7 nếu chưa có.

## Hoàn thành khi
- `adb version` và `adb devices` chạy được (≥1 thiết bị hoặc emulator).
- Tạo thử project trống trong Android Studio build thành công.
- Ghi phiên bản Android Studio, SDK, thông tin điện thoại (Android version, chip, GPU) vào `tasks/NHAT_KY.md`.

## Lưu ý
- Không cài PyTorch local để convert: Python 3.14 quá mới cho torch/ai-edge-torch → convert trên Colab (T04).
- GPU delegate trên emulator thường không chạy được → benchmark GPU phải đo trên **máy thật**.
