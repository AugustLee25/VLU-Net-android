# T06 – Tạo khung project Android

**Mục tiêu:** Project `F:\PTUDDD\android\` build được, có 4 màn hình rỗng, nạp được file model từ assets.

## Thông số
- Kotlin + Jetpack Compose (Material 3), Navigation Compose, 1 Activity. (Theo đúng kiểu học trong *Android Basics with Compose* của môn.)
- `applicationId = "com.nhom28.vlunet"`, `minSdk = 29` (Android 10), `targetSdk = compileSdk = 35`.
- Phụ thuộc ML (lấy phiên bản ổn định mới nhất trên Maven Google):
  - `com.google.ai.edge.litert:litert`, `litert-gpu`, `litert-gpu-api`, `litert-support`
  - (nếu LiteRT gặp lỗi tương thích: dùng `org.tensorflow:tensorflow-lite`, `tensorflow-lite-gpu`, `tensorflow-lite-gpu-api`, `tensorflow-lite-support` – cùng API `Interpreter`)
- `kotlinx-coroutines-android`, `lifecycle-viewmodel-compose`.

## Bước làm
1. Android Studio → New Project → Empty Activity (Compose) → thư mục `F:\PTUDDD\android`.
2. `app/build.gradle.kts`: `androidResources { noCompress += "tflite" }` (bắt buộc để memory-map model). Bật `buildFeatures { compose = true }`.
3. `AndroidManifest.xml`: `android:largeHeap="true"`. Không cần quyền camera/internet; chọn ảnh từ máy bằng Photo Picker (`ActivityResultContracts.PickVisualMedia`, không cần quyền).
4. Copy 4 file từ `F:\PTUDDD\models\` vào `app/src/main/assets/models/`; copy `F:\PTUDDD\data\test_images\` vào `app/src/main/assets/test_images/`.
5. Hàm tiện ích `loadModel(context, path): MappedByteBuffer` dùng `assets.openFd(path)` + `FileChannel.map`.
6. Navigation: `restore`, `detect`, `segment`, `benchmark` – thanh điều hướng dưới (NavigationBar).
7. Một `TestImageRepository` liệt kê ảnh trong `assets/test_images/<loai>/input` và tìm file `gt` cùng tên.
8. Thêm `.gitignore` chuẩn Android; KHÔNG commit `assets/models/*.tflite` nếu đẩy lên git (file quá lớn).

## Hoàn thành khi
- `gradlew assembleDebug` thành công; cài lên máy, 4 tab chuyển được, màn hình Restore hiện danh sách ảnh test theo 5 loại.
- Log khi mở app in kích thước 4 model đọc được từ assets.
