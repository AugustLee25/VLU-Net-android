# T07 – Backend GPU / HYBRID / CPU và chạy CLIP + VLU-Net cho 1 tile

**Mục tiêu:** Lớp Kotlin chạy được 2 model VLU-Net ở 3 chế độ, cho ra ảnh 256×256 khôi phục đúng.

## Thiết kế (file `ml/Backend.kt`, `ml/VluNetRestorer.kt`)
```kotlin
enum class Backend { GPU, HYBRID, CPU }
// GPU   : CLIP = GPU delegate, VLU-Net = GPU delegate
// HYBRID: CLIP = CPU (XNNPACK, 4 luồng), VLU-Net = GPU delegate
// CPU   : cả hai CPU (XNNPACK, 4 luồng)
fun options(useGpu: Boolean): Interpreter.Options
```
- GPU: kiểm tra `CompatibilityList().isDelegateSupportedOnThisDevice`; dùng `GpuDelegate(compatList.bestOptionsForThisDevice)`, **precision fp32** (không cho phép fp16: `setPrecisionLossAllowed(false)` nếu API có) để đúng yêu cầu fp32. Không hỗ trợ → ném lỗi có thông báo "GPU không hỗ trợ", UI hiển thị thay vì crash.
- CPU: `setNumThreads(4)`, XNNPACK mặc định bật.
- Đóng `Interpreter` và `GpuDelegate` khi đổi chế độ (`close()`), tránh rò bộ nhớ.

## Tiền xử lý / hậu xử lý
1. **CLIP (cả ảnh):** cạnh ngắn → 224 (giữ tỉ lệ, bilinear hoặc theo kết luận T04 bước 7) → center crop 224×224 → float `(v/255 - mean)/std`, mean `[0.48145466,0.4578275,0.40821073]`, std `[0.26862954,0.26130258,0.27577711]`, NHWC RGB → output `FloatArray(512)`.
2. **VLU-Net (1 tile):** tile 256×256 RGB → float [0,1] NHWC; input thứ hai = vector 512 của CLIP. Dùng `runForMultipleInputsOutputs` với **index input đúng theo NHAT_KY (T04 bước 8)**. Output [1,256,256,3] → clamp [0,1] → Bitmap ARGB.
3. Dùng `ByteBuffer.allocateDirect(...).order(nativeOrder())` tái sử dụng, không cấp phát lại mỗi lần chạy.
4. Chạy trên `Dispatchers.Default`. **Lưu ý GPU delegate**: Interpreter dùng GPU phải được tạo và chạy trên cùng một thread → dùng một `Executors.newSingleThreadExecutor().asCoroutineDispatcher()` riêng cho mỗi Interpreter GPU.

## Kiểm thử
- Chạy trên 1 tile 256×256 cắt góc trái trên của 1 ảnh haze; so với tile tương ứng của `ref_tflite_tiled` (hoặc chạy lại Python cho đúng tile đó): PSNR giữa 2 kết quả > 40 dB ở chế độ CPU.
- In vector CLIP 5 số đầu, so với file `.npy` của T03 (cosine > 0.99).

## Hoàn thành khi
- Hàm `restoreTile(bitmap256, deg)` và `encodeClip(bitmap)` chạy đúng ở CPU; GPU và HYBRID chạy được (hoặc báo không hỗ trợ rõ ràng) trên máy thật.
