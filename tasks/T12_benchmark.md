# T12 – Benchmark GPU / GPU+CPU / CPU (warm-up 5, trung bình 50)

**Mục tiêu:** Đo và hiển thị thời gian suy luận trong app đúng yêu cầu 6.

## Bước làm
1. `ml/Benchmark.kt`:
   ```kotlin
   data class Stats(val meanMs: Double, val minMs: Double, val maxMs: Double, val stdMs: Double)
   suspend fun measure(warmup: Int = 5, runs: Int = 50, block: () -> Unit): Stats  // System.nanoTime
   ```
   Chỉ đo `interpreter.run(...)` (không tính tiền xử lý) cho số liệu model; đo riêng thêm "end-to-end 1 tile" (tiền xử lý + run + hậu xử lý).
2. Với mỗi Backend (GPU, HYBRID, CPU): tạo Interpreter mới → đo **CLIP** (224) và **VLU-Net** (1 tile 256 cố định, vector CLIP cố định) → ghi Stats → đóng Interpreter. Ghi thêm thời gian khởi tạo Interpreter/delegate (đo riêng, không gộp).
3. `ui/BenchmarkScreen.kt`:
   - Checkbox chọn chế độ, nút "Chạy benchmark", tiến độ `chế độ – lần i/55`.
   - Bảng: Chế độ | CLIP mean±std | VLU-Net mean±std | Tổng 1 tile | min/max; ô "Không hỗ trợ" nếu GPU không dùng được.
   - Thông tin thiết bị: `Build.MODEL`, `Build.VERSION.RELEASE`, `Build.SOC_MODEL` (API 31+, dưới thì bỏ qua), số nhân CPU.
   - Nút "Xuất CSV" → `Download/VLUNet_N28_benchmark.csv` qua MediaStore.
4. Giữ màn hình sáng khi chạy (`FLAG_KEEP_SCREEN_ON`); cảnh báo trong UI rằng CPU có thể mất vài phút (50 lần × vài giây).

## Hoàn thành khi
- Chạy đủ 3 chế độ trên máy thật, bảng hiển thị trong app, CSV xuất được; kết quả + tên máy chép vào NHAT_KY và dùng cho báo cáo.

## Lưu ý
- Định nghĩa 3 chế độ đúng như README mục 5 – ghi rõ trong báo cáo/HUONG_DAN rằng "GPU+CPU" = CLIP chạy CPU, VLU-Net chạy GPU (và op không hỗ trợ được delegate tự đẩy về CPU).
- Nhiệt độ ảnh hưởng kết quả: chạy CPU sau cùng hoặc nghỉ giữa các chế độ; ghi chú điều kiện đo.
