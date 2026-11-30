# T13 – Kiểm chứng tổng thể trên máy thật

**Mục tiêu:** Đảm bảo mọi yêu cầu của thầy chạy được trên điện thoại Android 10+ trước khi nộp.

## Checklist (đánh dấu và ghi số liệu vào NHAT_KY)
- [ ] Cài APK debug trên máy thật Android ≥ 10 (nếu có, thử thêm 1 máy/emulator API 29).
- [ ] Khôi phục đủ 5 loại × 3–5 ảnh ở chế độ CPU; ảnh lớn hơn 256 được chia tile, ghép đúng kích thước gốc, không lộ đường nối.
- [ ] PSNR trên app ≈ bảng `ref_tflite_tiled` (±0.1 dB). Lệch nhiều → so từng bước: vector CLIP, 1 tile, tiling.
- [ ] Chế độ GPU và GPU+CPU: ảnh khôi phục giống CPU (PSNR giữa hai output > 35 dB); nếu GPU cho ảnh sai màu/NaN → ghi lại, kiểm tra precision fp32.
- [ ] Detection: bảng mAP trước/sau hiển thị, khớp Python (≤ 0.02).
- [ ] Segmentation: bảng mask mAP trước/sau hiển thị, khớp Python (≤ 0.03).
- [ ] Benchmark: 3 chế độ, warm-up 5 + 50 lần, hiển thị trong app, xuất CSV.
- [ ] Không crash khi: xoay màn hình, rời màn hình giữa chừng, GPU không hỗ trợ, chọn ảnh rất nhỏ (< 256).
- [ ] Bộ nhớ: theo dõi Android Studio Profiler khi chạy tất cả, không OOM.

## Hoàn thành khi
- Tất cả mục trên được đánh dấu hoặc ghi rõ lý do/giới hạn; chụp màn hình mỗi màn hình (dùng cho báo cáo) lưu vào `deliverables/screenshots/`.
