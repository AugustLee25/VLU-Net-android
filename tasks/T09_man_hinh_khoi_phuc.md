# T09 – Màn hình Khôi phục ảnh

**Mục tiêu:** Người dùng chọn ảnh test (theo 5 loại) hoặc ảnh từ máy, chọn chế độ GPU/HYBRID/CPU, bấm Khôi phục, xem kết quả.

## Giao diện (`ui/RestoreScreen.kt` + `RestoreViewModel`)
- Chọn loại suy giảm (5 chip: Haze, Rain, Noise, Blur, Low-light) → lưới ảnh thumbnail; nút "Chọn từ thư viện" (Photo Picker).
- SegmentedButton chọn Backend: GPU / GPU+CPU / CPU.
- Nút "Khôi phục" → thanh tiến độ theo số tile (`tile i/n`).
- Kết quả: ảnh Trước / Sau cạnh nhau (hoặc thanh trượt so sánh), có thể bấm phóng to.
- Thông tin: kích thước ảnh, số tile, thời gian CLIP, thời gian VLU-Net (tổng + trung bình/tile), tổng thời gian; **PSNR(input, GT)** và **PSNR(restored, GT)** khi ảnh có GT.
- Nút "Lưu ảnh" → lưu PNG vào `Pictures/VLUNet_N28/` qua MediaStore.
- Ảnh khôi phục được giữ trong ViewModel (cache theo tên ảnh + backend) để màn hình Detection/Segmentation dùng lại, không chạy lại.
- Nút "Khôi phục tất cả ảnh test" chạy lần lượt toàn bộ bộ test (dùng cho T10/T11).

## Lưu ý
- Không chạy suy luận trên main thread; huỷ được khi rời màn hình (`viewModelScope`).
- Ảnh từ thư viện lớn hơn 1024 cạnh → hỏi/scale xuống 1024 (thông báo cho người dùng) để tránh chạy quá lâu.

## Hoàn thành khi
- Cả 5 loại khôi phục được trên máy thật ở chế độ CPU, ảnh hiển thị đúng màu/kích thước, PSNR(restored) > PSNR(input) và gần số `ref_tflite_tiled` trong NHAT_KY.
