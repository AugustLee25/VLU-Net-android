# T10 – YOLO Object Detection + so sánh mAP trước/sau trên Android

**Mục tiêu:** Thao tác độc lập số 1: phát hiện vật thể trên ảnh suy giảm và ảnh khôi phục, tính mAP so với pseudo-GT từ ảnh sạch.

## Bước làm
1. `ml/YoloDetector.kt` – port từ `colab/yolo_ref.py` (T05):
   - letterbox 640 (giữ tỉ lệ, pad 114/255), RGB float [0,1] NHWC.
   - Output `[1,84,8400]` (kiểm tra lại theo NHAT_KY): lấy lớp có điểm cao nhất, lọc conf ≥ 0.25, NMS theo lớp IoU 0.45, đổi toạ độ về ảnh gốc.
   - Chạy CPU mặc định (YOLO không nằm trong yêu cầu benchmark; cho phép chọn GPU nếu muốn).
2. `ml/Metrics.kt`: `iou(box, box)`, `averagePrecision(preds, gts, iouThr)` (nội suy 101 điểm, theo lớp, gộp trung bình các lớp có GT), `map50`, `map50_95` (ngưỡng 0.50:0.05:0.95). Unit test JVM với vài ca tay: dự đoán trùng GT → mAP = 1; không có dự đoán → 0.
3. `ui/DetectionScreen.kt`:
   - Với mỗi ảnh test: chạy YOLO trên **GT** (conf ≥ 0.5 → pseudo-GT), **input**, **restored** (lấy từ cache T09, chưa có thì khôi phục trước).
   - Hiển thị 3 ảnh có vẽ box + nhãn lớp + conf (Canvas Compose).
   - Bảng tổng hợp theo loại suy giảm và tổng: `mAP50 / mAP50-95` của input vs restored, cột chênh lệch (Δ).
   - Nút "Chạy toàn bộ bộ test".
4. Tên 80 lớp COCO để trong `assets/coco_labels.txt`.

## Hoàn thành khi
- Bảng mAP trên Android khớp `colab/yolo_ref_results.csv` (cột det) với sai lệch ≤ 0.02 (sai lệch nhỏ do resize/ảnh khôi phục trên điện thoại hơi khác).
- Unit test Metrics pass.
