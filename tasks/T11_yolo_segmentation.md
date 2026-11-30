# T11 – YOLO Instance Segmentation + so sánh mask mAP trước/sau trên Android

**Mục tiêu:** Thao tác độc lập số 2 (tách hẳn khỏi T10: model riêng, màn hình riêng, bảng riêng).

## Bước làm
1. `ml/YoloSegmenter.kt` – port từ `colab/yolo_ref.py`:
   - Cùng letterbox như T10. Output 0 `[1,116,8400]` (4 box + 80 lớp + 32 hệ số), output 1 proto `[1,160,160,32]` – **xác nhận thứ tự trục theo NHAT_KY**.
   - Sau NMS: `mask = sigmoid(coef · proto)` (160×160) → bỏ phần pad letterbox → resize về kích thước ảnh gốc → chỉ giữ trong box → ngưỡng 0.5 → `BooleanArray`/bitmap.
   - Tối ưu: chỉ tính mask cho detection sau NMS (tối đa ~50).
2. `Metrics.kt` thêm `maskIou(a, b)`; AP dùng lại hàm của T10 với hàm IoU truyền vào (`(T, T) -> Float`).
3. `ui/SegmentationScreen.kt`: như Detection nhưng vẽ mask màu bán trong suốt theo lớp + bảng mask mAP50 / mAP50-95 input vs restored theo 5 loại.
4. Pseudo-GT: mask trên ảnh GT với conf ≥ 0.5.

## Hoàn thành khi
- Bảng mask mAP trên Android khớp cột seg của `colab/yolo_ref_results.csv` (sai lệch ≤ 0.03).
- Mask vẽ đúng vị trí vật thể trên cả ảnh dọc/ngang (kiểm tra letterbox).
