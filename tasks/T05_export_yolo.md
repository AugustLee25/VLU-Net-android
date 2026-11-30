# T05 – Export YOLO detect + segment, mAP tham chiếu Python (Colab)

**Mục tiêu:** `yolo11n_fp32.tflite`, `yolo11n-seg_fp32.tflite` + bảng mAP Python để đối chiếu Android.

## Bước làm (`colab/T05_yolo.ipynb`)
1. `pip install ultralytics`; `YOLO('yolo11n.pt').export(format='tflite', imgsz=640)`, tương tự `yolo11n-seg.pt`. Lấy file `*_float32.tflite` (không float16/int8), đổi tên như trên.
2. Ghi shape output **thực tế** (thường: detect `[1,84,8400]` = 4 box cx,cy,w,h + 80 lớp; seg `[1,116,8400]` = 4+80+32 hệ số + proto `[1,160,160,32]`). Kiểm tra toạ độ box là pixel 640 hay chuẩn hoá 0–1, thứ tự trục proto. Input `[1,640,640,3]` float32 [0,1] RGB, letterbox nền 114/255.
3. Viết decode **numpy thuần** (không dùng ultralytics) – bản mẫu để port Kotlin ở T10/T11: letterbox → infer → lọc conf 0.25 → NMS theo lớp IoU 0.45 → đổi toạ độ về ảnh gốc. Seg: `mask = sigmoid(coef @ proto)` → resize về ảnh → crop theo box → ngưỡng 0.5.
4. So decode numpy với `YOLO('..._float32.tflite').predict()` trên cùng ảnh: box/lớp phải trùng.
5. mAP:
   - Pseudo-GT = kết quả trên ảnh **gt**, conf ≥ 0.5.
   - Dự đoán trên ảnh **input** (suy giảm) và **restored** (`ref_tflite_tiled/` của T04).
   - mAP@0.5 và mAP@0.5:0.95 (nội suy 101 điểm kiểu COCO), theo từng loại và tổng; det dùng box IoU, seg dùng mask IoU.
6. Xuất `colab/yolo_ref_results.csv`: `loai, task(det/seg), mAP50_input, mAP50_restored, mAP50_95_input, mAP50_95_restored` + chép vào NHAT_KY.
7. Tải 2 file tflite về `F:\PTUDDD\models\`. Đặt decode + mAP numpy vào `colab/yolo_ref.py`.

## Hoàn thành khi
- 2 file YOLO fp32 + bảng mAP tham chiếu. Ghi trung thực kể cả khi restored không tốt hơn input.
