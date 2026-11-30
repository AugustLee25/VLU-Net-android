# T02 – Chuẩn bị ảnh test 5 loại suy giảm

**Mục tiêu:** 3–5 cặp ảnh (suy giảm, sạch) cho mỗi loại, lấy từ đúng tập test của paper (Setting 2 / Bảng III).

| Loại | Thư mục | Tập test | Ghi chú |
|---|---|---|---|
| haze | `haze` | SOTS-outdoor (RESIDE) | nhiều xe/người – tốt cho YOLO |
| rain | `rain` | Rain100L (test) | |
| noise | `noise` | CBSD68, σ = 25 | tự tạo nhiễu |
| blur | `blur` | GoPro (test) | đường phố, có người/xe |
| lowlight | `lowlight` | LOL (eval15) | đồ vật trong nhà |

## Bước làm
1. Tìm bộ dữ liệu trên Kaggle / HuggingFace / GitHub (vd. CBSD68: repo `clausmichele/CBSD68-dataset`; bộ khác tìm theo tên). Chỉ cần phần test.
2. Lọc ảnh **có vật thể COCO**: chạy `ultralytics` YOLO11n trên ảnh sạch, giữ ảnh có ≥1 detection conf ≥ 0.5 (ưu tiên 2–6 vật thể). Chọn 3–5 ảnh/loại.
3. Noise: `noisy = clip(clean/255 + N(0, 25/255), 0, 1)` với `np.random.seed(0)`, lưu **PNG** (không JPEG).
4. Cạnh dài > 640 thì resize giữ tỉ lệ (GoPro 1280×720 → 640×360) để điện thoại chạy kịp. Ghi việc resize vào NHAT_KY (PSNR sẽ lệch paper một chút).
5. Lưu `data/test_images/<loai>/input/<ten>.png` và `data/test_images/<loai>/gt/<ten>.png` (cùng tên, cùng kích thước).
6. Script tạo dữ liệu: `colab/make_test_images.py` (chạy lại được).

## Hoàn thành khi
- 5 thư mục, mỗi thư mục 3–5 cặp input/gt PNG cùng tên, cùng kích thước.
- `data/test_images/README.txt`: nguồn từng ảnh, kích thước, số vật thể YOLO thấy trên ảnh sạch.
- Bản sao trên Drive `PTUDDD_N28/test_images/` cho T03–T05.
