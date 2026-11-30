# T08 – Chia tile 256×256 và ghép lại đúng kích thước gốc

**Mục tiêu:** Khôi phục ảnh kích thước bất kỳ (yêu cầu 5 của thầy).

## Thuật toán (file `ml/Tiler.kt`, thuần Kotlin trên `FloatArray` HWC, không phụ thuộc Android → unit test được)
1. Ảnh H×W. `T = 256`, `S = 224` (chồng lấn 32).
2. Pad reflect sang phải/dưới để `H' ≥ T`, `W' ≥ T` và `(H'-T) % S == 0`, `(W'-T) % S == 0`.
3. Duyệt `y = 0, S, 2S…, H'-T` và `x` tương tự: cắt tile, gọi `restoreTile`, cộng vào `acc` với trọng số `w` (cửa sổ dốc tuyến tính trong 32 px biên, =1 ở giữa; trọng số tối thiểu > 0 để không chia cho 0), cộng `w` vào `wsum`.
4. `out = acc / wsum`, cắt về `[0,H)×[0,W)`.
5. Vector CLIP tính **một lần** cho toàn ảnh gốc, dùng chung cho mọi tile.
6. Trả về kèm số tile và thời gian từng giai đoạn (CLIP, tổng các tile, ghép).

## Unit test (`app/src/test/.../TilerTest.kt`, JUnit)
- Với `restoreTile = identity`: ảnh ngẫu nhiên kích thước 256×256, 300×457, 100×80 (nhỏ hơn tile) → output trùng input (sai số < 1e-5) và đúng kích thước gốc.
- Số tile đúng: 256×256 → 1; 480×480 → 4.

## Hoàn thành khi
- Test JVM pass (`gradlew testDebugUnitTest`).
- Ảnh test thật (vd. haze 550×413) khôi phục được, không thấy đường nối, PSNR so với `ref_tflite_tiled` > 40 dB (CPU).

## Lưu ý
- Đây là thuật toán giống `restore_tiled` của T03 – phải giữ đúng `T`, `S`, cách pad, cửa sổ trọng số để so sánh được với Python.
