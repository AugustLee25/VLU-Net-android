#!/usr/bin/env bash
# Đóng gói bài nộp (T14) vào deliverables/. Chạy bằng Git Bash từ bất kỳ đâu: bash deliverables/dong_goi.sh
set -euo pipefail
unset MSYS_NO_PATHCONV  # nếu còn đặt, 7-Zip hiểu sai đường dẫn /f/... và ghi zip ra chỗ khác
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/deliverables"
SEVENZIP="/c/Program Files/7-Zip/7z.exe"
export JAVA_HOME="${JAVA_HOME:-C:/Program Files/Android/Android Studio/jbr}"

(cd "$ROOT/android" && ./gradlew assembleRelease -q --console=plain)
cp "$ROOT/android/app/build/outputs/apk/release/app-release.apk" "$OUT/VLUNet_Nhom28_v1.0.apk"

# Zip source: không kèm build, cache, keystore, model .tflite
rm -f "$OUT/Nhom28_source.zip"
(cd "$ROOT" && "$SEVENZIP" a -tzip -bso0 -bsp0 "$OUT/Nhom28_source.zip" README.md android colab \
    '-xr!build' '-xr!.gradle' '-xr!.idea' '-xr!.kotlin' '-xr!local.properties' '-xr!__pycache__' \
    '-xr!*.jks' '-xr!*.tflite' '-xr!*.ckpt' '-xr!*.pth' '-xr!*.7z' '-xr!*.npy')

# Ảnh test: input, gt và restored (output TFLite tiled tham chiếu)
rm -rf "$OUT/test_images"
for t in haze rain noise blur lowlight; do
    for k in input gt; do
        mkdir -p "$OUT/test_images/$t/$k" && cp "$ROOT/data/test_images/$t/$k/"*.png "$OUT/test_images/$t/$k/"
    done
    if compgen -G "$ROOT/data/ref/tflite_tiled/$t/*.png" >/dev/null; then
        mkdir -p "$OUT/test_images/$t/restored" && cp "$ROOT/data/ref/tflite_tiled/$t/"*.png "$OUT/test_images/$t/restored/"
    fi
done
ls -la "$OUT"
