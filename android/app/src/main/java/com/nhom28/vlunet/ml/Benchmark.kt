package com.nhom28.vlunet.ml

import android.content.Context
import android.graphics.Bitmap
import kotlin.math.sqrt

const val WARMUP = 5
const val RUNS = 50

class Stats(samples: DoubleArray) {
    val mean = samples.average()
    val min = samples.min()
    val max = samples.max()
    val std = sqrt(samples.sumOf { (it - mean) * (it - mean) } / samples.size)
}

/** error != null khi chế độ không chạy được (vd. không hỗ trợ GPU). total = CLIP + VLU-Net (chỉ interpreter.run). */
class BenchResult(
    val backend: Backend, val initMs: Double = 0.0,
    val clip: Stats? = null, val vlu: Stats? = null, val total: Stats? = null, val endToEnd: Stats? = null,
    val error: String? = null,
)

/** Đo 1 ảnh: CLIP 224x224 + 1 tile 256x256 góc trái trên. 5 lần warm-up, trung bình 50 lần. */
fun benchmark(context: Context, backend: Backend, image: Bitmap, onRun: (Int) -> Unit): BenchResult {
    val start = System.nanoTime()
    VluNetRestorer(context, backend).use { model ->
        val initMs = (System.nanoTime() - start) / 1e6
        val rgb = image.toRgbFloats()
        val tile = FloatArray(Tiler.T * Tiler.T * 3)
        for (y in 0 until Tiler.T) for (x in 0 until Tiler.T) {
            val src = (Tiler.reflect(y, image.height) * image.width + Tiler.reflect(x, image.width)) * 3
            System.arraycopy(rgb, src, tile, (y * Tiler.T + x) * 3, 3)
        }
        val clip = DoubleArray(RUNS)
        val vlu = DoubleArray(RUNS)
        val e2e = DoubleArray(RUNS)
        for (i in 0 until WARMUP + RUNS) {
            onRun(i + 1)
            val t = System.nanoTime()
            model.prepareClip(image)
            val c = model.runClip()
            model.useClipOutput()
            model.prepareTile(tile)
            val v = model.runVlu()
            model.readTile()
            if (i >= WARMUP) {
                clip[i - WARMUP] = c
                vlu[i - WARMUP] = v
                e2e[i - WARMUP] = (System.nanoTime() - t) / 1e6
            }
        }
        return BenchResult(
            backend, initMs, Stats(clip), Stats(vlu),
            Stats(DoubleArray(RUNS) { clip[it] + vlu[it] }), Stats(e2e),
        )
    }
}
