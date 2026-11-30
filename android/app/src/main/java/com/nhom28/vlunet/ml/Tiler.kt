package com.nhom28.vlunet.ml

import kotlin.math.min

/** Chia tile 256x256 (chồng lấn 128, đo ở colab/T08_overlap.py) và ghép lại. Thuần Kotlin, ảnh là FloatArray HWC RGB. */
object Tiler {
    const val T = 256
    const val O = 128
    const val S = T - O

    fun paddedLength(l: Int) = if (l <= T) T else T + (l - T + S - 1) / S * S

    /** numpy 'reflect': không lặp mép, lặp chu kỳ nếu phần pad dài hơn ảnh. */
    fun reflect(i: Int, n: Int): Int {
        if (n == 1) return 0
        val k = i % (2 * (n - 1))
        return if (k < n) k else 2 * (n - 1) - k
    }

    fun tileCount(h: Int, w: Int) = ((paddedLength(h) - T) / S + 1) * ((paddedLength(w) - T) / S + 1)

    fun ramp(i: Int) = min(1f, (min(i, T - 1 - i) + 1) / (O + 1f))

    /** process nhận tile 256x256x3 (bộ đệm dùng lại giữa các lần gọi) và trả về tile đã khôi phục. */
    fun restore(
        img: FloatArray, h: Int, w: Int,
        onTile: (Int, Int) -> Unit = { _, _ -> },
        process: (FloatArray) -> FloatArray,
    ): FloatArray {
        val ph = paddedLength(h)
        val pw = paddedLength(w)
        val acc = FloatArray(h * w * 3)
        val wsum = FloatArray(h * w)
        val tile = FloatArray(T * T * 3)
        val total = tileCount(h, w)
        var done = 0
        for (y0 in 0..ph - T step S) for (x0 in 0..pw - T step S) {
            for (y in 0 until T) {
                val sy = reflect(y0 + y, h)
                for (x in 0 until T) {
                    System.arraycopy(img, (sy * w + reflect(x0 + x, w)) * 3, tile, (y * T + x) * 3, 3)
                }
            }
            val out = process(tile)
            for (y in 0 until min(T, h - y0)) for (x in 0 until min(T, w - x0)) {
                val k = ramp(y) * ramp(x)
                val p = (y0 + y) * w + x0 + x
                wsum[p] += k
                for (c in 0..2) acc[p * 3 + c] += k * out[(y * T + x) * 3 + c]
            }
            onTile(++done, total)
        }
        for (i in acc.indices) acc[i] /= wsum[i / 3]
        return acc
    }
}
