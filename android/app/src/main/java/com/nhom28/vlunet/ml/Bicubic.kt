package com.nhom28.vlunet.ml

import kotlin.math.abs

/** Nhân bicubic Keys a = -0.5. */
private fun cubic(v: Double): Double {
    val x = abs(v)
    val a = -0.5
    return when {
        x < 1 -> ((a + 2) * x - (a + 3)) * x * x + 1
        x < 2 -> (((x - 5) * x + 8) * x - 4) * a
        else -> 0.0
    }
}

/** Một trục: mỗi pixel đầu ra trong [first, first+count) -> pixel nguồn đầu tiên và các trọng số. */
private class CubicAxis(src: Int, dst: Int, first: Int, count: Int) {
    val start = IntArray(count)
    val weights: Array<FloatArray>

    init {
        val scale = src.toDouble() / dst
        val filterScale = maxOf(scale, 1.0) // thu nhỏ thì nới nhân ra (anti-alias)
        val support = 2.0 * filterScale
        weights = Array(count) { n ->
            val center = (first + n + 0.5) * scale
            val lo = maxOf((center - support + 0.5).toInt(), 0)
            val hi = minOf((center + support + 0.5).toInt(), src)
            start[n] = lo
            val w = DoubleArray(hi - lo) { cubic((lo + it - center + 0.5) / filterScale) }
            val sum = w.sum()
            FloatArray(w.size) { (w[it] / sum).toFloat() }
        }
    }
}

/**
 * Resize bicubic có anti-alias ảnh HWC RGB (h x w) về nh x nw rồi cắt ô size x size tại (top, left).
 * Cùng công thức với torchvision Resize(BICUBIC, antialias=True) mà code gốc dùng cho nhánh CLIP.
 */
fun resizeCropBicubic(img: FloatArray, h: Int, w: Int, nh: Int, nw: Int, top: Int, left: Int, size: Int): FloatArray {
    val ax = CubicAxis(w, nw, left, size)
    val ay = CubicAxis(h, nh, top, size)
    val y0 = ay.start[0]
    val y1 = ay.start[size - 1] + ay.weights[size - 1].size
    val tmp = FloatArray((y1 - y0) * size * 3) // lượt ngang, chỉ các hàng sẽ dùng
    for (y in y0 until y1) for (x in 0 until size) {
        val wx = ax.weights[x]
        for (c in 0..2) {
            var s = 0f
            for (k in wx.indices) s += wx[k] * img[(y * w + ax.start[x] + k) * 3 + c]
            tmp[((y - y0) * size + x) * 3 + c] = s
        }
    }
    val row = size * 3
    val out = FloatArray(size * row)
    for (y in 0 until size) {
        val wy = ay.weights[y]
        for (i in 0 until row) {
            var s = 0f
            for (k in wy.indices) s += wy[k] * tmp[(ay.start[y] - y0 + k) * row + i]
            out[y * row + i] = s
        }
    }
    return out
}
