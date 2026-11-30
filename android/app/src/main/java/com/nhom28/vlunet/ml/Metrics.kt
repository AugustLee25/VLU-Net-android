package com.nhom28.vlunet.ml

import kotlin.math.log10

/** Một vật thể: box theo pixel ảnh gốc; mask (segmentation) là bitmap 1 bit/pixel của cả ảnh. */
class Det(
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,
    val cls: Int, val score: Float,
    var mask: LongArray? = null, val coef: FloatArray? = null,
)

/** Một ảnh = (dự đoán, ground truth). */
typealias ImageDets = Pair<List<Det>, List<Det>>

object Metrics {
    fun boxIou(a: Det, b: Det): Float {
        val inter = maxOf(0f, minOf(a.x2, b.x2) - maxOf(a.x1, b.x1)) * maxOf(0f, minOf(a.y2, b.y2) - maxOf(a.y1, b.y1))
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (union > 0) inter / union else 0f
    }

    fun maskIou(a: Det, b: Det): Float {
        val ma = a.mask!!
        val mb = b.mask!!
        var inter = 0
        var union = 0
        for (i in ma.indices) {
            inter += java.lang.Long.bitCount(ma[i] and mb[i])
            union += java.lang.Long.bitCount(ma[i] or mb[i])
        }
        return if (union > 0) inter.toFloat() / union else 0f
    }

    /** AP một lớp, nội suy 101 điểm kiểu COCO. */
    private fun ap(images: List<ImageDets>, cls: Int, thr: Float, iou: (Det, Det) -> Float): Double {
        val gts = images.map { img -> img.second.filter { it.cls == cls } }
        val nGt = gts.sumOf { it.size }
        val used = gts.map { BooleanArray(it.size) }
        val preds = images.flatMapIndexed { i, img -> img.first.filter { it.cls == cls }.map { i to it } }
            .sortedByDescending { it.second.score }
        val recall = DoubleArray(preds.size)
        val precision = DoubleArray(preds.size)
        var tp = 0
        preds.forEachIndexed { n, (i, p) ->
            var best = -1
            var bestIou = thr - 1e-6f
            gts[i].forEachIndexed { j, g ->
                if (!used[i][j]) {
                    val v = iou(p, g)
                    if (v >= bestIou) { best = j; bestIou = v }
                }
            }
            if (best >= 0) { used[i][best] = true; tp++ }
            recall[n] = tp.toDouble() / nGt
            precision[n] = tp.toDouble() / (n + 1)
        }
        for (n in preds.size - 2 downTo 0) precision[n] = maxOf(precision[n], precision[n + 1])
        var sum = 0.0
        var n = 0
        for (r in 0..100) {
            while (n < preds.size && recall[n] < r / 100.0 - 1e-9) n++
            if (n < preds.size) sum += precision[n]
        }
        return sum / 101
    }

    /** Trung bình AP trên các lớp có ground truth; NaN nếu không có ground truth nào. */
    fun meanAp(images: List<ImageDets>, thr: Float, iou: (Det, Det) -> Float): Double {
        val classes = images.flatMap { it.second }.map { it.cls }.toSortedSet()
        return if (classes.isEmpty()) Double.NaN else classes.map { ap(images, it, thr, iou) }.average()
    }

    /** (mAP@0.5, mAP@0.5:0.95) */
    fun map(images: List<ImageDets>, iou: (Det, Det) -> Float): Pair<Double, Double> {
        val all = (0..9).map { meanAp(images, 0.5f + 0.05f * it, iou) }
        return all[0] to all.average()
    }

    /** PSNR trên 3 kênh RGB 8-bit từ mảng pixel ARGB. */
    fun psnr(a: IntArray, b: IntArray): Double {
        var se = 0L
        for (i in a.indices) for (s in intArrayOf(16, 8, 0)) {
            val d = (a[i] shr s and 255) - (b[i] shr s and 255)
            se += (d * d).toLong()
        }
        return 10 * log10(255.0 * 255.0 / (se.toDouble() / (a.size * 3)))
    }
}
