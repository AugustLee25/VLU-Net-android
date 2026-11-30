package com.nhom28.vlunet.ml

import android.content.Context
import android.graphics.Bitmap
import java.io.Closeable
import kotlin.math.round

const val YOLO_SIZE = 640

/** Thông tin letterbox để đổi toạ độ từ không gian 640x640 về ảnh gốc. */
class Letterbox(val r: Float, val left: Int, val top: Int, val newW: Int, val newH: Int, val imageW: Int, val imageH: Int)

/** Chỉ số và trọng số (thang 2048) của một trục nội suy, đúng công thức resize của OpenCV. */
internal class BilinearAxis(src: Int, dst: Int) {
    val i0 = IntArray(dst)
    val i1 = IntArray(dst)
    val w0 = IntArray(dst)
    val w1 = IntArray(dst)

    init {
        val scale = 1.0 / (dst.toDouble() / src)
        for (d in 0 until dst) {
            var f = ((d + 0.5) * scale - 0.5).toFloat()
            var i = kotlin.math.floor(f).toInt()
            f -= i
            if (i < 0) { i = 0; f = 0f }
            if (i >= src - 1) { i = src - 1; f = 0f }
            i0[d] = i
            i1[d] = minOf(i + 1, src - 1)
            w0[d] = Math.rint(((1f - f) * 2048f).toDouble()).toInt()
            w1[d] = Math.rint((f * 2048f).toDouble()).toInt()
        }
    }
}

/** Giữ tỉ lệ, pad xám 114, ghi RGB [0,1] vào buffer (NHWC hoặc NCHW tuỳ model). */
fun letterbox(image: Bitmap, nchw: Boolean, out: java.nio.ByteBuffer): Letterbox {
    val r = minOf(YOLO_SIZE.toFloat() / image.width, YOLO_SIZE.toFloat() / image.height)
    // kotlin.math.round làm tròn nửa về chẵn, giống round() của colab/yolo_ref.py
    val newW = round(image.width * r).toInt()
    val newH = round(image.height * r).toInt()
    val left = round((YOLO_SIZE - newW) / 2f - 0.1f).toInt()
    val top = round((YOLO_SIZE - newH) / 2f - 0.1f).toInt()
    // Bilinear fixed-point 11 bit giống cv2.INTER_LINEAR. Nội suy float lệch ±1 ở ~12% pixel,
    // đủ đảo thứ hạng hai box sát score và làm mAP lệch hơn 0.02 so với Python (README mục 11).
    val w = image.width
    val h = image.height
    val src = image.pixels()
    val n = YOLO_SIZE * YOLO_SIZE
    val rgb = FloatArray(n * 3) { 114 / 255f }
    val xs = BilinearAxis(w, newW)
    val ys = BilinearAxis(h, newH)
    for (y in 0 until newH) {
        val row0 = ys.i0[y] * w
        val row1 = ys.i1[y] * w
        for (x in 0 until newW) {
            val o = ((top + y) * YOLO_SIZE + left + x) * 3
            for (c in 0..2) {
                val shift = 16 - 8 * c
                val a = (src[row0 + xs.i0[x]] shr shift and 255) * xs.w0[x] + (src[row0 + xs.i1[x]] shr shift and 255) * xs.w1[x]
                val b = (src[row1 + xs.i0[x]] shr shift and 255) * xs.w0[x] + (src[row1 + xs.i1[x]] shr shift and 255) * xs.w1[x]
                val v = (((ys.w0[y] * (a shr 4)) shr 16) + ((ys.w1[y] * (b shr 4)) shr 16) + 2) shr 2
                rgb[o + c] = v.coerceIn(0, 255) / 255f
            }
        }
    }
    out.putFloats(if (nchw) FloatArray(n * 3) { rgb[(it % n) * 3 + it / n] } else rgb)
    return Letterbox(r, left, top, newW, newH, image.width, image.height)
}

/**
 * Giải mã output YOLO11: mỗi anchor = cx,cy,w,h + 80 điểm lớp (+ 32 hệ số mask).
 * shape [1,channels,anchors] hoặc [1,anchors,channels]; box chuẩn hoá 0..1 theo ảnh letterbox 640 (xem T05).
 */
fun decodeYolo(out: FloatArray, shape: IntArray, lb: Letterbox, conf: Float, maxDet: Int): List<Det> {
    val channelsFirst = shape[1] < shape[2]
    val channels = if (channelsFirst) shape[1] else shape[2]
    val anchors = if (channelsFirst) shape[2] else shape[1]
    fun at(c: Int, i: Int) = if (channelsFirst) out[c * anchors + i] else out[i * channels + c]

    val found = ArrayList<Det>()
    for (i in 0 until anchors) {
        var cls = 0
        var score = at(4, i)
        for (c in 1 until 80) if (at(4 + c, i) > score) { score = at(4 + c, i); cls = c }
        if (score < conf) continue
        // Không dùng biến scale chọn theo nhánh: ART (API 29) từng cho scale = 0 ở lần chạy đầu (README mục 11).
        val cx = at(0, i) * YOLO_SIZE
        val cy = at(1, i) * YOLO_SIZE
        val bw = at(2, i) * YOLO_SIZE
        val bh = at(3, i) * YOLO_SIZE
        val coef = if (channels > 84) FloatArray(channels - 84) { at(84 + it, i) } else null
        found.add(Det(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, cls, score, coef = coef))
    }
    // NMS trên toạ độ letterbox rồi mới đổi về ảnh gốc và cắt vào khung ảnh
    fun x(v: Float) = ((v - lb.left) / lb.r).coerceIn(0f, lb.imageW.toFloat())
    fun y(v: Float) = ((v - lb.top) / lb.r).coerceIn(0f, lb.imageH.toFloat())
    return nms(found, 0.45f, maxDet).map { Det(x(it.x1), y(it.y1), x(it.x2), y(it.y2), it.cls, it.score, coef = it.coef) }
}

/** NMS theo từng lớp. */
fun nms(dets: List<Det>, iouThr: Float, maxDet: Int): List<Det> {
    val keep = ArrayList<Det>()
    for (d in dets.sortedByDescending { it.score }) {
        if (keep.none { it.cls == d.cls && Metrics.boxIou(it, d) > iouThr }) keep.add(d)
        if (keep.size == maxDet) break
    }
    return keep
}

/** YOLO11n object detection (chạy CPU). */
class YoloDetector(context: Context) : Closeable {
    private val model = TfModel(context, "yolo11n_fp32.tflite", false)
    private val nchw = model.inputShapes[0][1] == 3
    private val input = floatBuffer(YOLO_SIZE * YOLO_SIZE * 3)
    private val shape = model.outputShapes[0]
    private val output = floatBuffer(shape[1] * shape[2])

    fun detect(image: Bitmap, conf: Float): List<Det> {
        val lb = letterbox(image, nchw, input)
        model.run(arrayOf(input), 0 to output)
        return decodeYolo(output.getFloats(), shape, lb, conf, 300)
    }

    override fun close() = model.close()
}
