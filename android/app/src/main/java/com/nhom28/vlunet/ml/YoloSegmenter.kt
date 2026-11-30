package com.nhom28.vlunet.ml

import android.content.Context
import android.graphics.Bitmap
import java.io.Closeable
import kotlin.math.ceil
import kotlin.math.exp

private const val P = 160 // kích thước proto
private const val K = 32  // số hệ số mask

/** YOLO11n-seg instance segmentation (chạy CPU). */
class YoloSegmenter(context: Context) : Closeable {
    private val model = TfModel(context, "yolo11n-seg_fp32.tflite", false)
    private val nchw = model.inputShapes[0][1] == 3
    private val input = floatBuffer(YOLO_SIZE * YOLO_SIZE * 3)
    private val predIndex = model.outputShapes.indexOfFirst { it.size == 3 }
    private val protoIndex = model.outputShapes.indexOfFirst { it.size == 4 }
    private val predShape = model.outputShapes[predIndex]
    private val protoFirst = model.outputShapes[protoIndex][1] == K // [1,32,160,160] hay [1,160,160,32]
    private val pred = floatBuffer(predShape[1] * predShape[2])
    private val protoOut = floatBuffer(P * P * K)

    fun segment(image: Bitmap, conf: Float): List<Det> {
        val lb = letterbox(image, nchw, input)
        model.run(arrayOf(input), predIndex to pred, protoIndex to protoOut)
        val dets = decodeYolo(pred.getFloats(), predShape, lb, conf, 300)
        val proto = protoOut.getFloats()
        dets.forEach { it.mask = mask(it, proto, lb) }
        return dets
    }

    /** p = sigmoid(proto · coef) 160x160; lấy mẫu bilinear tại từng pixel ảnh gốc trong box, giữ nếu > 0.5. */
    private fun mask(d: Det, proto: FloatArray, lb: Letterbox): LongArray {
        val coef = d.coef!!
        val low = FloatArray(P * P)
        for (i in 0 until P * P) {
            var v = 0f
            for (k in 0 until K) v += coef[k] * proto[if (protoFirst) k * P * P + i else i * K + k]
            low[i] = 1f / (1f + exp(-v))
        }
        val w = lb.imageW
        val bits = LongArray((w * lb.imageH + 63) / 64)
        fun coord(v: Int, pad: Int) = (((v + 0.5f) * lb.r + pad) * P / YOLO_SIZE - 0.5f).coerceIn(0f, P - 1f)
        for (y in ceil(d.y1).toInt() until ceil(d.y2).toInt()) {
            val v = coord(y, lb.top)
            val v0 = v.toInt()
            val v1 = minOf(v0 + 1, P - 1)
            val fv = v - v0
            for (x in ceil(d.x1).toInt() until ceil(d.x2).toInt()) {
                val u = coord(x, lb.left)
                val u0 = u.toInt()
                val u1 = minOf(u0 + 1, P - 1)
                val fu = u - u0
                val a = low[v0 * P + u0] * (1 - fu) + low[v0 * P + u1] * fu
                val b = low[v1 * P + u0] * (1 - fu) + low[v1 * P + u1] * fu
                if (a * (1 - fv) + b * fv > 0.5f) {
                    val bit = y * w + x
                    bits[bit shr 6] = bits[bit shr 6] or (1L shl (bit and 63))
                }
            }
        }
        return bits
    }

    override fun close() = model.close()
}
