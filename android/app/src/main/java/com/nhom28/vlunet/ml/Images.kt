package com.nhom28.vlunet.ml

import android.graphics.Bitmap
import java.nio.ByteBuffer

fun Bitmap.pixels(): IntArray = IntArray(width * height).also { getPixels(it, 0, width, 0, 0, width, height) }

/** ARGB -> FloatArray HWC RGB trong [0,1]. */
fun Bitmap.toRgbFloats(): FloatArray {
    val px = pixels()
    val out = FloatArray(px.size * 3)
    for (i in px.indices) {
        val p = px[i]
        out[i * 3] = (p shr 16 and 255) / 255f
        out[i * 3 + 1] = (p shr 8 and 255) / 255f
        out[i * 3 + 2] = (p and 255) / 255f
    }
    return out
}

/** FloatArray HWC RGB -> Bitmap, clamp [0,1], làm tròn floor(x*255+0.5). */
fun rgbToBitmap(rgb: FloatArray, w: Int, h: Int): Bitmap {
    fun u8(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
    val px = IntArray(w * h) { i ->
        (255 shl 24) or (u8(rgb[i * 3]) shl 16) or (u8(rgb[i * 3 + 1]) shl 8) or u8(rgb[i * 3 + 2])
    }
    return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
}

fun ByteBuffer.putFloats(values: FloatArray) {
    rewind()
    asFloatBuffer().put(values)
}

fun ByteBuffer.getFloats(): FloatArray {
    rewind()
    return FloatArray(capacity() / 4).also { asFloatBuffer().get(it) }
}
