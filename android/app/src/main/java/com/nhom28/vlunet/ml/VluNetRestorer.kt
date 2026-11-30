package com.nhom28.vlunet.ml

import android.content.Context
import android.graphics.Bitmap
import java.io.Closeable

private val CLIP_MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
private val CLIP_STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
private const val C = 224

class RestoreResult(
    val bitmap: Bitmap, val backend: Backend, val tiles: Int,
    val clipMs: Double, val vluMs: Double, val totalMs: Double,
)

class VluNetRestorer(context: Context, val backend: Backend) : Closeable {
    private val clip = TfModel(context, "clip_encoder_fp32.tflite", backend == Backend.GPU)
    private val vlu = try {
        TfModel(context, "vlunet_256_fp32.tflite", backend != Backend.CPU)
    } catch (e: Throwable) {
        clip.close()
        throw e
    }

    private val clipIn = floatBuffer(C * C * 3)
    private val clipOut = floatBuffer(512)
    private val imageIn = floatBuffer(Tiler.T * Tiler.T * 3)
    private val degIn = floatBuffer(512)
    private val imageOut = floatBuffer(Tiler.T * Tiler.T * 3)
    private val out = FloatArray(Tiler.T * Tiler.T * 3)

    // Map input theo shape (không theo index): [1,256,256,3] là ảnh, [1,512] là vector suy giảm.
    private val imageFirst = vlu.inputShapes.let { shapes ->
        require(shapes.size == 2 && shapes.any { it.contentEquals(intArrayOf(1, 256, 256, 3)) } &&
            shapes.any { it.contentEquals(intArrayOf(1, 512)) }) {
            "Input VLU-Net không đúng: ${shapes.joinToString { it.contentToString() }}"
        }
        shapes[0].size == 4
    }

    /** CLIP nhìn toàn ảnh: cạnh ngắn -> 224, center crop 224, normalize. */
    fun prepareClip(image: Bitmap) {
        val w = image.width
        val h = image.height
        val nw = if (w <= h) C else (C.toLong() * w / h).toInt()
        val nh = if (w <= h) (C.toLong() * h / w).toInt() else C
        // bicubic anti-alias như test.py (không dùng createScaledBitmap: bilinear, lệch tới 0.19 dB)
        val f = resizeCropBicubic(image.toRgbFloats(), h, w, nh, nw, Math.rint((nh - C) / 2.0).toInt(), Math.rint((nw - C) / 2.0).toInt(), C)
        for (i in f.indices) f[i] = (f[i] - CLIP_MEAN[i % 3]) / CLIP_STD[i % 3]
        clipIn.putFloats(f)
    }

    fun runClip(): Double = clip.run(arrayOf(clipIn), 0 to clipOut)

    /** Dùng kết quả CLIP vừa chạy làm vector suy giảm cho các tile tiếp theo. */
    fun useClipOutput(): FloatArray = clipOut.getFloats().also { degIn.putFloats(it) }

    fun prepareTile(tile: FloatArray) = imageIn.putFloats(tile)

    fun runVlu(): Double =
        vlu.run(if (imageFirst) arrayOf(imageIn, degIn) else arrayOf(degIn, imageIn), 0 to imageOut)

    /** Kết quả tile vừa chạy, đã clamp [0,1]. Bộ đệm được dùng lại. */
    fun readTile(): FloatArray {
        imageOut.asFloatBuffer().get(out)
        for (i in out.indices) out[i] = out[i].coerceIn(0f, 1f)
        return out
    }

    /** Khôi phục ảnh kích thước bất kỳ: CLIP một lần cho cả ảnh, VLU-Net cho từng tile. */
    fun restore(image: Bitmap, onTile: (Int, Int) -> Unit): RestoreResult {
        val start = System.nanoTime()
        prepareClip(image)
        runClip()
        useClipOutput()
        val clipMs = (System.nanoTime() - start) / 1e6
        var vluMs = 0.0
        val w = image.width
        val h = image.height
        val rgb = Tiler.restore(image.toRgbFloats(), h, w, onTile) { tile ->
            val t = System.nanoTime()
            prepareTile(tile)
            runVlu()
            val result = readTile()
            vluMs += (System.nanoTime() - t) / 1e6
            result
        }
        val bitmap = rgbToBitmap(rgb, w, h)
        return RestoreResult(bitmap, backend, Tiler.tileCount(h, w), clipMs, vluMs, (System.nanoTime() - start) / 1e6)
    }

    override fun close() {
        clip.close()
        vlu.close()
    }
}
