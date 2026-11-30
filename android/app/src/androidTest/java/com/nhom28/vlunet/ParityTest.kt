package com.nhom28.vlunet

import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.ml.Det
import com.nhom28.vlunet.ml.ImageDets
import com.nhom28.vlunet.ml.Metrics
import com.nhom28.vlunet.ml.TfModel
import com.nhom28.vlunet.ml.VluNetRestorer
import com.nhom28.vlunet.ml.YoloDetector
import com.nhom28.vlunet.ml.YoloSegmenter
import com.nhom28.vlunet.ml.pixels
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

/** Đối chiếu trên thiết bị với số liệu Python (colab/yolo_ref.py, data/ref/tflite_tiled). */
@RunWith(AndroidJUnit4::class)
class ParityTest {
    private val app = InstrumentationRegistry.getInstrumentation().targetContext
    private val testAssets = InstrumentationRegistry.getInstrumentation().context.assets
    private val images = listTestImages(app)

    private fun refImage(image: TestImage) = runCatching {
        testAssets.open("ref/${image.id}").use { BitmapFactory.decodeStream(it) }
    }.getOrNull()

    /** loại -> (mAP50_input, mAP50_restored?, mAP50-95_input, mAP50-95_restored?, n) */
    private fun reference(task: String) = testAssets.open("yolo_ref_results.csv").bufferedReader().readLines().drop(1)
        .map { it.split(",") }.filter { it[1] == task }.associateBy { it[0] }

    private fun checkYolo(task: String, infer: (android.graphics.Bitmap, Float) -> List<Det>, iou: (Det, Det) -> Float, tolerance: Double) {
        assumeTrue("chưa có ảnh test", images.isNotEmpty())
        val ref = reference(task)
        val gt = images.associateWith { infer(it.gt(app)!!, 0.5f) }
        val input = images.associateWith { infer(it.input(app), 0.25f) }
        val restored = images.associateWith { image -> refImage(image)?.let { infer(it, 0.25f) } }
        val again = infer(images.first().gt(app)!!, 0.5f)
        Log.i(TAG, "PARITY $task AGAIN n=${again.size} " + again.take(6).joinToString { "${it.cls}:${fmt(it.score.toDouble(), 2)}[${it.x1.toInt()},${it.y1.toInt()},${it.x2.toInt()},${it.y2.toInt()}]" })
        Log.i(TAG, "PARITY $task maxMemory=${Runtime.getRuntime().maxMemory() shr 20}MB")
        images.forEach { image ->
            Log.i(TAG, "PARITY $task img ${image.id} nGT=${gt.getValue(image).size} cls=${gt.getValue(image).groupingBy { it.cls }.eachCount()}")
            // chi tiết để đối chiếu từng box với Python khi mAP lệch
            if (task == "det" && image.type == "haze") for ((name, dets) in listOf("GT" to gt, "RES" to restored)) {
                Log.i(TAG, "PARITY $name ${image.id} " + dets[image]?.joinToString(";") { "${it.cls},${fmt(it.score.toDouble(), 3)},${it.x1.toInt()},${it.y1.toInt()},${it.x2.toInt()},${it.y2.toInt()}" })
            }
        }
        val failures = ArrayList<String>()
        for (type in TYPES.map { it.first } + "all") {
            val group = images.filter { type == "all" || it.type == type }
            val row = ref.getValue(type)
            val n = group.sumOf { gt.getValue(it).size }
            fun compare(name: String, dets: List<ImageDets>, col50: Int, col5095: Int) {
                val (m50, m5095) = Metrics.map(dets, iou)
                Log.i(TAG, "PARITY $task $type $name mAP50=${fmt(m50, 4)} (py ${row[col50]}) mAP50-95=${fmt(m5095, 4)} (py ${row[col5095]}) nGT=$n (py ${row[6]})")
                if (abs(m50 - row[col50].toDouble()) > tolerance || abs(m5095 - row[col5095].toDouble()) > tolerance) {
                    failures.add("$type $name: $m50/$m5095 vs ${row[col50]}/${row[col5095]}")
                }
            }
            compare("input", group.map { input.getValue(it) to gt.getValue(it) }, 2, 4)
            if (row[3].isNotEmpty() && group.all { restored[it] != null }) {
                compare("restored", group.map { restored[it]!! to gt.getValue(it) }, 3, 5)
            }
        }
        assertTrue(failures.joinToString("; "), failures.isEmpty())
    }

    @Test fun detectionMatchesPython() = YoloDetector(app).use { checkYolo("det", it::detect, Metrics::boxIou, 0.02) }

    @Test fun segmentationMatchesPython() = YoloSegmenter(app).use { checkYolo("seg", it::segment, Metrics::maskIou, 0.03) }

    /** Chế độ GPU: chạy được, hoặc báo UnsupportedOperationException ("Không hỗ trợ"), không được crash. */
    @Test fun gpuRunsOrReportsUnsupported() {
        for (name in app.assets.list("models")!!.sorted()) {
            val result = try {
                TfModel(app, name, true).close()
                "hỗ trợ"
            } catch (e: UnsupportedOperationException) {
                e.message.orEmpty().replace('\n', ' ').take(900)
            }
            Log.i(TAG, "PARITY gpu $name: $result")
        }
    }

    /** Ảnh trong suốt từ thư viện phải được trải lên nền trắng (trước đây ra mảng đen sau khi khôi phục). */
    @Test fun transparentImageIsFlattenedToWhite() {
        val file = java.io.File(app.cacheDir, "alpha.png")
        val empty = android.graphics.Bitmap.createBitmap(8, 8, android.graphics.Bitmap.Config.ARGB_8888)
        file.outputStream().use { empty.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, it) }
        val (bitmap, _) = loadFromUri(app, android.net.Uri.fromFile(file))
        file.delete()
        assertEquals(android.graphics.Color.WHITE, bitmap.getPixel(3, 3))
    }

    /** Ảnh nhỏ hơn 1 tile (cả cạnh lẻ): không crash, giữ đúng kích thước. */
    @Test fun restoresImageSmallerThanTile() {
        assumeTrue("chưa có model VLU-Net", app.assets.list("models")!!.contains("vlunet_256_fp32.tflite"))
        VluNetRestorer(app, Backend.CPU).use { model ->
            val result = model.restore(android.graphics.Bitmap.createScaledBitmap(images.first().input(app), 101, 77, true)) { _, _ -> }
            assertEquals(101, result.bitmap.width)
            assertEquals(77, result.bitmap.height)
            assertEquals(1, result.tiles)
        }
    }

    /** 1 ảnh mỗi loại: khôi phục trên thiết bị (CPU) phải gần giống output TFLite tiled của Python. */
    @Test fun restoreMatchesReference() = checkRestore(Backend.CPU)

    /** Như trên, cho GPU và GPU+CPU. Bỏ qua (không tính đạt) nếu thiết bị không hỗ trợ GPU. */
    @Test fun restoreOnGpuMatchesReference() = checkRestore(Backend.GPU)

    @Test fun restoreHybridMatchesReference() = checkRestore(Backend.HYBRID)

    private fun checkRestore(backend: Backend) {
        assumeTrue("chưa có model VLU-Net", app.assets.list("models")!!.contains("vlunet_256_fp32.tflite"))
        val restorer = try {
            VluNetRestorer(app, backend)
        } catch (e: UnsupportedOperationException) {
            Log.i(TAG, "PARITY restore ${backend.label}: ${e.message.orEmpty().take(300)}")
            assumeTrue("thiết bị không hỗ trợ GPU", false)
            return
        }
        restorer.use { model ->
            for (image in images.groupBy { it.type }.values.map { it.first() }) {
                val reference = refImage(image) ?: continue
                val input = image.input(app)
                val result = model.restore(input) { _, _ -> }
                assertEquals(input.width, result.bitmap.width)
                assertEquals(input.height, result.bitmap.height)
                val parity = Metrics.psnr(result.bitmap.pixels(), reference.pixels())
                val gt = image.gt(app)!!
                Log.i(
                    TAG, "PARITY restore ${backend.label} ${image.id} vsRef=${fmt(parity, 2)}dB input=${fmt(psnrOrNull(input, gt)!!, 2)} " +
                        "restored=${fmt(psnrOrNull(result.bitmap, gt)!!, 2)} ref=${fmt(psnrOrNull(reference, gt)!!, 2)} tiles=${result.tiles} ms=${fmt(result.totalMs, 0)}"
                )
                assertTrue("${image.id}: PSNR so với tham chiếu chỉ $parity dB", parity > 35)
            }
        }
    }
}
