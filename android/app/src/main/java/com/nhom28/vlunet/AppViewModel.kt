package com.nhom28.vlunet

import android.app.Application
import android.graphics.Bitmap
import android.os.Build
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.ml.BenchResult
import com.nhom28.vlunet.ml.Det
import com.nhom28.vlunet.ml.ImageDets
import com.nhom28.vlunet.ml.Metrics
import com.nhom28.vlunet.ml.RUNS
import com.nhom28.vlunet.ml.RestoreResult
import com.nhom28.vlunet.ml.VluNetRestorer
import com.nhom28.vlunet.ml.WARMUP
import com.nhom28.vlunet.ml.YoloDetector
import com.nhom28.vlunet.ml.YoloSegmenter
import com.nhom28.vlunet.ml.benchmark
import com.nhom28.vlunet.ml.pixels
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import java.util.Locale
import java.util.concurrent.Executors

const val TAG = "VLU"

fun fmt(v: Double, digits: Int = 3) = if (v.isNaN()) "–" else String.format(Locale.US, "%.${digits}f", v)

fun psnrOrNull(a: Bitmap, b: Bitmap?): Double? =
    if (b == null || a.width != b.width || a.height != b.height) null else Metrics.psnr(a.pixels(), b.pixels())

/** before/after = (mAP@0.5, mAP@0.5:0.95) */
class EvalRow(val name: String, val count: Int, val before: Pair<Double, Double>, val after: Pair<Double, Double>)

class EvalItem(val image: TestImage, val restored: Bitmap, val gt: List<Det>, val input: List<Det>, val output: List<Det>)

class EvalState {
    var rows by mutableStateOf(emptyList<EvalRow>())
    var items by mutableStateOf(emptyList<EvalItem>())
    var selected by mutableStateOf(0)
}

class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val context get() = getApplication<Application>()

    // Một luồng duy nhất cho mọi suy luận: GPU delegate bắt buộc tạo và chạy cùng thread.
    private val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private var restorer: VluNetRestorer? = null
    private var job: Job? = null

    val images = listTestImages(app)
    val labels = app.assets.open("coco_labels.txt").bufferedReader().readLines()

    var busy by mutableStateOf(false)
        private set
    var status by mutableStateOf("")
    var progress by mutableFloatStateOf(0f)
        private set

    var backend by mutableStateOf(Backend.CPU)
    var type by mutableStateOf(TYPES[0].first)
    var selected by mutableStateOf<TestImage?>(null)
        private set
    var picked by mutableStateOf<Bitmap?>(null)
        private set

    /** Cache kết quả theo "id ảnh|backend". */
    val results = mutableStateMapOf<String, RestoreResult>()

    val det = EvalState()
    val seg = EvalState()

    var benchResults by mutableStateOf(emptyList<BenchResult>())
        private set

    val inputId get() = if (picked != null) "gallery" else selected?.id

    fun key(id: String, b: Backend) = "$id|$b"

    fun select(image: TestImage) {
        selected = image
        picked = null
    }

    fun pick(bitmap: Bitmap) {
        results.keys.removeAll { it.startsWith("gallery|") }
        picked = bitmap
    }

    fun cancel() {
        job?.cancel()
        status = "Đang huỷ…"
    }

    private fun work(block: suspend CoroutineScope.() -> Unit) {
        if (busy) return
        busy = true
        progress = 0f
        job = viewModelScope.launch(worker) {
            try {
                block()
            } catch (e: CancellationException) {
                status = "Đã huỷ"
                throw e
            } catch (e: Throwable) {
                Log.e(TAG, "Lỗi", e)
                status = "Lỗi: ${e.message}"
            }
        }.also { it.invokeOnCompletion { busy = false } }
    }

    private fun closeRestorer() {
        restorer?.close()
        restorer = null
    }

    private fun restorer(b: Backend): VluNetRestorer {
        restorer?.let { if (it.backend == b) return it }
        closeRestorer()
        return VluNetRestorer(context, b).also { restorer = it }
    }

    private fun CoroutineScope.restoreOne(input: Bitmap, id: String, b: Backend, label: String): RestoreResult {
        status = "$label: đang nạp model / CLIP…"
        val result = restorer(b).restore(input) { done, total ->
            ensureActive()
            progress = done.toFloat() / total
            status = "$label: tile $done/$total"
        }
        results[key(id, b)] = result
        return result
    }

    private fun logRestore(image: TestImage, input: Bitmap, r: RestoreResult) {
        val gt = image.gt(context)
        Log.i(
            TAG, "RESTORE ${image.id} ${r.backend} tiles=${r.tiles} clip=${fmt(r.clipMs, 0)}ms vlu=${fmt(r.vluMs, 0)}ms " +
                "psnrInput=${psnrOrNull(input, gt)?.let { fmt(it, 2) }} psnrRestored=${psnrOrNull(r.bitmap, gt)?.let { fmt(it, 2) }}"
        )
    }

    fun restoreSelected() = work {
        val b = backend
        val image = selected
        val input = picked ?: image?.input(context) ?: return@work
        val result = restoreOne(input, inputId!!, b, "Khôi phục (${b.label})")
        if (picked == null) logRestore(image!!, input, result)
        status = "Xong (${b.label}): ${fmt(result.totalMs / 1000, 1)} s"
    }

    fun restoreAll() = work {
        val b = backend
        images.forEachIndexed { i, image ->
            ensureActive()
            val input = image.input(context)
            logRestore(image, input, restoreOne(input, image.id, b, "Ảnh ${i + 1}/${images.size} (${b.label})"))
        }
        status = "Đã khôi phục ${images.size} ảnh test (${b.label})"
    }

    /** mAP trước/sau khôi phục so với pseudo-GT (YOLO trên ảnh sạch, conf >= 0.5). */
    fun evaluate(segmentation: Boolean) = work {
        val state = if (segmentation) seg else det
        val withGt = images.filter { image -> image.gt(context) != null }
        check(withGt.isNotEmpty()) { "Không có ảnh test kèm GT trong assets" }
        val b = backend
        val restored = withGt.mapIndexed { i, image ->
            ensureActive()
            val cached = results[key(image.id, b)] ?: Backend.entries.firstNotNullOfOrNull { results[key(image.id, it)] }
            (cached ?: restoreOne(image.input(context), image.id, b, "Khôi phục ${i + 1}/${withGt.size}")).bitmap
        }
        closeRestorer() // giải phóng RAM trước khi nạp YOLO

        val items = ArrayList<EvalItem>()
        fun runAll(infer: (Bitmap, Float) -> List<Det>) {
            withGt.forEachIndexed { i, image ->
                ensureActive()
                progress = i.toFloat() / withGt.size
                status = "YOLO ${if (segmentation) "segmentation" else "detection"} ${i + 1}/${withGt.size}"
                items.add(
                    EvalItem(
                        image, restored[i],
                        infer(image.gt(context)!!, 0.5f),
                        infer(image.input(context), 0.25f),
                        infer(restored[i], 0.25f),
                    )
                )
            }
        }
        if (segmentation) YoloSegmenter(context).use { runAll(it::segment) }
        else YoloDetector(context).use { runAll(it::detect) }

        val iou: (Det, Det) -> Float = if (segmentation) Metrics::maskIou else Metrics::boxIou
        fun row(name: String, group: List<EvalItem>): EvalRow {
            val before: List<ImageDets> = group.map { it.input to it.gt }
            val after: List<ImageDets> = group.map { it.output to it.gt }
            return EvalRow(name, group.size, Metrics.map(before, iou), Metrics.map(after, iou))
        }
        state.items = items
        state.selected = 0
        state.rows = TYPES.mapNotNull { (type, name) ->
            items.filter { it.image.type == type }.takeIf { it.isNotEmpty() }?.let { row(name, it) }
        } + row("Tổng", items)
        state.rows.forEach {
            Log.i(
                TAG, "EVAL ${if (segmentation) "seg" else "det"} ${it.name} n=${it.count} " +
                    "mAP50 ${fmt(it.before.first)} -> ${fmt(it.after.first)}; mAP50-95 ${fmt(it.before.second)} -> ${fmt(it.after.second)}"
            )
        }
        status = "Xong mAP trên ${items.size} ảnh"
    }

    fun runBenchmark(modes: List<Backend>) = work {
        closeRestorer()
        val image = images.firstOrNull()?.input(context)
            ?: Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888).apply { eraseColor(0xFF808080.toInt()) }
        benchResults = emptyList()
        for (b in modes) {
            ensureActive()
            status = "${b.label}: đang khởi tạo…"
            progress = 0f
            val result = try {
                benchmark(context, b, image) { i ->
                    ensureActive()
                    progress = i.toFloat() / (WARMUP + RUNS)
                    status = "${b.label} – lần $i/${WARMUP + RUNS}"
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                Log.e(TAG, "Benchmark ${b.label}", e)
                BenchResult(b, error = if (e is UnsupportedOperationException) "Không hỗ trợ" else "Lỗi: ${e.message}")
            }
            benchResults = benchResults + result
            Log.i(
                TAG, "BENCH ${b.label} " + (result.error
                    ?: "clip=${fmt(result.clip!!.mean, 1)} vlu=${fmt(result.vlu!!.mean, 1)} total=${fmt(result.total!!.mean, 1)} ms")
            )
        }
        status = "Xong benchmark"
    }

    val deviceInfo = listOfNotNull(
        "${Build.MANUFACTURER} ${Build.MODEL}",
        "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
        if (Build.VERSION.SDK_INT >= 31) "SoC ${Build.SOC_MODEL}" else null,
        "${Runtime.getRuntime().availableProcessors()} nhân CPU",
    ).joinToString(" · ")

    fun benchCsv(): String = buildString {
        appendLine("# $deviceInfo; warmup=$WARMUP; runs=$RUNS")
        appendLine("che_do,chi_so,mean_ms,std_ms,min_ms,max_ms,ghi_chu")
        for (r in benchResults) {
            if (r.error != null) {
                appendLine("${r.backend.label},,,,,,\"${r.error.replace('"', '\'')}\"")
                continue
            }
            listOf("clip" to r.clip!!, "vlunet" to r.vlu!!, "tong_1_tile" to r.total!!, "end_to_end" to r.endToEnd!!).forEach { (n, s) ->
                appendLine("${r.backend.label},$n,${fmt(s.mean, 2)},${fmt(s.std, 2)},${fmt(s.min, 2)},${fmt(s.max, 2)},")
            }
            appendLine("${r.backend.label},khoi_tao,${fmt(r.initMs, 2)},,,,")
        }
    }

    override fun onCleared() {
        worker.executor.execute { closeRestorer() }
        worker.close()
    }
}
