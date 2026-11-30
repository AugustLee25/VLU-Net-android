package com.nhom28.vlunet.ui

import androidx.compose.foundation.layout.Row
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.sp
import com.nhom28.vlunet.AppViewModel
import com.nhom28.vlunet.fmt
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.ml.BenchResult
import com.nhom28.vlunet.ml.RUNS
import com.nhom28.vlunet.ml.Stats
import com.nhom28.vlunet.ml.WARMUP
import com.nhom28.vlunet.saveCsv

@Composable
fun BenchmarkScreen(vm: AppViewModel) = Screen {
    val context = LocalContext.current
    var gpu by rememberSaveable { mutableStateOf(true) }
    var hybrid by rememberSaveable { mutableStateOf(true) }
    var cpu by rememberSaveable { mutableStateOf(true) }

    Text("Benchmark", style = MaterialTheme.typography.titleLarge)
    Text(vm.deviceInfo, fontSize = 13.sp)
    Text(
        "1 tile 256×256 + CLIP 224×224. $WARMUP lần warm-up, đo trung bình $RUNS lần.\n" +
            "GPU: CLIP và VLU-Net trên GPU. GPU+CPU: CLIP trên CPU, VLU-Net trên GPU. CPU: cả hai trên CPU (4 luồng).\n" +
            "Chế độ CPU có thể mất vài phút.",
        fontSize = 13.sp,
    )
    Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(gpu, { gpu = it }); Text("GPU")
        Checkbox(hybrid, { hybrid = it }); Text("GPU+CPU")
        Checkbox(cpu, { cpu = it }); Text("CPU")
    }
    val modes = listOfNotNull(Backend.GPU.takeIf { gpu }, Backend.HYBRID.takeIf { hybrid }, Backend.CPU.takeIf { cpu })
    Button(enabled = !vm.busy && modes.isNotEmpty(), onClick = { vm.runBenchmark(modes) }) { Text("Chạy benchmark") }

    val results = vm.benchResults
    if (results.isEmpty()) return@Screen
    Text("Thời gian suy luận (ms, trung bình ± độ lệch chuẩn)", style = MaterialTheme.typography.titleSmall)
    TableRow(listOf("") + results.map { it.backend.label }, header = true)
    fun line(name: String, value: (BenchResult) -> String) =
        listOf(name) + results.map { if (it.error != null) (if (it.error == "Không hỗ trợ") it.error else "Lỗi") else value(it) }

    fun meanStd(s: Stats) = "${fmt(s.mean, 1)} ±${fmt(s.std, 1)}"
    TableRow(line("CLIP") { meanStd(it.clip!!) })
    TableRow(line("VLU-Net") { meanStd(it.vlu!!) })
    TableRow(line("Tổng 1 tile") { meanStd(it.total!!) }, header = true)
    TableRow(line("Tổng min") { fmt(it.total!!.min, 1) })
    TableRow(line("Tổng max") { fmt(it.total!!.max, 1) })
    TableRow(line("Kèm tiền/hậu xử lý") { meanStd(it.endToEnd!!) })
    TableRow(line("Khởi tạo") { fmt(it.initMs, 0) })
    results.filter { it.error != null }.forEach { Text("${it.backend.label}: ${it.error}", fontSize = 12.sp) }

    OutlinedButton(enabled = !vm.busy, onClick = {
        runCatching { saveCsv(context, vm.benchCsv(), "VLUNet_N28_benchmark.csv") }
            .onSuccess { vm.status = "Đã xuất Download/VLUNet_N28_benchmark.csv" }
            .onFailure { vm.status = "Không xuất được CSV: ${it.message}" }
    }) { Text("Xuất CSV") }
}
