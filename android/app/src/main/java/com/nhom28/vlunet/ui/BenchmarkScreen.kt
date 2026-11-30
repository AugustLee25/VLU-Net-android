package com.nhom28.vlunet.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.nhom28.vlunet.AppViewModel
import com.nhom28.vlunet.fmt
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.ml.BenchResult
import com.nhom28.vlunet.ml.RUNS
import com.nhom28.vlunet.ml.Stats
import com.nhom28.vlunet.ml.WARMUP
import com.nhom28.vlunet.saveCsv

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BenchmarkScreen(vm: AppViewModel) = Screen {
    val context = LocalContext.current
    var gpu by rememberSaveable { mutableStateOf(true) }
    var hybrid by rememberSaveable { mutableStateOf(true) }
    var cpu by rememberSaveable { mutableStateOf(true) }
    val modes = listOfNotNull(Backend.GPU.takeIf { gpu }, Backend.HYBRID.takeIf { hybrid }, Backend.CPU.takeIf { cpu })

    Panel("Cấu hình đo") {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = gpu, onClick = { gpu = !gpu }, label = { Text("GPU") })
            FilterChip(selected = hybrid, onClick = { hybrid = !hybrid }, label = { Text("GPU+CPU") })
            FilterChip(selected = cpu, onClick = { cpu = !cpu }, label = { Text("CPU") })
        }
        Hint("GPU: cả hai model trên GPU. GPU+CPU: CLIP trên CPU, VLU-Net trên GPU. CPU: cả hai trên CPU (4 luồng).")
        Hint("Mỗi chế độ: $WARMUP lần warm-up rồi lấy trung bình $RUNS lần, trên 1 tile 256×256 + CLIP 224×224. CPU có thể mất vài phút.")
        Button(enabled = !vm.busy && modes.isNotEmpty(), onClick = { vm.runBenchmark(modes) }, modifier = Modifier.fillMaxWidth()) {
            Text("Chạy benchmark")
        }
        if (modes.isEmpty()) Hint("Chọn ít nhất một chế độ.")
    }

    val results = vm.benchResults
    if (results.isNotEmpty()) Panel("Thời gian (ms, trung bình ± độ lệch chuẩn)") {
        TableRow(listOf("") + results.map { it.backend.label }, header = true)
        HorizontalDivider()
        fun line(name: String, value: (BenchResult) -> String) =
            listOf(name) + results.map { if (it.error != null) "–" else value(it) }

        // từ 1000 ms trở lên bỏ phần thập phân để ô không bị gãy dòng
        fun ms(v: Double) = fmt(v, if (v >= 1000) 0 else 1)
        fun meanStd(s: Stats) = "${ms(s.mean)} ±${ms(s.std)}"
        TableRow(line("CLIP") { meanStd(it.clip!!) })
        TableRow(line("VLU-Net") { meanStd(it.vlu!!) })
        TableRow(line("Tổng 1 tile") { meanStd(it.total!!) }, header = true)
        TableRow(line("Tổng min") { ms(it.total!!.min) })
        TableRow(line("Tổng max") { ms(it.total!!.max) })
        TableRow(line("Kèm tiền/hậu xử lý") { meanStd(it.endToEnd!!) })
        TableRow(line("Khởi tạo") { fmt(it.initMs, 0) })
        results.filter { it.error != null }.forEach { Hint("${it.backend.label}: ${it.error}") }
        OutlinedButton(enabled = !vm.busy, onClick = {
            runCatching { saveCsv(context, vm.benchCsv(), "VLUNet_N28_benchmark.csv") }
                .onSuccess { vm.status = "Đã xuất VLUNet_N28_benchmark.csv vào Download (thêm số nếu file đã có)" }
                .onFailure { vm.status = "Không xuất được CSV: ${it.message}" }
        }) { Text("Xuất CSV") }
    }

    Panel("Thiết bị") { Hint(vm.deviceInfo) }
}
