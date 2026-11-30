package com.nhom28.vlunet.ui

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.nhom28.vlunet.AppViewModel
import com.nhom28.vlunet.EvalRow
import com.nhom28.vlunet.fmt
import com.nhom28.vlunet.ml.Det
import com.nhom28.vlunet.ml.pixels

/** Màn hình Detection hoặc Segmentation: hai thao tác độc lập, model, ảnh và bảng mAP riêng. */
@Composable
fun EvalScreen(vm: AppViewModel, segmentation: Boolean) = Screen {
    val context = LocalContext.current
    val state = if (segmentation) vm.seg else vm.det
    Panel(if (segmentation) "YOLO11n-seg: instance segmentation" else "YOLO11n: object detection") {
        Hint(
            "So kết quả trên ảnh suy giảm (trước) với ảnh đã khôi phục (sau). Chuẩn so sánh là kết quả trên " +
                "ảnh sạch có độ tin cậy ≥ 0.5; IoU tính theo ${if (segmentation) "mask" else "box"}.",
        )
        Button(enabled = !vm.busy && vm.images.isNotEmpty(), onClick = { vm.evaluate(segmentation) }, modifier = Modifier.fillMaxWidth()) {
            Text("Chạy toàn bộ bộ test")
        }
        Hint("Ảnh chưa khôi phục sẽ chạy bằng chế độ ${vm.backend.label} (đổi ở tab Khôi phục). Trên CPU có thể mất nhiều phút.")
    }
    if (state.rows.isEmpty()) {
        Hint("Chưa có kết quả. Bấm nút phía trên để tính mAP.")
        return@Screen
    }
    MapTable("mAP@0.5", state.rows) { it.before.first to it.after.first }
    MapTable("mAP@0.5:0.95", state.rows) { it.before.second to it.after.second }

    val item = state.items.getOrNull(state.selected) ?: return@Screen
    val clean = remember(item) { draw(item.image.gt(context)!!, item.gt, vm.labels) }
    val before = remember(item) { draw(item.image.input(context), item.input, vm.labels) }
    val after = remember(item) { draw(item.restored, item.output, vm.labels) }
    Panel("Xem từng ảnh") {
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            itemsIndexed(state.items) { i, it ->
                FilterChip(selected = state.selected == i, onClick = { state.selected = i }, label = { Text(it.image.id.removeSuffix(".png")) })
            }
        }
        LabeledImage("Ảnh khôi phục (${item.output.size} vật thể)", after)
        LabeledImage("Ảnh suy giảm (${item.input.size} vật thể)", before)
        LabeledImage("Ảnh sạch, làm chuẩn (${item.gt.size} vật thể)", clean)
    }
}

@Composable
private fun MapTable(title: String, rows: List<EvalRow>, values: (EvalRow) -> Pair<Double, Double>) = Panel(title) {
    TableRow(listOf("Loại (số ảnh)", "Trước", "Sau", "Δ"), header = true)
    HorizontalDivider()
    rows.forEach {
        val (before, after) = values(it)
        val delta = after - before
        if (it.name == "Tổng") HorizontalDivider()
        TableRow(
            listOf("${it.name} (${it.count})", fmt(before), fmt(after), (if (delta > 0) "+" else "") + fmt(delta)),
            header = it.name == "Tổng", colors = mapOf(3 to deltaColor(delta)),
        )
    }
}

/** Vẽ box + nhãn (và mask bán trong suốt nếu có) lên bản sao của ảnh. */
private fun draw(source: Bitmap, dets: List<Det>, labels: List<String>): Bitmap {
    val w = source.width
    val pixels = source.pixels()
    dets.forEach { d ->
        val mask = d.mask ?: return@forEach
        val color = colorOf(d.cls)
        for (p in pixels.indices) if (mask[p shr 6] and (1L shl (p and 63)) != 0L) {
            val old = pixels[p]
            fun mix(shift: Int) = ((old shr shift and 255) + (color shr shift and 255)) / 2
            pixels[p] = Color.rgb(mix(16), mix(8), mix(0))
        }
    }
    val out = Bitmap.createBitmap(pixels, w, source.height, Bitmap.Config.ARGB_8888)
        .copy(Bitmap.Config.ARGB_8888, true)
    val canvas = Canvas(out)
    val unit = maxOf(w, source.height) / 320f
    val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = unit * 1.5f }
    val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = unit * 9 }
    val background = Paint()
    dets.forEach { d ->
        val color = colorOf(d.cls)
        box.color = color
        canvas.drawRect(d.x1, d.y1, d.x2, d.y2, box)
        val label = "${labels[d.cls]} ${fmt(d.score.toDouble(), 2)}"
        val top = maxOf(0f, d.y1 - text.textSize)
        background.color = color
        canvas.drawRect(d.x1, top, d.x1 + text.measureText(label), top + text.textSize, background)
        text.color = Color.BLACK
        canvas.drawText(label, d.x1, top + text.textSize * 0.85f, text)
    }
    return out
}

private fun colorOf(cls: Int) = Color.HSVToColor(floatArrayOf((cls * 67 % 360).toFloat(), 0.8f, 1f))
