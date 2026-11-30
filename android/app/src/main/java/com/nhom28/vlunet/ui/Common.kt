package com.nhom28.vlunet.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.nhom28.vlunet.AppViewModel

@Composable
fun Screen(content: @Composable ColumnScope.() -> Unit) = Column(
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp),
    content = content,
)

/** Thẻ gom một nhóm nội dung, có tiêu đề tuỳ chọn. */
@Composable
fun Panel(title: String? = null, content: @Composable ColumnScope.() -> Unit) = Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (title != null) Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        content()
    }
}

/** Dòng giải thích phụ. */
@Composable
fun Hint(text: String) = Text(text, fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)

/** Tiến độ + trạng thái + nút huỷ, hiện chung cho mọi màn hình. */
@Composable
fun StatusBar(vm: AppViewModel) {
    if (!vm.busy && vm.status.isEmpty()) return
    val failed = !vm.busy && (vm.status.startsWith("Lỗi") || vm.status.startsWith("Không"))
    Surface(
        Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp),
        shape = MaterialTheme.shapes.medium,
        color = if (failed) MaterialTheme.colorScheme.errorContainer else MaterialTheme.colorScheme.secondaryContainer,
    ) {
        Column {
            Row(Modifier.padding(start = 12.dp, end = 4.dp, top = 6.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                // thông báo lỗi GPU rất dài: cắt còn vài dòng, nội dung đầy đủ nằm trong logcat
                Text(vm.status, Modifier.weight(1f).padding(vertical = 4.dp), fontSize = 13.sp, maxLines = 4)
                if (vm.busy) TextButton(onClick = vm::cancel) { Text("Huỷ") }
                else TextButton(onClick = { vm.status = "" }) { Text("Đóng") }
            }
            if (vm.busy) LinearProgressIndicator(progress = { vm.progress }, modifier = Modifier.fillMaxWidth())
        }
    }
}

/** Ảnh có nhãn; chạm để phóng to (chụm 2 ngón để zoom, chạm để đóng). */
@Composable
fun LabeledImage(label: String, bitmap: Bitmap, modifier: Modifier = Modifier) {
    var zoom by remember { mutableStateOf(false) }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label, fontSize = 13.sp, fontWeight = FontWeight.Medium)
        Image(
            bitmap.asImageBitmap(), "$label (chạm để phóng to)",
            Modifier.fillMaxWidth().aspectRatio(bitmap.width.toFloat() / bitmap.height).clickable { zoom = true },
        )
    }
    if (zoom) {
        var scale by remember { mutableFloatStateOf(1f) }
        var offset by remember { mutableStateOf(Offset.Zero) }
        val state = rememberTransformableState { z, pan, _ ->
            scale = (scale * z).coerceIn(1f, 8f)
            offset += pan
        }
        Dialog(onDismissRequest = { zoom = false }, properties = DialogProperties(usePlatformDefaultWidth = false)) {
            Box(
                Modifier.fillMaxSize().background(Color.Black).transformable(state).clickable { zoom = false },
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    bitmap.asImageBitmap(), label,
                    Modifier.fillMaxWidth().aspectRatio(bitmap.width.toFloat() / bitmap.height)
                        .graphicsLayer(scaleX = scale, scaleY = scale, translationX = offset.x, translationY = offset.y),
                )
            }
        }
    }
}

/** Một hàng bảng; colors (nếu có) tô màu riêng từng ô. */
@Composable
fun TableRow(cells: List<String>, header: Boolean = false, colors: Map<Int, Color> = emptyMap()) =
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
        cells.forEachIndexed { i, text ->
            Text(
                text, Modifier.weight(if (i == 0) 1.4f else 1f),
                fontSize = 13.sp, fontWeight = if (header) FontWeight.Bold else null,
                color = colors[i] ?: Color.Unspecified,
            )
        }
    }

/** Xanh khi tốt lên, đỏ khi tệ đi; đủ tương phản trên cả nền sáng và tối. */
@Composable
fun deltaColor(delta: Double): Color {
    val dark = MaterialTheme.colorScheme.surface.red < 0.5f
    return when {
        delta > 0 -> if (dark) Color(0xFF81C784) else Color(0xFF1B6E20)
        delta < 0 -> MaterialTheme.colorScheme.error
        else -> Color.Unspecified
    }
}
