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
import androidx.compose.material3.LinearProgressIndicator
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
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(12.dp),
    verticalArrangement = Arrangement.spacedBy(8.dp),
    content = content,
)

/** Tiến độ + trạng thái + nút huỷ, hiện chung cho mọi màn hình. */
@Composable
fun StatusBar(vm: AppViewModel) {
    if (vm.busy) LinearProgressIndicator(progress = { vm.progress }, modifier = Modifier.fillMaxWidth())
    if (vm.status.isNotEmpty()) Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(vm.status, Modifier.weight(1f), fontSize = 13.sp)
        if (vm.busy) TextButton(onClick = vm::cancel) { Text("Huỷ") }
    }
}

/** Ảnh có nhãn; chạm để phóng to (chụm 2 ngón để zoom, chạm để đóng). */
@Composable
fun LabeledImage(label: String, bitmap: Bitmap, modifier: Modifier = Modifier) {
    var zoom by remember { mutableStateOf(false) }
    Column(modifier) {
        Text(label, fontSize = 13.sp)
        Image(
            bitmap.asImageBitmap(), label,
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

@Composable
fun TableRow(cells: List<String>, header: Boolean = false) = Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
    cells.forEachIndexed { i, text ->
        Text(
            text, Modifier.weight(if (i == 0) 1.3f else 1f),
            fontSize = 13.sp, fontWeight = if (header) FontWeight.Bold else null,
        )
    }
}
