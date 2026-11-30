package com.nhom28.vlunet.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoFixHigh
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material.icons.outlined.SaveAlt
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.nhom28.vlunet.AppViewModel
import com.nhom28.vlunet.TYPES
import com.nhom28.vlunet.fmt
import com.nhom28.vlunet.loadFromUri
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.psnrOrNull
import com.nhom28.vlunet.savePng

private fun describe(b: Backend) = when (b) {
    Backend.GPU -> "CLIP và VLU-Net chạy trên GPU."
    Backend.HYBRID -> "CLIP chạy trên CPU, VLU-Net chạy trên GPU."
    Backend.CPU -> "Cả hai chạy trên CPU (4 luồng). Chậm hơn nhưng máy nào cũng chạy được."
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun RestoreScreen(vm: AppViewModel) = Screen {
    val context = LocalContext.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) runCatching { loadFromUri(context, uri) }
            .onSuccess { (bitmap, scaled) ->
                vm.pick(bitmap)
                vm.status = if (scaled) "Ảnh lớn đã được thu nhỏ còn ${bitmap.width}×${bitmap.height}" else ""
            }
            .onFailure { vm.status = "Không đọc được ảnh: file hỏng hoặc định dạng không được hỗ trợ." }
    }

    Panel("1. Chọn ảnh") {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            TYPES.forEach { (type, name) ->
                FilterChip(selected = vm.type == type, onClick = { vm.type = type }, label = { Text(name) })
            }
        }
        val ofType = vm.images.filter { it.type == vm.type }
        if (ofType.isEmpty()) Hint("Không có ảnh test loại này trong ứng dụng.")
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(ofType, key = { it.id }) { image ->
                val thumb = remember(image) { image.input(context) }
                val chosen = vm.picked == null && vm.selected == image
                val shape = RoundedCornerShape(8.dp)
                Image(
                    thumb.asImageBitmap(), image.name,
                    Modifier.size(84.dp).clip(shape)
                        .border(if (chosen) 3.dp else 0.dp, if (chosen) MaterialTheme.colorScheme.primary else Color.Transparent, shape)
                        .clickable(enabled = !vm.busy) { vm.select(image) },
                    contentScale = ContentScale.Crop,
                )
            }
        }
        OutlinedButton(
            enabled = !vm.busy,
            onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
        ) {
            Icon(Icons.Outlined.PhotoLibrary, null)
            Spacer(Modifier.width(8.dp))
            Text("Chọn từ thư viện")
        }
    }

    Panel("2. Chế độ chạy") {
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            Backend.entries.forEachIndexed { i, b ->
                SegmentedButton(
                    selected = vm.backend == b, onClick = { vm.backend = b }, enabled = !vm.busy,
                    shape = SegmentedButtonDefaults.itemShape(i, Backend.entries.size),
                ) { Text(b.label) }
            }
        }
        Hint(describe(vm.backend))
    }

    Button(enabled = !vm.busy && vm.inputId != null, onClick = { vm.restoreSelected() }, modifier = Modifier.fillMaxWidth()) {
        Icon(Icons.Outlined.AutoFixHigh, null)
        Spacer(Modifier.width(8.dp))
        Text("Khôi phục")
    }
    if (vm.inputId == null) Hint("Chọn một ảnh ở bước 1 để bật nút Khôi phục.")

    val selected = if (vm.picked == null) vm.selected else null
    val input = vm.picked ?: remember(selected) { selected?.input(context) }
    if (input != null) {
        val gt = remember(selected) { selected?.gt(context) }
        val result = vm.inputId?.let { vm.results[vm.key(it, vm.backend)] }
        val psnrIn = remember(input, gt) { psnrOrNull(input, gt) }
        val psnrOut = remember(result, gt) { result?.let { psnrOrNull(it.bitmap, gt) } }
        Panel("3. Kết quả") {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                LabeledImage("Trước", input, Modifier.weight(1f))
                if (result != null) LabeledImage("Sau (${result.backend.label})", result.bitmap, Modifier.weight(1f))
            }
            if (result == null) Hint("Chưa có kết quả ở chế độ ${vm.backend.label}. Bấm Khôi phục.")
            else Hint("Chạm vào ảnh để phóng to.")
            TableRow(listOf("Kích thước", "${input.width}×${input.height}"))
            if (psnrIn != null) TableRow(listOf("PSNR trước", "${fmt(psnrIn, 2)} dB"))
            if (psnrIn != null && psnrOut != null) TableRow(
                listOf("PSNR sau", "${fmt(psnrOut, 2)} dB (${if (psnrOut >= psnrIn) "+" else ""}${fmt(psnrOut - psnrIn, 2)})"),
                header = true, colors = mapOf(1 to deltaColor(psnrOut - psnrIn)),
            )
            if (result != null) {
                TableRow(listOf("Số tile", "${result.tiles}"))
                TableRow(listOf("Thời gian CLIP", "${fmt(result.clipMs, 0)} ms"))
                TableRow(listOf("Thời gian VLU-Net", "${fmt(result.vluMs, 0)} ms (${fmt(result.vluMs / result.tiles, 0)} ms/tile)"))
                TableRow(listOf("Tổng thời gian", "${fmt(result.totalMs / 1000, 1)} s"))
                OutlinedButton(onClick = {
                    val name = "restored_${vm.inputId!!.replace('/', '_').removeSuffix(".png")}_${result.backend}_${System.currentTimeMillis()}.png"
                    runCatching { savePng(context, result.bitmap, name) }
                        .onSuccess { vm.status = "Đã lưu Pictures/VLUNet_N28/$name" }
                        .onFailure { vm.status = "Không lưu được: ${it.message}" }
                }) {
                    Icon(Icons.Outlined.SaveAlt, null)
                    Spacer(Modifier.width(8.dp))
                    Text("Lưu ảnh")
                }
            }
        }
    }

    TextButton(enabled = !vm.busy && vm.images.isNotEmpty(), onClick = { vm.restoreAll() }) {
        Text("Khôi phục tất cả ảnh test")
    }
}
