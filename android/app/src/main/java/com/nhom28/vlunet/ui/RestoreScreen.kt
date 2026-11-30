package com.nhom28.vlunet.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.nhom28.vlunet.AppViewModel
import com.nhom28.vlunet.TYPES
import com.nhom28.vlunet.fmt
import com.nhom28.vlunet.loadFromUri
import com.nhom28.vlunet.ml.Backend
import com.nhom28.vlunet.psnrOrNull
import com.nhom28.vlunet.savePng

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RestoreScreen(vm: AppViewModel) = Screen {
    val context = LocalContext.current
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) runCatching { loadFromUri(context, uri) }
            .onSuccess { (bitmap, scaled) ->
                vm.pick(bitmap)
                vm.status = if (scaled) "Ảnh lớn đã được thu nhỏ còn ${bitmap.width}×${bitmap.height}" else ""
            }
            .onFailure { vm.status = "Không đọc được ảnh: ${it.message}" }
    }

    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        TYPES.forEach { (type, name) ->
            FilterChip(selected = vm.type == type, onClick = { vm.type = type }, label = { Text(name) })
        }
    }
    val ofType = vm.images.filter { it.type == vm.type }
    if (ofType.isEmpty()) Text("Không có ảnh test loại này trong ứng dụng.")
    LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        items(ofType, key = { it.id }) { image ->
            val thumb = remember(image) { image.input(context) }
            val chosen = vm.picked == null && vm.selected == image
            Image(
                thumb.asImageBitmap(), image.name,
                Modifier.size(88.dp)
                    .border(if (chosen) 3.dp else 0.dp, if (chosen) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surface)
                    .clickable(enabled = !vm.busy) { vm.select(image) },
                contentScale = ContentScale.Crop,
            )
        }
    }
    OutlinedButton(
        enabled = !vm.busy,
        onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
    ) { Text("Chọn từ thư viện") }

    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        Backend.entries.forEachIndexed { i, b ->
            SegmentedButton(
                selected = vm.backend == b, onClick = { vm.backend = b }, enabled = !vm.busy,
                shape = SegmentedButtonDefaults.itemShape(i, Backend.entries.size),
            ) { Text(b.label) }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(enabled = !vm.busy && vm.inputId != null, onClick = { vm.restoreSelected() }) { Text("Khôi phục") }
        OutlinedButton(enabled = !vm.busy && vm.images.isNotEmpty(), onClick = { vm.restoreAll() }) {
            Text("Khôi phục tất cả ảnh test")
        }
    }

    val selected = if (vm.picked == null) vm.selected else null
    val input = vm.picked ?: remember(selected) { selected?.input(context) } ?: return@Screen
    val gt = remember(selected) { selected?.gt(context) }
    val result = vm.inputId?.let { vm.results[vm.key(it, vm.backend)] }
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        LabeledImage("Trước", input, Modifier.weight(1f))
        if (result != null) LabeledImage("Sau (${result.backend.label})", result.bitmap, Modifier.weight(1f))
    }
    val psnrIn = remember(input, gt) { psnrOrNull(input, gt) }
    val psnrOut = remember(result, gt) { result?.let { psnrOrNull(it.bitmap, gt) } }
    val info = buildString {
        append("Kích thước: ${input.width}×${input.height}")
        if (psnrIn != null) append("\nPSNR ảnh suy giảm / GT: ${fmt(psnrIn, 2)} dB")
        if (psnrOut != null) append("\nPSNR ảnh khôi phục / GT: ${fmt(psnrOut, 2)} dB")
        if (result != null) {
            append("\nSố tile: ${result.tiles}")
            append("\nCLIP: ${fmt(result.clipMs, 0)} ms")
            append("\nVLU-Net: ${fmt(result.vluMs, 0)} ms (${fmt(result.vluMs / result.tiles, 0)} ms/tile)")
            append("\nTổng thời gian: ${fmt(result.totalMs, 0)} ms")
        }
    }
    Text(info, fontSize = 14.sp)
    if (result != null) OutlinedButton(onClick = {
        val name = "restored_${vm.inputId!!.replace('/', '_').removeSuffix(".png")}_${result.backend}_${System.currentTimeMillis()}.png"
        runCatching { savePng(context, result.bitmap, name) }
            .onSuccess { vm.status = "Đã lưu Pictures/VLUNet_N28/$name" }
            .onFailure { vm.status = "Không lưu được: ${it.message}" }
    }) { Text("Lưu ảnh") }
}
