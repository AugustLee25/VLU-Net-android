package com.nhom28.vlunet

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.MediaStore

val TYPES = listOf("haze" to "Sương mù", "rain" to "Mưa", "noise" to "Nhiễu", "blur" to "Nhoè", "lowlight" to "Thiếu sáng")

/** Ảnh test trong assets/test_images/<type>/{input,gt}/<name>. */
data class TestImage(val type: String, val name: String) {
    val id get() = "$type/$name"
    fun input(context: Context) = loadAsset(context, "test_images/$type/input/$name")!!
    fun gt(context: Context) = loadAsset(context, "test_images/$type/gt/$name")
}

fun listTestImages(context: Context): List<TestImage> = TYPES.flatMap { (type, _) ->
    context.assets.list("test_images/$type/input").orEmpty().sorted().map { TestImage(type, it) }
}

fun loadAsset(context: Context, path: String): Bitmap? = try {
    context.assets.open(path).use {
        BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inScaled = false })
    }
} catch (e: java.io.IOException) {
    null
}

/** Ảnh từ thư viện (đã xoay theo EXIF, vùng trong suốt trải lên nền trắng); cạnh dài > maxSide thì thu nhỏ. Trả về (ảnh, có thu nhỏ). */
fun loadFromUri(context: Context, uri: Uri, maxSide: Int = 1024): Pair<Bitmap, Boolean> {
    var scaled = false
    val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        val long = maxOf(info.size.width, info.size.height)
        if (long > maxSide) {
            scaled = true
            decoder.setTargetSize(info.size.width * maxSide / long, info.size.height * maxSide / long)
        }
    }
    // model chỉ nhận RGB: nếu giữ alpha, pixel trong suốt thành đen
    val opaque = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
    Canvas(opaque).apply {
        drawColor(Color.WHITE)
        drawBitmap(bitmap, 0f, 0f, null)
    }
    return opaque to scaled
}

/** Ghi file vào bộ nhớ chung qua MediaStore (không cần quyền trên Android 10+). */
private fun saveToStore(context: Context, collection: Uri, dir: String, name: String, mime: String, write: (java.io.OutputStream) -> Unit) {
    val values = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, name)
        put(MediaStore.MediaColumns.MIME_TYPE, mime)
        put(MediaStore.MediaColumns.RELATIVE_PATH, dir)
    }
    val uri = checkNotNull(context.contentResolver.insert(collection, values)) { "Không tạo được file $name" }
    context.contentResolver.openOutputStream(uri)!!.use(write)
}

fun savePng(context: Context, bitmap: Bitmap, name: String) =
    saveToStore(context, MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "Pictures/VLUNet_N28", name, "image/png") {
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
    }

fun saveCsv(context: Context, text: String, name: String) =
    saveToStore(context, MediaStore.Downloads.EXTERNAL_CONTENT_URI, "Download", name, "text/csv") {
        it.write(text.toByteArray())
    }
