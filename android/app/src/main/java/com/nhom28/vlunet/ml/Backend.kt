package com.nhom28.vlunet.ml

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/** GPU: CLIP + VLU-Net trên GPU. HYBRID: CLIP trên CPU, VLU-Net trên GPU. CPU: cả hai trên CPU. */
enum class Backend(val label: String) { GPU("GPU"), HYBRID("GPU+CPU"), CPU("CPU") }

fun loadModel(context: Context, name: String): MappedByteBuffer =
    context.assets.openFd("models/$name").use { fd ->
        FileInputStream(fd.fileDescriptor).use { it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength) }
    }

fun floatBuffer(floats: Int): ByteBuffer = ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())

/**
 * Interpreter + GPU delegate. GPU delegate yêu cầu tạo và chạy trên cùng một thread:
 * mọi lời gọi phải đến từ luồng inference duy nhất của AppViewModel.
 */
class TfModel(context: Context, name: String, useGpu: Boolean) : Closeable {
    private var delegate: GpuDelegate? = null
    val interpreter: Interpreter

    init {
        val buffer = try {
            loadModel(context, name)
        } catch (e: java.io.IOException) {
            throw IllegalStateException("Thiếu model assets/models/$name", e)
        }
        val options = Interpreter.Options().setNumThreads(4) // XNNPACK bật mặc định
        interpreter = try {
            if (useGpu) {
                val gpu = CompatibilityList().use { list ->
                    check(list.isDelegateSupportedOnThisDevice) { "thiết bị không có GPU delegate" }
                    // fp32 theo yêu cầu đề: không cho phép giảm độ chính xác xuống fp16
                    GpuDelegate(list.bestOptionsForThisDevice.setPrecisionLossAllowed(false))
                }
                delegate = gpu
                options.addDelegate(gpu)
            }
            Interpreter(buffer, options)
        } catch (e: Throwable) {
            delegate?.close()
            if (useGpu) throw UnsupportedOperationException("Không hỗ trợ GPU: ${e.message}", e) else throw e
        }
    }

    val inputShapes get() = (0 until interpreter.inputTensorCount).map { interpreter.getInputTensor(it).shape() }
    val outputShapes get() = (0 until interpreter.outputTensorCount).map { interpreter.getOutputTensor(it).shape() }

    /** Chạy model, trả về thời gian interpreter.run tính bằng ms. */
    fun run(inputs: Array<ByteBuffer>, vararg outputs: Pair<Int, ByteBuffer>): Double {
        inputs.forEach { it.rewind() }
        outputs.forEach { it.second.rewind() }
        val map = HashMap<Int, Any>()
        outputs.forEach { map[it.first] = it.second }
        val start = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(*inputs), map)
        val ms = (System.nanoTime() - start) / 1e6
        outputs.forEach { it.second.rewind() }
        return ms
    }

    override fun close() {
        interpreter.close()
        delegate?.close()
    }
}
