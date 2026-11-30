package com.nhom28.vlunet.ml

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import org.tensorflow.lite.Interpreter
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
 * Một model fp32 trên CPU hoặc GPU.
 * - CPU: Interpreter + XNNPACK, 4 luồng.
 * - GPU: CompiledModel của LiteRT (OpenCL; máy không có OpenCL thì OpenGL/WebGPU), tính fp32, tắt tự chuyển
 *   về CPU: hoặc chạy trọn trên GPU, hoặc báo UnsupportedOperationException.
 * Mọi lời gọi phải đến từ luồng inference duy nhất của AppViewModel (GPU cần tạo và chạy cùng thread).
 */
class TfModel(context: Context, name: String, useGpu: Boolean) : Closeable {
    private var interpreter: Interpreter? = null
    private var compiled: CompiledModel? = null
    private var gpuIn: List<TensorBuffer> = emptyList()
    private var gpuOut: List<TensorBuffer> = emptyList()

    /** Số phần tử float của từng input, theo thứ tự truyền vào [run]. */
    val inputSizes: List<Int>

    init {
        val buffer = try {
            loadModel(context, name)
        } catch (e: java.io.IOException) {
            throw IllegalStateException("Thiếu model assets/models/$name", e)
        }
        if (useGpu) {
            try {
                // fp32 theo yêu cầu đề: không cho giảm độ chính xác xuống fp16
                val options = CompiledModel.Options(Accelerator.GPU).disableAutoFallbackToCpu()
                options.gpuOptions = CompiledModel.GpuOptions(precision = CompiledModel.GpuOptions.Precision.FP32)
                val model = CompiledModel.create(context.assets, "models/$name", options)
                compiled = model
                gpuIn = model.createInputBuffers()
                gpuOut = model.createOutputBuffers()
                inputSizes = gpuIn.map { it.readFloat().size }
            } catch (e: Throwable) {
                close()
                throw UnsupportedOperationException("Không hỗ trợ GPU: ${e.message}", e)
            }
        } else {
            val cpu = Interpreter(buffer, Interpreter.Options().setNumThreads(4)) // XNNPACK bật mặc định
            interpreter = cpu
            inputSizes = (0 until cpu.inputTensorCount).map { cpu.getInputTensor(it).numElements() }
        }
    }

    // Shape chỉ cần cho YOLO, vốn chỉ chạy CPU.
    val inputShapes get() = interpreter!!.let { i -> (0 until i.inputTensorCount).map { i.getInputTensor(it).shape() } }
    val outputShapes get() = interpreter!!.let { i -> (0 until i.outputTensorCount).map { i.getOutputTensor(it).shape() } }

    /** Chạy model, trả về thời gian suy luận tính bằng ms (gồm chép dữ liệu vào/ra bộ nhớ của model). */
    fun run(inputs: Array<ByteBuffer>, vararg outputs: Pair<Int, ByteBuffer>): Double {
        inputs.forEach { it.rewind() }
        outputs.forEach { it.second.rewind() }
        val ms = interpreter?.let { runCpu(it, inputs, outputs) } ?: runGpu(inputs, outputs)
        outputs.forEach { it.second.rewind() }
        return ms
    }

    private fun runCpu(cpu: Interpreter, inputs: Array<ByteBuffer>, outputs: Array<out Pair<Int, ByteBuffer>>): Double {
        val map = HashMap<Int, Any>()
        outputs.forEach { map[it.first] = it.second }
        val start = System.nanoTime()
        cpu.runForMultipleInputsOutputs(arrayOf<Any>(*inputs), map)
        return (System.nanoTime() - start) / 1e6
    }

    private fun runGpu(inputs: Array<ByteBuffer>, outputs: Array<out Pair<Int, ByteBuffer>>): Double {
        val floats = inputs.map { b -> FloatArray(b.capacity() / 4).also { b.asFloatBuffer().get(it) } }
        val start = System.nanoTime()
        floats.forEachIndexed { i, f -> gpuIn[i].writeFloat(f) }
        compiled!!.run(gpuIn, gpuOut)
        val results = outputs.map { gpuOut[it.first].readFloat() } // đọc về = chờ GPU tính xong
        val ms = (System.nanoTime() - start) / 1e6
        outputs.forEachIndexed { i, (_, b) -> b.asFloatBuffer().put(results[i]) }
        return ms
    }

    override fun close() {
        interpreter?.close()
        gpuIn.forEach { it.close() }
        gpuOut.forEach { it.close() }
        compiled?.close()
    }
}
