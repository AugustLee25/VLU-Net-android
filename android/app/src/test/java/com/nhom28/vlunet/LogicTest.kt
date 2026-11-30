package com.nhom28.vlunet

import com.nhom28.vlunet.ml.Det
import com.nhom28.vlunet.ml.Metrics
import com.nhom28.vlunet.ml.Tiler
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.log10
import kotlin.random.Random

class TilerTest {
    @Test fun identityKeepsImage() {
        for ((h, w) in listOf(256 to 256, 300 to 457, 100 to 80, 1 to 700)) {
            val img = FloatArray(h * w * 3) { Random.nextFloat() }
            var calls = 0
            val out = Tiler.restore(img, h, w) { calls++; it.copyOf() }
            assertArrayEquals(img, out, 1e-5f)
            assertEquals(Tiler.tileCount(h, w), calls)
        }
    }

    @Test fun tileCountsPaddingWindow() {
        assertEquals(1, Tiler.tileCount(256, 256))
        assertEquals(9, Tiler.tileCount(480, 480))
        assertEquals(16, Tiler.tileCount(513, 513))
        assertEquals(384, Tiler.paddedLength(257))
        // np.pad([0,1,2], (0,5), 'reflect') = 0 1 2 1 0 1 2 1
        assertEquals(listOf(0, 1, 2, 1, 0, 1, 2, 1), (0 until 8).map { Tiler.reflect(it, 3) })
        assertEquals(1f / 129, Tiler.ramp(0), 1e-7f)
        assertEquals(128f / 129, Tiler.ramp(127), 1e-7f)
        assertEquals(1f / 129, Tiler.ramp(255), 1e-7f)
    }
}

class MetricsTest {
    private val a = Det(0f, 0f, 10f, 10f, 1, 0.9f)
    private val b = Det(20f, 20f, 40f, 40f, 2, 0.8f)

    @Test fun perfectAndEmpty() {
        assertEquals(1.0, Metrics.map(listOf(listOf(a, b) to listOf(a, b)), Metrics::boxIou).second, 1e-9)
        assertEquals(0.0, Metrics.map(listOf(emptyList<Det>() to listOf(a)), Metrics::boxIou).first, 1e-9)
        assertTrue(Metrics.meanAp(listOf(listOf(a) to emptyList()), 0.5f, Metrics::boxIou).isNaN())
    }

    @Test fun halfRecallAndFalsePositive() {
        // 2 GT cùng lớp, 1 dự đoán đúng -> recall 0.5 -> 51/101 điểm có precision 1
        val g = listOf(a, Det(50f, 50f, 60f, 60f, 1, 1f))
        assertEquals(51.0 / 101, Metrics.meanAp(listOf(listOf(a) to g), 0.5f, Metrics::boxIou), 1e-9)
        // false positive điểm cao hơn true positive -> precision 0.5
        val fp = Det(80f, 80f, 90f, 90f, 1, 0.99f)
        assertEquals(0.5, Metrics.meanAp(listOf(listOf(fp, a) to listOf(a)), 0.5f, Metrics::boxIou), 1e-9)
    }

    @Test fun iouAndPsnr() {
        assertEquals(1f / 3, Metrics.boxIou(a, Det(5f, 0f, 15f, 10f, 1, 1f)), 1e-6f)
        val m1 = Det(0f, 0f, 1f, 1f, 0, 1f, longArrayOf(0b1110L))
        val m2 = Det(0f, 0f, 1f, 1f, 0, 1f, longArrayOf(0b0111L))
        assertEquals(0.5f, Metrics.maskIou(m1, m2), 1e-6f)
        assertEquals(10 * log10(255.0 * 255 * 3), Metrics.psnr(intArrayOf(0), intArrayOf(1)), 1e-9)
    }
}

class BicubicTest {
    // Giá trị lấy từ torch F.interpolate(mode="bicubic", antialias=True) trên cùng ảnh 9x13.
    private val img = FloatArray(9 * 13 * 3) { it * 37 % 256 / 255f }

    @Test fun matchesTorchDownscale() = assertArrayEquals(
        floatArrayOf(0.42527f, 0.574414f, 0.512216f, 0.496835f, 0.425184f, 0.481701f, 0.505773f, 0.541324f, 0.452882f),
        com.nhom28.vlunet.ml.resizeCropBicubic(img, 9, 13, 4, 5, 1, 1, 3).copyOf(9), 1e-5f,
    )

    @Test fun matchesTorchUpscale() = assertArrayEquals(
        floatArrayOf(0.52886f, 0.537929f, 0.701777f, 0.864522f, 0.27065f, 0.416115f, 0.810784f, 0.195956f, 0.375797f),
        com.nhom28.vlunet.ml.resizeCropBicubic(img, 9, 13, 18, 26, 3, 5, 3).copyOf(9), 1e-5f,
    )
}
