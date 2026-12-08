package com.example.safety

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.core.graphics.createBitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.Closeable
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

private const val TAG = "MiDaSDepthEstimator"
private const val MODEL_ASSET_NAME = "midas_small_256_fp16.tflite"
private const val DEPTH_INPUT_SIZE = 256
private const val SERVING_SIGNATURE = "serving_default"

/**
 * Result of a relative inverse-depth estimation pass.
 * Values are normalized to [0f..1f] where higher values represent closer surfaces.
 */
data class DepthMapResult(
    val depthGrid: FloatArray,
    val size: Int = DEPTH_INPUT_SIZE,
    val rawRange: Float = 0f,
    val activeAccelerator: String = "CPU",
    val rawMedian: Float = 0f,
    val rawP98: Float = 1f,
    val croppedInputBitmap: Bitmap? = null,
    val modelName: String = "Depth"
)

interface DepthEstimator : Closeable {
    fun estimateDepthMap(bitmap: Bitmap): DepthMapResult?
    fun warmUp(): Boolean
    fun diagnosticStatus(): String = "Ready"
}

/**
 * 100% On-Device Monocular Depth Estimator backed by Google AI Edge LiteRT (MiDaS v2.1 Small FP16).
 * Operates completely offline on single snapshots with strict single-thread CompiledModel confinement.
 */
class MiDaSDepthEstimator(
    private val context: Context
) : DepthEstimator {

    private val modelExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "MiDaS-LiteRT").apply { isDaemon = true }
    }

    @Volatile
    private var isClosed = false
    private var compiledModel: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var useExplicitSignature: Boolean = false
    private var activeAcceleratorName: String = "CPU"
    private var lastError: String? = null
    private var lastRange: Float = -1f

    // Reusable buffers to minimize GC allocation per snapshot (used strictly on modelExecutor thread)
    private val pixelBuffer = IntArray(DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE)
    private val floatInputBuffer = FloatArray(DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE * 3)
    private val workingBitmap: Bitmap = createBitmap(DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE)
    private val workingCanvas = android.graphics.Canvas(workingBitmap)
    private val cropPaint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
    private val srcRect = android.graphics.Rect()
    private val dstRect = android.graphics.Rect(0, 0, DEPTH_INPUT_SIZE, DEPTH_INPUT_SIZE)

    override fun warmUp(): Boolean {
        return runOnModelThread(defaultValue = false) {
            ensureInitialized()
        }
    }

    override fun diagnosticStatus(): String {
        val err = lastError
        return when {
            err != null -> "MiDaS Err:$err"
            compiledModel == null -> "MiDaS uninitialized"
            lastRange >= 0f -> "MiDaS(${format2(lastRange)})"
            else -> "MiDaS ready"
        }
    }

    private fun <T> runOnModelThread(defaultValue: T, block: () -> T): T {
        if (isClosed) return defaultValue
        return try {
            modelExecutor.submit(Callable { block() }).get()
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Executor failure on MiDaS thread", t)
            defaultValue
        }
    }

    private fun ensureInitialized(): Boolean {
        if (isClosed) return false
        if (compiledModel != null) return true

        return try {
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val model = try {
                val options = CompiledModel.Options(Accelerator.CPU).apply {
                    cpuOptions = CompiledModel.CpuOptions(numThreads = threads)
                }
                CompiledModel.create(context.assets, MODEL_ASSET_NAME, options)
            } catch (optErr: Throwable) {
                Log.w(TAG, "MiDaS CPU options create failed, retrying default CPU options", optErr)
                CompiledModel.create(context.assets, MODEL_ASSET_NAME)
            }

            try {
                inputBuffers = model.createInputBuffers(SERVING_SIGNATURE)
                outputBuffers = model.createOutputBuffers(SERVING_SIGNATURE)
                useExplicitSignature = true
            } catch (sigErr: Throwable) {
                Log.w(TAG, "MiDaS signature '$SERVING_SIGNATURE' buffers failed, using default index 0", sigErr)
                inputBuffers = model.createInputBuffers()
                outputBuffers = model.createOutputBuffers()
                useExplicitSignature = false
            }

            compiledModel = model
            activeAcceleratorName = "CPU"
            lastError = null
            Log.i(TAG, "MiDaS LiteRT initialized on CPU ($threads threads, sig=$useExplicitSignature)")
            true
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Failed to initialize LiteRT MiDaS model", t)
            false
        }
    }

    override fun estimateDepthMap(bitmap: Bitmap): DepthMapResult? {
        return runOnModelThread(defaultValue = null) {
            estimateInternal(bitmap)
        }
    }

    private fun estimateInternal(bitmap: Bitmap): DepthMapResult? {
        if (!ensureInitialized()) return null
        val model = compiledModel ?: return null
        if (inputBuffers.isEmpty() || outputBuffers.isEmpty()) {
            lastError = "Empty tensor buffers"
            return null
        }

        val inputBitmap = if (bitmap.width == DEPTH_INPUT_SIZE && bitmap.height == DEPTH_INPUT_SIZE) {
            bitmap
        } else {
            val side = minOf(bitmap.width, bitmap.height)
            val cropX = (bitmap.width - side) / 2
            val cropY = (bitmap.height - side) / 2
            srcRect.set(cropX, cropY, cropX + side, cropY + side)
            workingCanvas.drawBitmap(bitmap, srcRect, dstRect, cropPaint)
            workingBitmap
        }

        return try {
            inputBitmap.getPixels(
                pixelBuffer,
                0,
                DEPTH_INPUT_SIZE,
                0,
                0,
                DEPTH_INPUT_SIZE,
                DEPTH_INPUT_SIZE
            )

            // Convert ARGB -> ImageNet-normalized NHWC float32 [1, 256, 256, 3]
            var outIdx = 0
            for (i in pixelBuffer.indices) {
                val px = pixelBuffer[i]
                val r = ((px shr 16) and 0xFF) * INV_255
                val g = ((px shr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255

                floatInputBuffer[outIdx++] = (r - MEAN_R) / STD_R
                floatInputBuffer[outIdx++] = (g - MEAN_G) / STD_G
                floatInputBuffer[outIdx++] = (b - MEAN_B) / STD_B
            }

            inputBuffers[0].writeFloat(floatInputBuffer)
            if (useExplicitSignature) {
                model.run(inputBuffers, outputBuffers, SERVING_SIGNATURE)
            } else {
                model.run(inputBuffers, outputBuffers)
            }
            val rawDepth = outputBuffers[0].readFloat()

            val croppedCopy = Bitmap.createBitmap(
                pixelBuffer,
                DEPTH_INPUT_SIZE,
                DEPTH_INPUT_SIZE,
                Bitmap.Config.ARGB_8888
            )
            normalizePercentile(rawDepth, croppedCopy)
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "MiDaS depth inference failed", t)
            null
        }
    }

    private fun normalizePercentile(raw: FloatArray, croppedCopy: Bitmap? = null): DepthMapResult? {
        val expectedCount = DEPTH_INPUT_SIZE * DEPTH_INPUT_SIZE
        if (raw.size < expectedCount) {
            lastError = "Short output ${raw.size}"
            return null
        }

        val samples = FloatArray(expectedCount / 4)
        var sIdx = 0
        var i = 0
        while (i < expectedCount && sIdx < samples.size) {
            val v = raw[i]
            if (v.isFinite()) {
                samples[sIdx++] = v
            }
            i += 4
        }
        if (sIdx < 16) {
            lastError = "Non-finite output"
            return null
        }
        samples.sort(0, sIdx)

        val p2 = samples[(sIdx * 0.02f).toInt().coerceIn(0, sIdx - 1)]
        val p50 = samples[(sIdx * 0.50f).toInt().coerceIn(0, sIdx - 1)]
        val p98 = samples[(sIdx * 0.98f).toInt().coerceIn(0, sIdx - 1)]
        val rawSpread = (p98 - p2)
        val range = rawSpread.coerceAtLeast(1e-5f)
        lastRange = rawSpread
        lastError = null

        val normalized = FloatArray(expectedCount)
        for (idx in 0 until expectedCount) {
            val v = raw[idx]
            normalized[idx] = if (v.isFinite()) {
                ((v - p2) / range).coerceIn(0f, 1f)
            } else {
                0f
            }
        }

        return DepthMapResult(
            depthGrid = normalized,
            size = DEPTH_INPUT_SIZE,
            rawRange = rawSpread,
            activeAccelerator = activeAcceleratorName,
            rawMedian = p50,
            rawP98 = p98,
            croppedInputBitmap = croppedCopy,
            modelName = "MiDaS"
        )
    }

    override fun close() {
        if (isClosed) return
        isClosed = true
        try {
            modelExecutor.submit {
                try {
                    inputBuffers.forEach { it.close() }
                    outputBuffers.forEach { it.close() }
                    compiledModel?.close()
                } catch (t: Throwable) {
                    Log.w(TAG, "Error releasing LiteRT MiDaS resources", t)
                } finally {
                    inputBuffers = emptyList()
                    outputBuffers = emptyList()
                    compiledModel = null
                }
            }.get(1500, TimeUnit.MILLISECONDS)
        } catch (t: Throwable) {
            Log.w(TAG, "MiDaS executor close timeout", t)
        } finally {
            modelExecutor.shutdown()
        }
    }

    private fun summarizeError(t: Throwable): String {
        val msg = (t.cause?.message ?: t.message ?: t.javaClass.simpleName).trim()
        return msg.take(42)
    }

    private fun format2(value: Float): String = ((value * 100).toInt() / 100.0).toString()

    private companion object {
        const val INV_255 = 1f / 255f
        const val MEAN_R = 0.485f
        const val MEAN_G = 0.456f
        const val MEAN_B = 0.406f
        const val STD_R = 0.229f
        const val STD_G = 0.224f
        const val STD_B = 0.225f
    }
}
