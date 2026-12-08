package com.example.safety

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import androidx.core.graphics.createBitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

private const val TAG = "DepthAnythingV2"
private const val MODEL_ASSET_NAME = "depth_anything_v2_small_wi8_afp32.tflite"
private const val INPUT_WIDTH = 686
private const val INPUT_HEIGHT = 518
private const val OUTPUT_GRID_SIZE = 256
private const val SERVING_SIGNATURE = "serving_default"

/**
 * 100% On-Device Monocular Depth Estimator backed by Depth Anything V2 Small (Dynamic INT8)
 * running on Google AI Edge LiteRT with strict single-thread CompiledModel confinement.
 *
 * Expects square center-cropped view matching the 256x256 safety & contour coordinate space,
 * produces NCHW float32 [1, 3, 518, 686], and downsamples [1, 518, 686] inverse depth cleanly
 * to 256x256 while preserving the cropped 256x256 color snapshot for visual verification.
 */
class DepthAnythingV2Estimator(
    private val context: Context
) : DepthEstimator {

    private val modelExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "DepthAnythingV2-LiteRT").apply { isDaemon = true }
    }

    @Volatile
    private var isClosed = false
    private var compiledModel: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var useExplicitSignature: Boolean = false
    private var lastError: String? = null
    private var lastRange: Float = -1f

    private val modelPixelCount = INPUT_WIDTH * INPUT_HEIGHT
    private val modelPixels = IntArray(modelPixelCount)
    private val floatInputBuffer = FloatArray(modelPixelCount * 3)
    private val modelBitmap: Bitmap = createBitmap(INPUT_WIDTH, INPUT_HEIGHT)
    private val modelCanvas = Canvas(modelBitmap)

    private val previewPixelCount = OUTPUT_GRID_SIZE * OUTPUT_GRID_SIZE
    private val previewPixels = IntArray(previewPixelCount)
    private val previewBitmap: Bitmap = createBitmap(OUTPUT_GRID_SIZE, OUTPUT_GRID_SIZE)
    private val previewCanvas = Canvas(previewBitmap)

    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val srcRect = Rect()
    private val modelDstRect = Rect(0, 0, INPUT_WIDTH, INPUT_HEIGHT)
    private val previewDstRect = Rect(0, 0, OUTPUT_GRID_SIZE, OUTPUT_GRID_SIZE)

    override fun warmUp(): Boolean {
        return runOnModelThread(defaultValue = false) {
            ensureInitialized()
        }
    }

    override fun diagnosticStatus(): String {
        val err = lastError
        return when {
            err != null -> "DAv2 Err:$err"
            compiledModel == null -> "DAv2 uninitialized"
            lastRange >= 0f -> "DAv2(${format3(lastRange)})"
            else -> "DAv2 ready"
        }
    }

    private fun <T> runOnModelThread(defaultValue: T, block: () -> T): T {
        if (isClosed) return defaultValue
        return try {
            modelExecutor.submit(Callable { block() }).get()
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Executor failure on DepthAnythingV2 thread", t)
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
                Log.w(TAG, "DAv2 CPU options create failed, retrying default CPU options", optErr)
                CompiledModel.create(context.assets, MODEL_ASSET_NAME)
            }

            try {
                inputBuffers = model.createInputBuffers(SERVING_SIGNATURE)
                outputBuffers = model.createOutputBuffers(SERVING_SIGNATURE)
                useExplicitSignature = true
            } catch (sigErr: Throwable) {
                Log.w(TAG, "DAv2 signature '$SERVING_SIGNATURE' buffers failed, using default index 0", sigErr)
                inputBuffers = model.createInputBuffers()
                outputBuffers = model.createOutputBuffers()
                useExplicitSignature = false
            }

            compiledModel = model
            lastError = null
            Log.i(TAG, "Depth Anything V2 Small LiteRT initialized on CPU ($threads threads, sig=$useExplicitSignature)")
            true
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Failed to initialize Depth Anything V2 LiteRT model", t)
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

        // Square center-crop aligns 1:1 with EfficientDet-Lite2 and the 256x256 contour canvas
        val side = minOf(bitmap.width, bitmap.height)
        val cropX = (bitmap.width - side) / 2
        val cropY = (bitmap.height - side) / 2
        srcRect.set(cropX, cropY, cropX + side, cropY + side)

        modelCanvas.drawBitmap(bitmap, srcRect, modelDstRect, paint)
        previewCanvas.drawBitmap(bitmap, srcRect, previewDstRect, paint)

        return try {
            modelBitmap.getPixels(modelPixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT)
            previewBitmap.getPixels(previewPixels, 0, OUTPUT_GRID_SIZE, 0, 0, OUTPUT_GRID_SIZE, OUTPUT_GRID_SIZE)

            // ImageNet-normalized NCHW float32 [1, 3, 518, 686]
            val gOffset = modelPixelCount
            val bOffset = modelPixelCount * 2
            for (i in 0 until modelPixelCount) {
                val px = modelPixels[i]
                val r = ((px shr 16) and 0xFF) * INV_255
                val g = ((px shr 8) and 0xFF) * INV_255
                val b = (px and 0xFF) * INV_255

                floatInputBuffer[i] = (r - MEAN_R) / STD_R
                floatInputBuffer[gOffset + i] = (g - MEAN_G) / STD_G
                floatInputBuffer[bOffset + i] = (b - MEAN_B) / STD_B
            }

            inputBuffers[0].writeFloat(floatInputBuffer)
            if (useExplicitSignature) {
                model.run(inputBuffers, outputBuffers, SERVING_SIGNATURE)
            } else {
                model.run(inputBuffers, outputBuffers)
            }
            val rawOutput = outputBuffers[0].readFloat()

            val croppedCopy = Bitmap.createBitmap(
                previewPixels,
                OUTPUT_GRID_SIZE,
                OUTPUT_GRID_SIZE,
                Bitmap.Config.ARGB_8888
            )

            downsampleAndNormalize(rawOutput, croppedCopy)
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Depth Anything V2 inference failed", t)
            null
        }
    }

    private fun downsampleAndNormalize(raw: FloatArray, croppedCopy: Bitmap?): DepthMapResult? {
        if (raw.size < modelPixelCount) {
            lastError = "Short output ${raw.size}"
            return null
        }

        // Bilinearly resample [518 x 686] -> [256 x 256] while filtering out any NaN/Inf
        val downsampled = FloatArray(previewPixelCount)
        val samples = FloatArray(previewPixelCount / 4)
        var sIdx = 0

        val scaleX = (INPUT_WIDTH - 1).toFloat() / (OUTPUT_GRID_SIZE - 1)
        val scaleY = (INPUT_HEIGHT - 1).toFloat() / (OUTPUT_GRID_SIZE - 1)

        for (y in 0 until OUTPUT_GRID_SIZE) {
            val fy = y * scaleY
            val y0 = fy.toInt().coerceIn(0, INPUT_HEIGHT - 2)
            val wy = fy - y0
            val row0 = y0 * INPUT_WIDTH
            val row1 = (y0 + 1) * INPUT_WIDTH
            val outRow = y * OUTPUT_GRID_SIZE

            for (x in 0 until OUTPUT_GRID_SIZE) {
                val fx = x * scaleX
                val x0 = fx.toInt().coerceIn(0, INPUT_WIDTH - 2)
                val wx = fx - x0

                val v00 = raw[row0 + x0]
                val v01 = raw[row0 + x0 + 1]
                val v10 = raw[row1 + x0]
                val v11 = raw[row1 + x0 + 1]

                val d = if (v00.isFinite() && v01.isFinite() && v10.isFinite() && v11.isFinite()) {
                    val top = v00 + (v01 - v00) * wx
                    val bot = v10 + (v11 - v10) * wx
                    top + (bot - top) * wy
                } else {
                    Float.NaN
                }

                val outIdx = outRow + x
                downsampled[outIdx] = d
                if (d.isFinite() && (outIdx and 3) == 0 && sIdx < samples.size) {
                    samples[sIdx++] = d
                }
            }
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

        val normalized = FloatArray(previewPixelCount)
        for (i in 0 until previewPixelCount) {
            val v = downsampled[i]
            normalized[i] = if (v.isFinite()) {
                ((v - p2) / range).coerceIn(0f, 1f)
            } else {
                0f
            }
        }

        return DepthMapResult(
            depthGrid = normalized,
            size = OUTPUT_GRID_SIZE,
            rawRange = rawSpread,
            activeAccelerator = "CPU",
            rawMedian = p50,
            rawP98 = p98,
            croppedInputBitmap = croppedCopy,
            modelName = "DAv2"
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
                    Log.w(TAG, "Error releasing Depth Anything V2 resources", t)
                } finally {
                    inputBuffers = emptyList()
                    outputBuffers = emptyList()
                    compiledModel = null
                }
            }.get(1500, TimeUnit.MILLISECONDS)
        } catch (t: Throwable) {
            Log.w(TAG, "DAv2 executor close timeout", t)
        } finally {
            modelExecutor.shutdown()
        }
    }

    private fun summarizeError(t: Throwable): String {
        val msg = (t.cause?.message ?: t.message ?: t.javaClass.simpleName).trim()
        return msg.take(42)
    }

    private fun format3(value: Float): String = ((value * 1000).toInt() / 1000.0).toString()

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
