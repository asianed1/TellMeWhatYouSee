package com.example.safety

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import androidx.core.graphics.createBitmap
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import java.io.Closeable
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

private const val TAG = "EfficientDetDetector"
private const val MODEL_ASSET_NAME = "efficientdet_lite2_int8.tflite"
private const val LABELS_ASSET_NAME = "coco_labels.txt"
private const val INPUT_SIZE = 448
private const val NUM_ANCHORS = 37629
private const val NUM_CLASSES = 90
private const val SERVING_SIGNATURE = "serving_default"

/**
 * A physical object recognized in normalized [0..1] square-crop coordinates.
 */
data class RecognizedObject(
    val label: String,
    val confidence: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val isHighRiskVehicleOrPerson: Boolean = false
)

interface ObjectDetector : Closeable {
    fun warmUp(): Boolean
    fun detect(bitmap: Bitmap): List<RecognizedObject>
    fun diagnosticStatus(): String = "Ready"
}

/**
 * 100% On-Device Object Detector backed by MediaPipe EfficientDet-Lite2 (INT8/UINT8) on LiteRT.
 * Confines all CompiledModel calls to a single dedicated background thread and tunes focal-loss
 * thresholds so real-world indoor furniture (couch, chair, table) and hazards trigger reliably.
 */
class EfficientDetObjectDetector(
    private val context: Context
) : ObjectDetector {

    private data class Anchor(val xc: Float, val yc: Float, val w: Float, val h: Float)

    private val modelExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "EfficientDet-LiteRT").apply { isDaemon = true }
    }

    @Volatile
    private var isClosed = false
    private var compiledModel: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var useExplicitSignature: Boolean = false
    private var labels: List<String> = emptyList()
    private var lastError: String? = null
    private var lastTopLabel: String? = null
    private var lastTopScore: Float = 0f
    private var lastCount: Int = -1

    private val pixelCount = INPUT_SIZE * INPUT_SIZE
    private val pixels = IntArray(pixelCount)
    private val byteInput = ByteArray(pixelCount * 3)
    private val workingBitmap: Bitmap = createBitmap(INPUT_SIZE, INPUT_SIZE)
    private val workingCanvas = Canvas(workingBitmap)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val srcRect = Rect()
    private val dstRect = Rect(0, 0, INPUT_SIZE, INPUT_SIZE)

    private val anchors: List<Anchor> by lazy { generateEfficientDetLite2Anchors() }

    override fun warmUp(): Boolean {
        return runOnModelThread(defaultValue = false) {
            ensureInitialized()
        }
    }

    override fun diagnosticStatus(): String {
        val err = lastError
        return when {
            err != null -> "DetErr:$err"
            compiledModel == null -> "Det idle"
            lastCount > 0 -> "Det:$lastCount"
            lastTopLabel != null -> "Det:0(${lastTopLabel}:${format2(lastTopScore)})"
            lastCount == 0 -> "Det:0"
            else -> "Det ready"
        }
    }

    private fun <T> runOnModelThread(defaultValue: T, block: () -> T): T {
        if (isClosed) return defaultValue
        return try {
            modelExecutor.submit(Callable { block() }).get()
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Executor failure on EfficientDet thread", t)
            defaultValue
        }
    }

    private fun ensureInitialized(): Boolean {
        if (isClosed) return false
        if (compiledModel != null) return true

        return try {
            labels = runCatching {
                context.assets.open(LABELS_ASSET_NAME).bufferedReader().use { reader ->
                    reader.readLines().filter { it.isNotEmpty() }
                }
            }.getOrNull()?.takeIf { it.size >= NUM_CLASSES } ?: COCO_LABELS

            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val model = LiteRtModelLoader.loadModel(context, MODEL_ASSET_NAME, threads)

            try {
                inputBuffers = model.createInputBuffers(SERVING_SIGNATURE)
                outputBuffers = model.createOutputBuffers(SERVING_SIGNATURE)
                useExplicitSignature = true
            } catch (sigErr: Throwable) {
                Log.w(TAG, "EfficientDet signature '$SERVING_SIGNATURE' failed, using default index 0", sigErr)
                inputBuffers = model.createInputBuffers()
                outputBuffers = model.createOutputBuffers()
                useExplicitSignature = false
            }

            compiledModel = model
            anchors.size
            lastError = null
            Log.i(TAG, "EfficientDet-Lite2 initialized on CPU ($threads threads, sig=$useExplicitSignature)")
            true
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "Failed to initialize EfficientDet-Lite2 LiteRT model", t)
            false
        }
    }

    override fun detect(bitmap: Bitmap): List<RecognizedObject> {
        return runOnModelThread(defaultValue = emptyList()) {
            detectInternal(bitmap)
        }
    }

    private fun detectInternal(bitmap: Bitmap): List<RecognizedObject> {
        if (!ensureInitialized()) return emptyList()
        val model = compiledModel ?: return emptyList()
        if (inputBuffers.isEmpty() || outputBuffers.size < 2) {
            lastError = "Missing buffers"
            return emptyList()
        }

        val side = minOf(bitmap.width, bitmap.height)
        val cropX = (bitmap.width - side) / 2
        val cropY = (bitmap.height - side) / 2
        srcRect.set(cropX, cropY, cropX + side, cropY + side)
        workingCanvas.drawBitmap(bitmap, srcRect, dstRect, paint)

        return try {
            workingBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
            var outIdx = 0
            for (i in 0 until pixelCount) {
                val px = pixels[i]
                byteInput[outIdx++] = ((px shr 16) and 0xFF).toByte()
                byteInput[outIdx++] = ((px shr 8) and 0xFF).toByte()
                byteInput[outIdx++] = (px and 0xFF).toByte()
            }

            inputBuffers[0].writeInt8(byteInput)
            if (useExplicitSignature) {
                model.run(inputBuffers, outputBuffers, SERVING_SIGNATURE)
            } else {
                model.run(inputBuffers, outputBuffers)
            }

            val out0 = outputBuffers[0].readFloat()
            val out1 = outputBuffers[1].readFloat()

            // Identify scores vs locations strictly by tensor length so ordering never breaks
            val scores: FloatArray
            val boxes: FloatArray
            if (out0.size == NUM_ANCHORS * NUM_CLASSES && out1.size == NUM_ANCHORS * 4) {
                scores = out0
                boxes = out1
            } else if (out1.size == NUM_ANCHORS * NUM_CLASSES && out0.size == NUM_ANCHORS * 4) {
                scores = out1
                boxes = out0
            } else {
                lastError = "Shape ${out0.size}/${out1.size}"
                Log.w(TAG, "Unexpected output tensor sizes: ${out0.size}, ${out1.size}")
                return emptyList()
            }

            lastError = null
            decodeAndFilter(scores, boxes)
        } catch (t: Throwable) {
            lastError = summarizeError(t)
            Log.e(TAG, "EfficientDet-Lite2 inference failed", t)
            emptyList()
        }
    }

    private fun decodeAndFilter(scores: FloatArray, rawBoxes: FloatArray): List<RecognizedObject> {
        val candidates = ArrayList<RecognizedObject>(16)
        var maxMobScore = 0f
        var maxMobLabel: String? = null

        for (i in 0 until NUM_ANCHORS) {
            val scoreBase = i * NUM_CLASSES
            var bestClass = -1
            var bestScore = MIN_LOGISTIC_PREFILTER

            for (c in 0 until NUM_CLASSES) {
                val s = scores[scoreBase + c]
                if (!s.isFinite() || s <= bestScore) continue
                val rawLabel = labels.getOrNull(c) ?: continue
                if (rawLabel == "???" || rawLabel !in MOBILITY_OBSTACLE_CLASSES) continue
                bestScore = s
                bestClass = c
                if (s > maxMobScore) {
                    maxMobScore = s
                    maxMobLabel = formatSpokenLabel(rawLabel)
                }
            }
            if (bestClass < 0) continue

            val label = labels[bestClass]
            val requiredThreshold = if (label in HIGH_PRIORITY_CLASSES) 0.26f else 0.34f
            if (bestScore < requiredThreshold) continue

            val boxBase = i * 4
            val anchor = anchors[i]
            val dy = rawBoxes[boxBase]
            val dx = rawBoxes[boxBase + 1]
            val dh = rawBoxes[boxBase + 2]
            val dw = rawBoxes[boxBase + 3]
            if (!dy.isFinite() || !dx.isFinite() || !dh.isFinite() || !dw.isFinite()) continue

            val yCenter = dy * anchor.h + anchor.yc
            val xCenter = dx * anchor.w + anchor.xc
            val h = exp(dh.coerceIn(-6f, 6f).toDouble()).toFloat() * anchor.h
            val w = exp(dw.coerceIn(-6f, 6f).toDouble()).toFloat() * anchor.w

            val left = (xCenter - w * 0.5f).coerceIn(0f, 1f)
            val top = (yCenter - h * 0.5f).coerceIn(0f, 1f)
            val right = (xCenter + w * 0.5f).coerceIn(0f, 1f)
            val bottom = (yCenter + h * 0.5f).coerceIn(0f, 1f)

            if ((right - left) < 0.05f || (bottom - top) < 0.05f) continue

            candidates.add(
                RecognizedObject(
                    label = formatSpokenLabel(label),
                    confidence = bestScore,
                    left = left,
                    top = top,
                    right = right,
                    bottom = bottom,
                    isHighRiskVehicleOrPerson = label in HIGH_PRIORITY_CLASSES
                )
            )
        }

        val results = nonMaxSuppression(candidates, iouThreshold = 0.45f, maxResults = 6)
        lastTopLabel = maxMobLabel
        lastTopScore = maxMobScore
        lastCount = results.size
        return results
    }

    private fun nonMaxSuppression(
        candidates: List<RecognizedObject>,
        iouThreshold: Float,
        maxResults: Int
    ): List<RecognizedObject> {
        if (candidates.isEmpty()) return emptyList()
        val sorted = candidates.sortedByDescending { it.confidence }
        val selected = ArrayList<RecognizedObject>(min(maxResults, sorted.size))

        for (cand in sorted) {
            var suppressed = false
            for (kept in selected) {
                if (computeIoU(cand, kept) > iouThreshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                selected.add(cand)
                if (selected.size >= maxResults) break
            }
        }
        return selected
    }

    private fun computeIoU(a: RecognizedObject, b: RecognizedObject): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = (interRight - interLeft).coerceAtLeast(0f)
        val interH = (interBottom - interTop).coerceAtLeast(0f)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        val union = (areaA + areaB - interArea).coerceAtLeast(1e-6f)
        return interArea / union
    }

    private fun formatSpokenLabel(raw: String): String = when (raw) {
        "fire hydrant" -> "fire hydrant"
        "stop sign" -> "sign post"
        "parking meter" -> "meter post"
        "traffic light" -> "pole"
        "potted plant" -> "potted plant"
        "dining table" -> "table"
        "couch" -> "sofa"
        else -> raw
    }

    private fun generateEfficientDetLite2Anchors(): List<Anchor> {
        val list = ArrayList<Anchor>(NUM_ANCHORS)
        val scales = floatArrayOf(1.0f, 1.259921f, 1.587401f)
        val ratios = floatArrayOf(1.0f, 2.0f, 0.5f)
        val grids = intArrayOf(56, 28, 14, 7, 4)

        for (grid in grids) {
            val step = 1.0f / grid
            val baseSize = 3.0f * step
            val offset = 0.5f * step
            for (gy in 0 until grid) {
                val yc = offset + gy * step
                for (gx in 0 until grid) {
                    val xc = offset + gx * step
                    for (sc in scales) {
                        for (ar in ratios) {
                            val sqrtAr = sqrt(ar.toDouble()).toFloat()
                            val w = baseSize * sc * sqrtAr
                            val h = baseSize * sc / sqrtAr
                            list.add(Anchor(xc = xc, yc = yc, w = w, h = h))
                        }
                    }
                }
            }
        }
        return list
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
                    Log.w(TAG, "Error releasing EfficientDet-Lite2 resources", t)
                } finally {
                    inputBuffers = emptyList()
                    outputBuffers = emptyList()
                    compiledModel = null
                }
            }.get(1500, TimeUnit.MILLISECONDS)
        } catch (t: Throwable) {
            Log.w(TAG, "EfficientDet executor close timeout", t)
        } finally {
            modelExecutor.shutdown()
        }
    }

    private fun summarizeError(t: Throwable): String {
        val msg = (t.cause?.message ?: t.message ?: t.javaClass.simpleName).trim()
        return msg.take(36)
    }

    private fun format2(value: Float): String = ((value * 100).toInt() / 100.0).toString()

    private companion object {
        const val MIN_LOGISTIC_PREFILTER = 0.18f

        val HIGH_PRIORITY_CLASSES = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck",
            "fire hydrant", "stop sign", "parking meter", "bench", "dog",
            "chair", "couch", "bed", "dining table", "toilet", "refrigerator"
        )

        val MOBILITY_OBSTACLE_CLASSES = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "dog", "cat", "backpack", "umbrella", "handbag", "suitcase",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet",
            "tv", "refrigerator", "vase"
        )

        val COCO_LABELS = listOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "???", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
            "???", "backpack", "umbrella", "???", "???", "handbag", "tie", "suitcase",
            "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "???", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "???", "dining table", "???", "???", "toilet", "???", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
            "sink", "refrigerator", "???", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush"
        )
    }
}
