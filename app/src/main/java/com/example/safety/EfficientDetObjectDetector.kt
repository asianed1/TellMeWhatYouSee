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
import java.io.Closeable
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
}

/**
 * 100% On-Device Object Detector backed by MediaPipe EfficientDet-Lite2 (INT8) on LiteRT.
 * Decodes all 37,629 FPN anchors cleanly on-device without external MediaPipe native .so libs,
 * filtering to mobility-relevant obstacle classes and applying Non-Maximum Suppression.
 */
class EfficientDetObjectDetector(
    private val context: Context
) : ObjectDetector {

    private data class Anchor(val xc: Float, val yc: Float, val w: Float, val h: Float)

    private val lock = Any()
    private var compiledModel: CompiledModel? = null
    private var inputBuffers: List<TensorBuffer> = emptyList()
    private var outputBuffers: List<TensorBuffer> = emptyList()
    private var initializationFailed: Boolean = false
    private var labels: List<String> = emptyList()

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
        synchronized(lock) {
            return ensureInitialized()
        }
    }

    private fun ensureInitialized(): Boolean {
        if (compiledModel != null) return true
        if (initializationFailed) return false

        return try {
            labels = context.assets.open(LABELS_ASSET_NAME).bufferedReader().use { it.readLines() }
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = threads)
            }
            val model = CompiledModel.create(context.assets, MODEL_ASSET_NAME, options)
            compiledModel = model
            inputBuffers = model.createInputBuffers()
            outputBuffers = model.createOutputBuffers()
            // Touch anchors once during warmup so first scan has zero setup lag
            anchors.size
            Log.i(TAG, "EfficientDet-Lite2 INT8 initialized on CPU ($threads threads)")
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize EfficientDet-Lite2 LiteRT model", t)
            initializationFailed = true
            false
        }
    }

    override fun detect(bitmap: Bitmap): List<RecognizedObject> {
        synchronized(lock) {
            if (!ensureInitialized()) return emptyList()
            val model = compiledModel ?: return emptyList()
            if (inputBuffers.isEmpty() || outputBuffers.size < 2) return emptyList()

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
                model.run(inputBuffers, outputBuffers)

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
                    Log.w(TAG, "Unexpected output tensor sizes: ${out0.size}, ${out1.size}")
                    return emptyList()
                }

                decodeAndFilter(scores, boxes)
            } catch (t: Throwable) {
                Log.e(TAG, "EfficientDet-Lite2 inference failed", t)
                emptyList()
            }
        }
    }

    private fun decodeAndFilter(scores: FloatArray, rawBoxes: FloatArray): List<RecognizedObject> {
        val candidates = ArrayList<RecognizedObject>(16)

        for (i in 0 until NUM_ANCHORS) {
            val scoreBase = i * NUM_CLASSES
            var bestClass = -1
            var bestScore = MIN_SCORE_THRESHOLD

            for (c in 0 until NUM_CLASSES) {
                val s = scores[scoreBase + c]
                if (s > bestScore) {
                    val rawLabel = labels.getOrNull(c) ?: continue
                    if (rawLabel == "???" || rawLabel !in MOBILITY_OBSTACLE_CLASSES) continue
                    bestScore = s
                    bestClass = c
                }
            }
            if (bestClass < 0) continue

            val label = labels[bestClass]
            val requiredThreshold = if (label in HIGH_PRIORITY_CLASSES) 0.36f else 0.44f
            if (bestScore < requiredThreshold) continue

            val boxBase = i * 4
            val anchor = anchors[i]
            val dy = rawBoxes[boxBase]
            val dx = rawBoxes[boxBase + 1]
            val dh = rawBoxes[boxBase + 2].coerceIn(-6f, 6f)
            val dw = rawBoxes[boxBase + 3].coerceIn(-6f, 6f)

            val yCenter = dy * anchor.h + anchor.yc
            val xCenter = dx * anchor.w + anchor.xc
            val h = exp(dh.toDouble()).toFloat() * anchor.h
            val w = exp(dw.toDouble()).toFloat() * anchor.w

            val left = (xCenter - w * 0.5f).coerceIn(0f, 1f)
            val top = (yCenter - h * 0.5f).coerceIn(0f, 1f)
            val right = (xCenter + w * 0.5f).coerceIn(0f, 1f)
            val bottom = (yCenter + h * 0.5f).coerceIn(0f, 1f)

            if ((right - left) < 0.04f || (bottom - top) < 0.04f) continue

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

        return nonMaxSuppression(candidates, iouThreshold = 0.45f, maxResults = 6)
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
        else -> raw
    }

    private fun generateEfficientDetLite2Anchors(): List<Anchor> {
        val list = ArrayList<Anchor>(NUM_ANCHORS)
        val scales = floatArrayOf(1.0f, 1.259921f, 1.587401f) // 2^0, 2^(1/3), 2^(2/3)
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
        synchronized(lock) {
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
        }
    }

    private companion object {
        const val MIN_SCORE_THRESHOLD = 0.36f

        val HIGH_PRIORITY_CLASSES = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck",
            "fire hydrant", "stop sign", "parking meter", "bench", "dog"
        )

        val MOBILITY_OBSTACLE_CLASSES = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "dog", "cat", "backpack", "umbrella", "handbag", "suitcase",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet",
            "tv", "refrigerator", "vase"
        )
    }
}
