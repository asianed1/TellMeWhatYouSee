package com.example.safety

import android.graphics.Bitmap
import androidx.core.graphics.scale
import kotlin.math.abs

data class ContourRegionTarget(
    val xStart: Int,
    val xEnd: Int,
    val yStart: Int,
    val yEnd: Int,
    val isGroundRecess: Boolean = false,
    val isStairsOrCliff: Boolean = false,
    val groundMaxY: Int = 220,
    val nearFootDepth: Float = 0.70f,
    val clipToBounds: Boolean = false
)

data class AnnotatedContourResult(
    val bitmap: Bitmap,
    val contourColorLabel: String,
    val contourPixelCount: Int
)

/**
 * Renders an exact 3-pixel adaptive silhouette contour around spotted depth hazards
 * on top of the 256x256 square snapshot analyzed by MiDaS.
 */
object DebugContourVisualizer {

    const val CONTOUR_GREEN: Int = 0xFF00FF66.toInt()
    const val CONTOUR_MAGENTA: Int = 0xFFFF2E93.toInt()

    fun renderAnnotatedSnapshot(
        sourceBitmap: Bitmap,
        depthGrid: FloatArray,
        gridSize: Int,
        targets: List<ContourRegionTarget>
    ): AnnotatedContourResult {
        val working = if (sourceBitmap.width == gridSize && sourceBitmap.height == gridSize) {
            sourceBitmap
        } else {
            sourceBitmap.scale(gridSize, gridSize)
        }

        val pixelCount = gridSize * gridSize
        val srcPixels = IntArray(pixelCount)
        working.getPixels(srcPixels, 0, gridSize, 0, 0, gridSize, gridSize)
        if (working !== sourceBitmap && !working.isRecycled) {
            working.recycle()
        }

        if (targets.isEmpty() || depthGrid.size < pixelCount) {
            val cleanCopy = Bitmap.createBitmap(srcPixels, gridSize, gridSize, Bitmap.Config.ARGB_8888)
            return AnnotatedContourResult(
                bitmap = cleanCopy,
                contourColorLabel = "None (SAFE)",
                contourPixelCount = 0
            )
        }

        val combinedMask = BooleanArray(pixelCount)
        for (target in targets) {
            if (target.isGroundRecess) {
                markGroundRecessMask(depthGrid, gridSize, target, combinedMask)
            } else {
                markProtrudingSilhouetteMask(depthGrid, gridSize, target, combinedMask)
            }
        }

        // Smooth single-pixel pinholes inside the silhouette
        val smoothedMask = fillTinyHoles(combinedMask, gridSize)

        // Extract 1px boundary, then dilate by 1px radius -> exact 3px silhouette contour
        val edge1Px = extract1PxBoundary(smoothedMask, gridSize)
        val contour3Px = dilateRadius1(edge1Px, gridSize)
        val outerHalo1Px = dilateRadius1(contour3Px, gridSize)

        val (contourColor, colorLabel, contourCount) = pickAdaptiveContourColor(
            srcPixels = srcPixels,
            contourMask = contour3Px,
            haloMask = outerHalo1Px
        )

        val outPixels = srcPixels.copyOf()
        for (i in 0 until pixelCount) {
            if (contour3Px[i]) {
                outPixels[i] = contourColor
            } else if (outerHalo1Px[i]) {
                // Darken 1px outer rim for sharp separation against bright glare/white walls
                val px = outPixels[i]
                val r = ((px shr 16) and 0xFF) shr 2
                val g = ((px shr 8) and 0xFF) shr 2
                val b = (px and 0xFF) shr 2
                outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val annotated = Bitmap.createBitmap(outPixels, gridSize, gridSize, Bitmap.Config.ARGB_8888)
        return AnnotatedContourResult(
            bitmap = annotated,
            contourColorLabel = if (contourCount > 0) colorLabel else "None",
            contourPixelCount = contourCount
        )
    }

    private fun markProtrudingSilhouetteMask(
        grid: FloatArray,
        size: Int,
        target: ContourRegionTarget,
        outMask: BooleanArray
    ) {
        val x0 = target.xStart.coerceIn(2, size - 3)
        val x1 = target.xEnd.coerceIn(x0 + 1, size - 2)
        val y0 = target.yStart.coerceIn(2, size - 3)
        val y1 = target.yEnd.coerceIn(y0 + 1, size - 2)

        val samples = mutableListOf<Float>()
        for (y in y0 until y1 step 2) {
            val row = y * size
            for (x in x0 until x1 step 2) {
                samples.add(grid[row + x])
            }
        }
        if (samples.isEmpty()) return
        samples.sort()
        val p80 = samples[(samples.size * 0.80f).toInt().coerceIn(0, samples.lastIndex)]
        val p50 = samples[(samples.size * 0.50f).toInt().coerceIn(0, samples.lastIndex)]
        val seedThreshold = if (target.clipToBounds) {
            maxOf(0.20f, minOf(p80 - 0.14f, p50 - 0.04f)).coerceAtMost(0.75f)
        } else {
            maxOf(0.38f, minOf(p80 - 0.13f, p50 + 0.02f)).coerceAtMost(0.75f)
        }
        val growFloor = if (target.clipToBounds) {
            (seedThreshold - 0.06f).coerceAtLeast(0.18f)
        } else {
            (seedThreshold - 0.06f).coerceAtLeast(0.35f)
        }
        val maxYBound = if (target.clipToBounds) {
            (y1 + 6).coerceIn(y1, size - 3)
        } else {
            target.groundMaxY.coerceIn(y1, size - 3)
        }
        val minXBound = if (target.clipToBounds) (x0 - 6).coerceAtLeast(2) else 2
        val maxXBound = if (target.clipToBounds) (x1 + 6).coerceAtMost(size - 3) else size - 3
        val minYBound = if (target.clipToBounds) (y0 - 6).coerceAtLeast(2) else 2

        val visited = BooleanArray(size * size)
        val queue = IntArray(size * size)
        var head = 0
        var tail = 0

        for (y in y0 until y1) {
            val row = y * size
            for (x in x0 until x1) {
                val idx = row + x
                if (grid[idx] >= seedThreshold && !visited[idx]) {
                    visited[idx] = true
                    outMask[idx] = true
                    queue[tail++] = idx
                }
            }
        }

        // If a detected object has uniformly compressed depth (e.g. flash glare), outline its tight box
        if (tail < 20 && target.clipToBounds) {
            for (y in y0 until y1) {
                val row = y * size
                for (x in x0 until x1) {
                    outMask[row + x] = true
                }
            }
            return
        }

        // Bounded flood-fill follows the full silhouette without bleeding into unrelated glare or floor
        while (head < tail) {
            val idx = queue[head++]
            val cx = idx % size
            val cy = idx / size

            val neighbors = intArrayOf(
                if (cx > minXBound) idx - 1 else -1,
                if (cx < maxXBound) idx + 1 else -1,
                if (cy > minYBound) idx - size else -1,
                if (cy < maxYBound) idx + size else -1
            )
            for (nIdx in neighbors) {
                if (nIdx < 0 || visited[nIdx]) continue
                val nd = grid[nIdx]
                if (nd >= growFloor && abs(nd - p80) <= 0.22f) {
                    visited[nIdx] = true
                    outMask[nIdx] = true
                    queue[tail++] = nIdx
                }
            }
        }
    }

    private fun markGroundRecessMask(
        grid: FloatArray,
        size: Int,
        target: ContourRegionTarget,
        outMask: BooleanArray
    ) {
        val x0 = target.xStart.coerceIn(2, size - 3)
        val x1 = target.xEnd.coerceIn(x0 + 1, size - 2)
        val y0 = target.yStart.coerceIn(2, size - 3)
        val y1 = target.yEnd.coerceIn(y0 + 1, size - 2)

        if (target.isStairsOrCliff) {
            val cutoff = (target.nearFootDepth - 0.24f).coerceIn(0.20f, 0.60f)
            for (y in y0 until y1) {
                val row = y * size
                for (x in x0 until x1) {
                    if (grid[row + x] < cutoff) {
                        outMask[row + x] = true
                    }
                }
            }
            return
        }

        // Pothole / ground cavity recess relative to each row's pavement baseline
        val rowSamples = FloatArray(size)
        for (y in y0 until y1) {
            var count = 0
            var sx = 24
            while (sx < size - 24 && count < rowSamples.size) {
                rowSamples[count++] = grid[y * size + sx]
                sx += 4
            }
            if (count == 0) continue
            rowSamples.sort(0, count)
            val rimDepth = rowSamples[(count * 0.55f).toInt().coerceIn(0, count - 1)]
            if (rimDepth < 0.35f) continue

            val row = y * size
            for (x in x0 until x1) {
                if (rimDepth - grid[row + x] > 0.21f) {
                    outMask[row + x] = true
                }
            }
        }
    }

    private fun fillTinyHoles(mask: BooleanArray, size: Int): BooleanArray {
        val out = mask.copyOf()
        for (y in 2 until size - 2) {
            val row = y * size
            for (x in 2 until size - 2) {
                val idx = row + x
                if (mask[idx]) continue
                var neighbors = 0
                for (dy in -1..1) {
                    val nRow = (y + dy) * size
                    for (dx in -1..1) {
                        if (mask[nRow + x + dx]) neighbors++
                    }
                }
                if (neighbors >= 5) {
                    out[idx] = true
                }
            }
        }
        return out
    }

    private fun extract1PxBoundary(mask: BooleanArray, size: Int): BooleanArray {
        val edge = BooleanArray(mask.size)
        for (y in 2 until size - 2) {
            val row = y * size
            for (x in 2 until size - 2) {
                val idx = row + x
                if (!mask[idx]) continue
                if (!mask[idx - 1] || !mask[idx + 1] || !mask[idx - size] || !mask[idx + size]) {
                    edge[idx] = true
                }
            }
        }
        return edge
    }

    private fun dilateRadius1(src: BooleanArray, size: Int): BooleanArray {
        val out = BooleanArray(src.size)
        for (y in 1 until size - 1) {
            val row = y * size
            for (x in 1 until size - 1) {
                if (!src[row + x]) continue
                for (dy in -1..1) {
                    val oRow = (y + dy) * size
                    for (dx in -1..1) {
                        out[oRow + x + dx] = true
                    }
                }
            }
        }
        return out
    }

    private fun pickAdaptiveContourColor(
        srcPixels: IntArray,
        contourMask: BooleanArray,
        haloMask: BooleanArray
    ): Triple<Int, String, Int> {
        var greenBgSamples = 0
        var bgSamples = 0
        var contourCount = 0

        for (i in contourMask.indices) {
            if (contourMask[i]) {
                contourCount++
            } else if (haloMask[i]) {
                val px = srcPixels[i]
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                bgSamples++
                if (g - r > 22 && g - b > 22 && g > 65) {
                    greenBgSamples++
                }
            }
        }

        val greenRatio = if (bgSamples > 0) greenBgSamples.toFloat() / bgSamples else 0f
        return if (greenRatio >= 0.28f) {
            Triple(CONTOUR_MAGENTA, "Magenta (green bg)", contourCount)
        } else {
            Triple(CONTOUR_GREEN, "Green", contourCount)
        }
    }
}
