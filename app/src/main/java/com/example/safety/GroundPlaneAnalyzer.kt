package com.example.safety

import android.graphics.Bitmap
import androidx.core.graphics.get
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin geometric analyzers for:
 * 1) Deterministic RANSAC 3D floor-plane fitting (`d ≈ a*x + b*y + c`)
 * 2) 2D Connected-component ground recess & protrusion clustering (filtering narrow side-shadows)
 * 3) Upper-corner flash-glare / haze suppression
 */
object GroundPlaneAnalyzer {

    data class FloorPlane(
        val a: Float,
        val b: Float,
        val c: Float,
        val inlierRatio: Float,
        val isReliable: Boolean
    ) {
        fun depthAt(x: Int, y: Int): Float = (a * x + b * y + c).coerceIn(0f, 1.2f)
    }

    data class ConnectedCluster(
        val minX: Int,
        val maxX: Int,
        val minY: Int,
        val maxY: Int,
        val cellCount: Int,
        val meanResidual: Float,
        val maxResidual: Float,
        val nearCellCount: Int
    ) {
        val widthPx: Int get() = (maxX - minX + 1)
        val heightPx: Int get() = (maxY - minY + 1)
        val centerX: Int get() = (minX + maxX) / 2
    }

    data class GlareProfile(
        val leftCornerGlare: Boolean,
        val rightCornerGlare: Boolean,
        val topBandGlare: Boolean
    ) {
        val anyUpperGlare: Boolean get() = leftCornerGlare || rightCornerGlare || topBandGlare
    }

    /**
     * Fits a deterministic planar walking-surface model `d(x, y) = a*x + b*y + c` over lower-frame samples.
     * Requiring `b >= 0` reflects real ground geometry (closer at bottom = larger y).
     */
    fun fitFloorPlane(
        grid: FloatArray,
        size: Int,
        yStart: Int,
        yEnd: Int
    ): FloorPlane {
        val ys = intArrayOf(
            yStart.coerceIn(0, size - 1),
            ((yStart * 2 + yEnd) / 3).coerceIn(0, size - 1),
            ((yStart + yEnd * 2) / 3).coerceIn(0, size - 1),
            (yEnd - 4).coerceIn(0, size - 1)
        )
        val xs = intArrayOf(32, 76, 128, 180, 224)

        val sampleX = ArrayList<Int>(160)
        val sampleY = ArrayList<Int>(160)
        val sampleD = ArrayList<Float>(160)

        var y = yStart.coerceIn(0, size - 1)
        while (y < yEnd.coerceAtMost(size)) {
            val row = y * size
            var x = 24
            while (x < size - 24) {
                sampleX.add(x)
                sampleY.add(y)
                sampleD.add(grid[row + x])
                x += 12
            }
            y += 6
        }

        if (sampleD.size < 12) {
            return FloorPlane(0f, 0f, 0.5f, 0f, isReliable = false)
        }

        var bestInliers = -1
        var bestErrorSum = Float.MAX_VALUE
        var bestA = 0f
        var bestB = 0f
        var bestC = 0.5f

        val pLeft = xs[0] to ys[1]
        val pMidTop = xs[2] to ys[0]
        val pRight = xs[4] to ys[1]
        val pLeftLow = xs[1] to ys[3]
        val pMidLow = xs[2] to ys[3]
        val pRightLow = xs[3] to ys[3]

        val triplets = arrayOf(
            Triple(pLeft, pRight, pMidLow),
            Triple(pLeftLow, pRightLow, pMidTop),
            Triple(pLeft, pMidTop, pRightLow),
            Triple(pRight, pMidTop, pLeftLow),
            Triple(xs[1] to ys[2], xs[3] to ys[2], xs[2] to ys[0]),
            Triple(xs[0] to ys[2], xs[4] to ys[2], xs[2] to ys[3]),
            Triple(xs[1] to ys[1], xs[3] to ys[1], xs[2] to ys[3]),
            Triple(xs[0] to ys[0], xs[4] to ys[0], xs[2] to ys[2])
        )

        for ((p1, p2, p3) in triplets) {
            val plane = solvePlane3Points(
                p1.first.toFloat(), p1.second.toFloat(), grid[p1.second * size + p1.first],
                p2.first.toFloat(), p2.second.toFloat(), grid[p2.second * size + p2.first],
                p3.first.toFloat(), p3.second.toFloat(), grid[p3.second * size + p3.first]
            ) ?: continue

            // Real floor plane slopes gently toward user (`b >= -0.0005f`) and minimal lateral tilt
            if (plane.first !in -0.003f..0.003f || plane.second < -0.0005f || plane.second > 0.015f) continue

            var inliers = 0
            var errSum = 0f
            for (i in sampleD.indices) {
                val pred = plane.first * sampleX[i] + plane.second * sampleY[i] + plane.third
                val err = abs(sampleD[i] - pred)
                if (err <= 0.085f) {
                    inliers++
                    errSum += err
                }
            }
            if (inliers > bestInliers || (inliers == bestInliers && errSum < bestErrorSum)) {
                bestInliers = inliers
                bestErrorSum = errSum
                bestA = plane.first
                bestB = plane.second
                bestC = plane.third
            }
        }

        // Fallback robust slope estimate across side strips if deterministic triplets found few inliers
        if (bestInliers < sampleD.size * 0.35f) {
            val topY = ys[0]
            val botY = ys[3]
            val dTop = rowPercentileMedian(grid, size, 24, 232, topY)
            val dBot = rowPercentileMedian(grid, size, 24, 232, botY)
            val dy = (botY - topY).coerceAtLeast(1).toFloat()
            val slope = ((dBot - dTop) / dy).coerceIn(0f, 0.012f)
            val intercept = dTop - slope * topY
            var inliers = 0
            for (i in sampleD.indices) {
                val pred = slope * sampleY[i] + intercept
                if (abs(sampleD[i] - pred) <= 0.09f) inliers++
            }
            val ratio = inliers.toFloat() / sampleD.size
            return FloorPlane(0f, slope, intercept, ratio, isReliable = ratio >= 0.42f)
        }

        val ratio = bestInliers.toFloat() / sampleD.size
        return FloorPlane(bestA, bestB, bestC, ratio, isReliable = ratio >= 0.42f)
    }

    /**
     * Clusters 2D ground depressions below the fitted floor plane (`d_plane - d > recessThreshold`)
     * while rejecting narrow vertical side-shadow slivers next to posts or walls.
     */
    fun findGroundRecessClusters(
        grid: FloatArray,
        size: Int,
        plane: FloorPlane,
        xStart: Int,
        xEnd: Int,
        yStart: Int,
        yEnd: Int,
        midSplitY: Int,
        recessThreshold: Float = 0.22f
    ): List<ConnectedCluster> {
        val step = 3
        val gw = ((xEnd - xStart) + step - 1) / step
        val gh = ((yEnd - yStart) + step - 1) / step
        if (gw <= 0 || gh <= 0) return emptyList()

        val active = BooleanArray(gw * gh)
        val residuals = FloatArray(gw * gh)

        for (gy in 0 until gh) {
            val y = (yStart + gy * step).coerceAtMost(size - 1)
            val row = y * size
            for (gx in 0 until gw) {
                val x = (xStart + gx * step).coerceAtMost(size - 1)
                val base = plane.depthAt(x, y)
                if (base < 0.34f) continue
                val res = base - grid[row + x]
                if (res > recessThreshold) {
                    val idx = gy * gw + gx
                    active[idx] = true
                    residuals[idx] = res
                }
            }
        }

        val rawClusters = extractConnectedClusters(active, residuals, gw, gh, xStart, yStart, step, midSplitY)
        return rawClusters.filter { c ->
            val isNarrowVerticalShadow = c.widthPx < 18 || (c.heightPx > c.widthPx * 2.5f && c.widthPx < 26)
            !isNarrowVerticalShadow && c.cellCount >= 8 && c.maxResidual >= 0.23f
        }
    }

    /**
     * Clusters protruding vertical/ground objects rising significantly closer than the fitted floor plane
     * (`d - d_plane > protrusionThreshold`). Catches concrete posts/bollards even at downward Ground pitch.
     */
    fun findFloorProtrusionClusters(
        grid: FloatArray,
        size: Int,
        plane: FloorPlane,
        xStart: Int,
        xEnd: Int,
        yStart: Int,
        yEnd: Int,
        midSplitY: Int,
        protrusionThreshold: Float = 0.17f
    ): List<ConnectedCluster> {
        val step = 3
        val gw = ((xEnd - xStart) + step - 1) / step
        val gh = ((yEnd - yStart) + step - 1) / step
        if (gw <= 0 || gh <= 0) return emptyList()

        val active = BooleanArray(gw * gh)
        val residuals = FloatArray(gw * gh)

        for (gy in 0 until gh) {
            val y = (yStart + gy * step).coerceAtMost(size - 1)
            val row = y * size
            for (gx in 0 until gw) {
                val x = (xStart + gx * step).coerceAtMost(size - 1)
                val base = plane.depthAt(x, y)
                val d = grid[row + x]
                val res = d - base
                if (res > protrusionThreshold && d > 0.44f) {
                    val idx = gy * gw + gx
                    active[idx] = true
                    residuals[idx] = res
                }
            }
        }

        return extractConnectedClusters(active, residuals, gw, gh, xStart, yStart, step, midSplitY)
            .filter { it.cellCount >= 10 && it.widthPx >= 12 && it.heightPx >= 15 }
    }

    /**
     * Detects washed-out flash glare / lens fog in upper image corners (like flash backscatter near a phone case).
     * Bright milky haze (high luminance + flat contrast) confuses monocular depth models into fake near peaks.
     */
    fun analyzeUpperCornerGlare(bitmap: Bitmap?): GlareProfile {
        if (bitmap == null || bitmap.width < 32 || bitmap.height < 32) {
            return GlareProfile(false, false, false)
        }
        val w = bitmap.width
        val h = bitmap.height
        val side = min(w, h)
        val ox = (w - side) / 2
        val oy = (h - side) / 2

        val leftGlare = isRegionMilkyGlare(bitmap, ox, oy, ox + (side * 0.36f).toInt(), oy + (side * 0.36f).toInt())
        val rightGlare = isRegionMilkyGlare(bitmap, ox + (side * 0.64f).toInt(), oy, ox + side, oy + (side * 0.36f).toInt())
        val topGlare = isRegionMilkyGlare(bitmap, ox + (side * 0.20f).toInt(), oy, ox + (side * 0.80f).toInt(), oy + (side * 0.24f).toInt())

        return GlareProfile(
            leftCornerGlare = leftGlare,
            rightCornerGlare = rightGlare,
            topBandGlare = topGlare
        )
    }

    private fun isRegionMilkyGlare(bitmap: Bitmap, x0: Int, y0: Int, x1: Int, y1: Int): Boolean {
        val sx0 = x0.coerceIn(0, bitmap.width - 2)
        val sx1 = x1.coerceIn(sx0 + 1, bitmap.width - 1)
        val sy0 = y0.coerceIn(0, bitmap.height - 2)
        val sy1 = y1.coerceIn(sy0 + 1, bitmap.height - 1)
        val step = max(2, (sx1 - sx0) / 14)

        var brightLowContrast = 0
        var total = 0
        var y = sy0
        while (y < sy1) {
            var x = sx0
            while (x < sx1) {
                val p = bitmap[x, y]
                val pr = bitmap[(x + 2).coerceAtMost(bitmap.width - 1), y]
                val lum = luminance(p)
                val diff = abs(lum - luminance(pr))
                total++
                if (lum >= 205 && diff <= 10) {
                    brightLowContrast++
                }
                x += step
            }
            y += step
        }
        if (total < 12) return false
        return (brightLowContrast.toFloat() / total) >= 0.45f
    }

    private fun luminance(px: Int): Int {
        val r = (px shr 16) and 0xFF
        val g = (px shr 8) and 0xFF
        val b = px and 0xFF
        return (0.299 * r + 0.587 * g + 0.114 * b).toInt()
    }

    private fun extractConnectedClusters(
        active: BooleanArray,
        residuals: FloatArray,
        gw: Int,
        gh: Int,
        xStart: Int,
        yStart: Int,
        step: Int,
        midSplitY: Int
    ): List<ConnectedCluster> {
        val visited = BooleanArray(gw * gh)
        val queue = IntArray(gw * gh)
        val clusters = mutableListOf<ConnectedCluster>()

        for (i in active.indices) {
            if (!active[i] || visited[i]) continue
            var head = 0
            var tail = 0
            visited[i] = true
            queue[tail++] = i

            var minX = Int.MAX_VALUE
            var maxX = Int.MIN_VALUE
            var minY = Int.MAX_VALUE
            var maxY = Int.MIN_VALUE
            var count = 0
            var sumRes = 0f
            var maxRes = 0f
            var nearCount = 0

            while (head < tail) {
                val idx = queue[head++]
                val gx = idx % gw
                val gy = idx / gw
                val px = xStart + gx * step
                val py = yStart + gy * step

                if (px < minX) minX = px
                if (px > maxX) maxX = px
                if (py < minY) minY = py
                if (py > maxY) maxY = py
                if (py >= midSplitY) nearCount++

                val res = residuals[idx]
                sumRes += res
                if (res > maxRes) maxRes = res
                count++

                val neighbors = intArrayOf(
                    if (gx > 0) idx - 1 else -1,
                    if (gx < gw - 1) idx + 1 else -1,
                    if (gy > 0) idx - gw else -1,
                    if (gy < gh - 1) idx + gw else -1
                )
                for (n in neighbors) {
                    if (n >= 0 && active[n] && !visited[n]) {
                        visited[n] = true
                        queue[tail++] = n
                    }
                }
            }

            clusters.add(
                ConnectedCluster(
                    minX = minX,
                    maxX = maxX,
                    minY = minY,
                    maxY = maxY,
                    cellCount = count,
                    meanResidual = sumRes / count.coerceAtLeast(1),
                    maxResidual = maxRes,
                    nearCellCount = nearCount
                )
            )
        }
        return clusters
    }

    private fun solvePlane3Points(
        x1: Float, y1: Float, z1: Float,
        x2: Float, y2: Float, z2: Float,
        x3: Float, y3: Float, z3: Float
    ): Triple<Float, Float, Float>? {
        val det = x1 * (y2 - y3) - y1 * (x2 - x3) + (x2 * y3 - x3 * y2)
        if (abs(det) < 1e-3f) return null
        val a = (z1 * (y2 - y3) - y1 * (z2 - z3) + (z2 * y3 - z3 * y2)) / det
        val b = (x1 * (z2 - z3) - z1 * (x2 - x3) + (x2 * z3 - x3 * z2)) / det
        val c = (x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) + z1 * (x2 * y3 - x3 * y2)) / det
        return Triple(a, b, c)
    }

    private fun rowPercentileMedian(grid: FloatArray, size: Int, x0: Int, x1: Int, y: Int): Float {
        val samples = FloatArray(((x1 - x0) + 7) / 8)
        val row = y * size
        var n = 0
        var x = x0
        while (x < x1 && n < samples.size) {
            samples[n++] = grid[row + x]
            x += 8
        }
        if (n == 0) return 0.5f
        samples.sort(0, n)
        return samples[n / 2]
    }
}
