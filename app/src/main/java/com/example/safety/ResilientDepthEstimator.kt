package com.example.safety

import android.content.Context
import android.graphics.Bitmap

/**
 * Automatic failover DepthEstimator:
 * Uses Depth Anything V2 Small as the primary depth model for sharp structural/stair contours,
 * and lazily falls back to MiDaS v2.1 Small ONLY if Depth Anything V2 fails on the host device.
 */
class ResilientDepthEstimator(
    private val context: Context
) : DepthEstimator {

    private val primary: DepthEstimator by lazy { DepthAnythingV2Estimator(context) }
    private var fallback: MiDaSDepthEstimator? = null
    private var usingFallback: Boolean = false

    override fun warmUp(): Boolean {
        if (primary.warmUp()) {
            usingFallback = false
            return true
        }
        val fb = fallback ?: MiDaSDepthEstimator(context).also { fallback = it }
        if (fb.warmUp()) {
            usingFallback = true
            return true
        }
        return false
    }

    override fun estimateDepthMap(bitmap: Bitmap): DepthMapResult? {
        if (!usingFallback) {
            val primaryResult = primary.estimateDepthMap(bitmap)
            if (primaryResult != null && primaryResult.rawRange > 1e-5f) {
                return primaryResult
            }
            usingFallback = true
        }
        val fb = fallback ?: MiDaSDepthEstimator(context).also { fallback = it }
        return fb.estimateDepthMap(bitmap)
    }

    override fun diagnosticStatus(): String {
        val pStatus = primary.diagnosticStatus()
        if (!usingFallback) return pStatus
        val fbStatus = fallback?.diagnosticStatus() ?: "MiDaS idle"
        return "$fbStatus [$pStatus]"
    }

    override fun close() {
        primary.close()
        fallback?.close()
    }
}
