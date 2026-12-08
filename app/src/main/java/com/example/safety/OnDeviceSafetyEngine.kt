package com.example.safety

import android.graphics.Bitmap
import androidx.core.graphics.get
import androidx.core.graphics.scale
import com.example.model.CameraAimZone
import com.example.model.DetectedObstacle
import com.example.model.HazardAssessment
import com.example.model.HazardSeverity
import kotlin.math.abs

/**
 * 100% Self-Contained On-Device Safety Engine.
 * Runs exclusively on local phone hardware using LiteRT monocular depth estimation (Depth Anything V2),
 * EfficientDet-Lite2 object detection, and 3D RANSAC floor-plane + elevation-zone analysis.
 *
 * Speaks recognized obstacle nouns (e.g., Car, Person, Chair) when confidently detected, or falls
 * back to 4 actionable elevation tiers without noun guessing:
 * - Ground hazard (or high-confidence downward stairs)
 * - Knee hazard
 * - Eye-level hazard
 * - Overhead hazard
 */
class OnDeviceSafetyEngine(
    private val depthEstimator: DepthEstimator? = null,
    private val objectDetector: ObjectDetector? = null
) {

    private enum class Lane(val label: String, val xStart: Int, val xEnd: Int) {
        LEFT("slightly left", 16, 88),
        AHEAD("ahead", 88, 168),
        RIGHT("slightly right", 168, 240)
    }

    private enum class ElevationTier(val spokenLabel: String, val elevationText: String, val rank: Int) {
        OVERHEAD("overhead hazard", "Overhead level", 4),
        EYE_LEVEL("eye-level hazard", "Eye level", 3),
        KNEE("knee hazard", "Knee level", 2),
        GROUND("ground hazard", "Ground level", 1)
    }

    data class DebugAnalysisOutput(
        val assessment: HazardAssessment,
        val annotatedSnapshot: Bitmap?,
        val debugSummary: String
    )

    private data class ZoneDetection(
        val tier: ElevationTier,
        val lane: Lane,
        val isNear: Boolean,
        val isDownwardStairs: Boolean = false,
        val score: Float,
        val contourTarget: ContourRegionTarget? = null,
        val objectLabel: String? = null,
        val objectConfidence: Float = 0f
    )

    /**
     * Evaluates a camera snapshot completely on-device according to the user's aim intent and pitch.
     */
    fun analyzeFrame(
        bitmap: Bitmap,
        aimZone: CameraAimZone = CameraAimZone.FORWARD_PATH,
        pitchDegrees: Float = 0f
    ): HazardAssessment {
        return analyzeFrameWithDebug(
            bitmap = bitmap,
            aimZone = aimZone,
            pitchDegrees = pitchDegrees,
            renderDebugSnapshot = false
        ).assessment
    }

    /**
     * Evaluates a snapshot and optionally renders a 3px adaptive silhouette contour onto the
     * 256x256 square-cropped image analyzed by Depth Anything V2 + EfficientDet-Lite2.
     */
    fun analyzeFrameWithDebug(
        bitmap: Bitmap,
        aimZone: CameraAimZone = CameraAimZone.FORWARD_PATH,
        pitchDegrees: Float = 0f,
        renderDebugSnapshot: Boolean = false
    ): DebugAnalysisOutput {
        val depthResult = depthEstimator?.estimateDepthMap(bitmap)
        val detectedObjects = objectDetector?.detect(bitmap).orEmpty()

        if (depthResult != null && depthResult.depthGrid.size >= depthResult.size * depthResult.size) {
            return analyzeDepthMapInternal(
                depthResult = depthResult,
                bitmap = bitmap,
                aimZone = aimZone,
                pitchDegrees = pitchDegrees,
                renderDebugSnapshot = renderDebugSnapshot,
                detectedObjects = detectedObjects
            )
        }

        // Fallback if native LiteRT depth estimator is unavailable
        val fallback = if (detectedObjects.isNotEmpty()) {
            buildObjectOnlyFallback(detectedObjects)
        } else {
            analyzeFallbackWithoutDepth(bitmap, aimZone)
        }

        val fallbackDebugBitmap = if (renderDebugSnapshot) {
            val side = minOf(bitmap.width, bitmap.height)
            val cropX = (bitmap.width - side) / 2
            val cropY = (bitmap.height - side) / 2
            val cropped = Bitmap.createBitmap(bitmap, cropX, cropY, side, side)
            val scaled = cropped.scale(256, 256)
            if (cropped !== scaled && !cropped.isRecycled) cropped.recycle()
            scaled
        } else null

        val detNote = detectedObjects.firstOrNull()?.let { "Det ${it.label}(${format2(it.confidence)})" } ?: "Fallback"
        return DebugAnalysisOutput(
            assessment = fallback,
            annotatedSnapshot = fallbackDebugBitmap,
            debugSummary = "Pitch ${pitchDegrees.toInt()}° | $detNote (no depth map)"
        )
    }

    /**
     * Core spatial hazard analyzer operating on a normalized [0f..1f] inverse-depth grid
     * (1.0f = closest to camera, 0.0f = farthest from camera).
     */
    fun analyzeDepthMap(
        depthResult: DepthMapResult,
        bitmap: Bitmap? = null,
        aimZone: CameraAimZone = CameraAimZone.FORWARD_PATH,
        pitchDegrees: Float = 0f,
        detectedObjects: List<RecognizedObject> = emptyList()
    ): HazardAssessment {
        return analyzeDepthMapInternal(
            depthResult = depthResult,
            bitmap = bitmap,
            aimZone = aimZone,
            pitchDegrees = pitchDegrees,
            renderDebugSnapshot = false,
            detectedObjects = detectedObjects
        ).assessment
    }

    private fun analyzeDepthMapInternal(
        depthResult: DepthMapResult,
        bitmap: Bitmap?,
        aimZone: CameraAimZone,
        pitchDegrees: Float,
        renderDebugSnapshot: Boolean,
        detectedObjects: List<RecognizedObject>
    ): DebugAnalysisOutput {
        val grid = depthResult.depthGrid
        val size = depthResult.size
        val glareProfile = GroundPlaneAnalyzer.analyzeUpperCornerGlare(bitmap ?: depthResult.croppedInputBitmap)

        // Featureless / covered lens guard: flat uniform depth has near-zero dynamic range
        if (depthResult.rawRange in 0.0001f..0.04f && detectedObjects.isEmpty()) {
            val summary = "Pitch ${pitchDegrees.toInt()}° | Flat depth (${format2(depthResult.rawRange)}) | SAFE"
            val annotated = if (renderDebugSnapshot && depthResult.croppedInputBitmap != null) {
                DebugContourVisualizer.renderAnnotatedSnapshot(
                    sourceBitmap = depthResult.croppedInputBitmap,
                    depthGrid = grid,
                    gridSize = size,
                    targets = emptyList()
                ).bitmap
            } else null
            return DebugAnalysisOutput(
                assessment = HazardAssessment.clearSafe(isOffline = true).copy(debugMetricsSummary = summary),
                annotatedSnapshot = annotated,
                debugSummary = summary
            )
        }

        val candidates = mutableListOf<ZoneDetection>()

        // Continuous pitch compensation inside FORWARD_PATH (-14..+14 deg):
        // Negative pitch (slightly downward) shifts horizon up (smaller y); positive shifts down.
        val pitchShiftY = if (aimZone == CameraAimZone.FORWARD_PATH) {
            (pitchDegrees.coerceIn(-14f, 14f) * 2.5f).toInt()
        } else 0

        // 0. Fused Object Detection + Depth (gives exact object boundaries + real noun labels)
        val fusedObjects = fuseRecognizedObjectsWithDepth(detectedObjects, grid, size)
        candidates.addAll(fusedObjects)

        // 1. Check Ground Plane Hazards (3D RANSAC floor plane, holes, downward stairs, concrete post protrusions)
        if (aimZone != CameraAimZone.OVERHEAD_CLEARANCE) {
            val groundHazards = detectGroundPlaneHazards(grid, size, bitmap, aimZone, pitchShiftY)
            candidates.addAll(groundHazards)
        }

        // 2. Check Protruding Spatial Obstacles across Overhead, Eye-Level, and Knee tiers (with glare suppression)
        val protruding = detectProtrudingObstacles(grid, size, aimZone, pitchShiftY, glareProfile)
        candidates.addAll(protruding)

        val eyeAheadMed = regionPercentile(
            grid,
            size,
            Lane.AHEAD.xStart,
            Lane.AHEAD.xEnd,
            (60 + pitchShiftY).coerceIn(32, 92),
            (136 + pitchShiftY).coerceIn(106, 166),
            0.50f
        )
        val farAnchor = minOf(
            regionPercentile(grid, size, 16, 240, 4, 42, 0.25f),
            regionPercentile(
                grid,
                size,
                16,
                240,
                (60 + pitchShiftY).coerceIn(32, 92),
                (136 + pitchShiftY).coerceIn(106, 166),
                0.15f
            )
        )
        val aimShort = when (aimZone) {
            CameraAimZone.GROUND_NEAR -> "Ground"
            CameraAimZone.FORWARD_PATH -> "Fwd"
            CameraAimZone.OVERHEAD_CLEARANCE -> "Overhd"
        }
        val glareNote = if (glareProfile.anyUpperGlare) " | GlareGuard" else ""
        val detNote = detectedObjects.firstOrNull()?.let { " | Obj:${it.label}(${format2(it.confidence)})" } ?: ""

        if (candidates.isEmpty()) {
            val summary = "Pitch ${pitchDegrees.toInt()}° ($aimShort) | EyeMed ${format2(eyeAheadMed)} | Far ${format2(farAnchor)}$glareNote | SAFE"
            val annotated = if (renderDebugSnapshot && depthResult.croppedInputBitmap != null) {
                DebugContourVisualizer.renderAnnotatedSnapshot(
                    sourceBitmap = depthResult.croppedInputBitmap,
                    depthGrid = grid,
                    gridSize = size,
                    targets = emptyList()
                ).bitmap
            } else null
            return DebugAnalysisOutput(
                assessment = HazardAssessment.clearSafe(isOffline = true).copy(debugMetricsSummary = summary),
                annotatedSnapshot = annotated,
                debugSummary = summary
            )
        }

        // Merge overlapping generic depth blobs when a recognized object covers the same lane,
        // and merge vertical tiers within each lane.
        val merged = mergeDetections(candidates)

        val primary = pickPrimaryHazard(merged)
        val isUrgent = primary.isDownwardStairs ||
            (primary.isNear && primary.lane == Lane.AHEAD) ||
            (primary.tier == ElevationTier.GROUND && primary.isNear)

        val severity = if (isUrgent) HazardSeverity.IMMINENT_DANGER else HazardSeverity.CAUTION
        val proximityWord = if (primary.isNear) "near" else "far"

        val spokenAlert = when {
            primary.isDownwardStairs -> "STOP! Possible downward stairs, $proximityWord ${primary.lane.label}."
            primary.objectLabel != null -> {
                val noun = primary.objectLabel.replaceFirstChar { it.uppercase() }
                if (severity == HazardSeverity.IMMINENT_DANGER) {
                    "STOP! $noun, $proximityWord ${primary.lane.label}."
                } else {
                    "$noun, $proximityWord ${primary.lane.label}."
                }
            }
            severity == HazardSeverity.IMMINENT_DANGER -> "STOP! Possible ${primary.tier.spokenLabel}, $proximityWord ${primary.lane.label}."
            else -> "Possible ${primary.tier.spokenLabel}, $proximityWord ${primary.lane.label}."
        }

        val obstacles = merged.map { det ->
            val name = when {
                det.isDownwardStairs -> "Possible downward stairs"
                det.objectLabel != null -> det.objectLabel.replaceFirstChar { it.uppercase() }
                else -> "Possible ${det.tier.spokenLabel}"
            }
            DetectedObstacle(
                name = name,
                direction = if (det.lane == Lane.AHEAD) "straight ahead" else det.lane.label,
                proximity = if (det.isNear) "near ahead" else "far ahead",
                elevation = det.tier.elevationText,
                approxDistanceScore = if (det.isNear) 1.0 else 2.8
            )
        }

        val targets = listOfNotNull(primary.contourTarget)
        val contourResult = if (renderDebugSnapshot && depthResult.croppedInputBitmap != null) {
            DebugContourVisualizer.renderAnnotatedSnapshot(
                sourceBitmap = depthResult.croppedInputBitmap,
                depthGrid = grid,
                gridSize = size,
                targets = targets
            )
        } else null

        val contourSuffix = contourResult?.let { " | Contour: ${it.contourColorLabel}" } ?: ""
        val summary = "Pitch ${pitchDegrees.toInt()}° ($aimShort)$detNote$glareNote | EyeMed ${format2(eyeAheadMed)} | Far ${format2(farAnchor)} | Score ${format2(primary.score)}$contourSuffix"

        val assessment = HazardAssessment(
            severity = severity,
            spokenAlert = spokenAlert,
            detailedSummary = spokenAlert,
            obstacles = obstacles,
            hasStairsDown = primary.isDownwardStairs,
            hasDropOff = primary.tier == ElevationTier.GROUND && primary.isNear && !primary.isDownwardStairs && primary.objectLabel == null,
            hasPotholeOrVoid = primary.tier == ElevationTier.GROUND && !primary.isDownwardStairs && primary.objectLabel == null && primary.contourTarget?.isGroundRecess == true,
            hasHeadOverhang = primary.tier == ElevationTier.OVERHEAD,
            isOfflineEngine = true,
            debugMetricsSummary = summary
        )

        return DebugAnalysisOutput(
            assessment = assessment,
            annotatedSnapshot = contourResult?.bitmap,
            debugSummary = summary
        )
    }

    private fun fuseRecognizedObjectsWithDepth(
        objects: List<RecognizedObject>,
        grid: FloatArray,
        size: Int
    ): List<ZoneDetection> {
        if (objects.isEmpty()) return emptyList()
        val result = mutableListOf<ZoneDetection>()

        for (obj in objects) {
            val bx0 = (obj.left * size).toInt().coerceIn(2, size - 4)
            val bx1 = (obj.right * size).toInt().coerceIn(bx0 + 2, size - 2)
            val by0 = (obj.top * size).toInt().coerceIn(2, size - 4)
            val by1 = (obj.bottom * size).toInt().coerceIn(by0 + 2, size - 2)

            val boxP80 = regionPercentile(grid, size, bx0, bx1, by0, by1, 0.80f)
            val boxW = (obj.right - obj.left)
            val boxH = (obj.bottom - obj.top)
            val boxArea = boxW * boxH

            // Ignore distant small clutter unless high-confidence close vehicle/person
            val isSignificantForeground = boxP80 >= 0.36f ||
                (obj.bottom >= 0.60f && boxH >= 0.20f) ||
                boxArea >= 0.10f
            if (!isSignificantForeground) continue

            // Near classification combines depth inside box AND geometric foreground footprint
            // (stays accurate even when corner flash glare compresses relative MiDaS/Depth scale)
            val isNear = boxP80 >= 0.54f ||
                (obj.bottom >= 0.66f && boxH >= 0.24f) ||
                (boxArea >= 0.16f && obj.confidence >= 0.45f)

            // Lane assignment checks overlap with center walking corridor [88..168]
            val aheadOverlap = (minOf(bx1, Lane.AHEAD.xEnd) - maxOf(bx0, Lane.AHEAD.xStart)).coerceAtLeast(0)
            val centerX = (bx0 + bx1) / 2
            val lane = when {
                aheadOverlap >= 28 || (centerX in Lane.AHEAD.xStart until Lane.AHEAD.xEnd) -> Lane.AHEAD
                centerX < Lane.AHEAD.xStart -> Lane.LEFT
                else -> Lane.RIGHT
            }

            val tier = when {
                obj.top < 0.16f && obj.bottom < 0.28f -> ElevationTier.OVERHEAD
                obj.top < 0.54f || boxH >= 0.35f -> ElevationTier.EYE_LEVEL
                else -> ElevationTier.KNEE
            }

            val score = maxOf(boxP80, obj.confidence) + if (lane == Lane.AHEAD) 0.18f else 0f
            result.add(
                ZoneDetection(
                    tier = tier,
                    lane = lane,
                    isNear = isNear,
                    score = score,
                    contourTarget = ContourRegionTarget(
                        xStart = bx0,
                        xEnd = bx1,
                        yStart = by0,
                        yEnd = by1,
                        groundMaxY = by1.coerceAtMost(242),
                        clipToBounds = true
                    ),
                    objectLabel = obj.label,
                    objectConfidence = obj.confidence
                )
            )
        }
        return result
    }

    private fun buildObjectOnlyFallback(objects: List<RecognizedObject>): HazardAssessment {
        val primary = objects.maxByOrNull {
            val w = it.right - it.left
            val h = it.bottom - it.top
            it.confidence + (w * h)
        } ?: return HazardAssessment.clearSafe(isOffline = true)

        val cx = (primary.left + primary.right) * 0.5f
        val lane = when {
            (primary.left < 0.60f && primary.right > 0.40f) || cx in 0.34f..0.66f -> Lane.AHEAD
            cx < 0.34f -> Lane.LEFT
            else -> Lane.RIGHT
        }
        val isNear = primary.bottom >= 0.66f || (primary.right - primary.left) * (primary.bottom - primary.top) >= 0.14f
        val urgency = isNear && lane == Lane.AHEAD
        val severity = if (urgency) HazardSeverity.IMMINENT_DANGER else HazardSeverity.CAUTION
        val noun = primary.label.replaceFirstChar { it.uppercase() }
        val prox = if (isNear) "near" else "far"
        val spoken = if (urgency) "STOP! $noun, $prox ${lane.label}." else "$noun, $prox ${lane.label}."

        return HazardAssessment(
            severity = severity,
            spokenAlert = spoken,
            detailedSummary = spoken,
            obstacles = listOf(
                DetectedObstacle(
                    name = noun,
                    direction = if (lane == Lane.AHEAD) "straight ahead" else lane.label,
                    proximity = if (isNear) "near ahead" else "far ahead",
                    elevation = "Eye level",
                    approxDistanceScore = if (isNear) 1.0 else 2.5
                )
            ),
            isOfflineEngine = true
        )
    }

    private fun detectGroundPlaneHazards(
        grid: FloatArray,
        size: Int,
        bitmap: Bitmap?,
        aimZone: CameraAimZone,
        pitchShiftY: Int = 0
    ): List<ZoneDetection> {
        val hazards = mutableListOf<ZoneDetection>()

        val scanTopY = if (aimZone == CameraAimZone.GROUND_NEAR) {
            96
        } else {
            (186 + pitchShiftY).coerceIn(156, 200)
        }
        val scanBottomY = 236
        val midSplitY = if (aimZone == CameraAimZone.GROUND_NEAR) {
            172
        } else {
            (scanTopY + 18).coerceIn(184, 214)
        }

        // A. Downward Drop-Off / Stairwell Cliff Check along center walking lane
        val nearFootDepth = regionMean(grid, size, Lane.AHEAD.xStart, Lane.AHEAD.xEnd, 212, 238)
        val midGroundDepth = regionMean(grid, size, Lane.AHEAD.xStart, Lane.AHEAD.xEnd, 166, 200)
        val forwardDrop = nearFootDepth - midGroundDepth

        val isDescendingStepTexture = bitmap != null && detectParallelStepLines(bitmap) && isStairsDescending(bitmap)
        if (forwardDrop > 0.32f && nearFootDepth > 0.58f) {
            hazards.add(
                ZoneDetection(
                    tier = ElevationTier.GROUND,
                    lane = Lane.AHEAD,
                    isNear = true,
                    isDownwardStairs = isDescendingStepTexture,
                    score = forwardDrop + 0.5f,
                    contourTarget = ContourRegionTarget(
                        xStart = Lane.AHEAD.xStart,
                        xEnd = Lane.AHEAD.xEnd,
                        yStart = 140,
                        yEnd = 212,
                        isGroundRecess = true,
                        isStairsOrCliff = true,
                        nearFootDepth = nearFootDepth
                    )
                )
            )
            return hazards
        }

        // Fit 3D RANSAC walking floor plane (`d ≈ a*x + b*y + c`)
        val planeFitStart = if (aimZone == CameraAimZone.GROUND_NEAR) 128 else scanTopY
        val floorPlane = GroundPlaneAnalyzer.fitFloorPlane(grid, size, planeFitStart, scanBottomY)

        // B1. Protruding obstacle rising ABOVE fitted floor plane (catches concrete posts/bollards at Ground pitch)
        if (floorPlane.isReliable) {
            val protrusionTop = if (aimZone == CameraAimZone.GROUND_NEAR) 72 else 150
            val protrusions = GroundPlaneAnalyzer.findFloorProtrusionClusters(
                grid = grid,
                size = size,
                plane = floorPlane,
                xStart = Lane.LEFT.xStart,
                xEnd = Lane.RIGHT.xEnd,
                yStart = protrusionTop,
                yEnd = 228,
                midSplitY = midSplitY,
                protrusionThreshold = 0.17f
            )
            for (cluster in protrusions) {
                val lane = when {
                    cluster.centerX in Lane.AHEAD.xStart until Lane.AHEAD.xEnd ||
                        (cluster.minX < Lane.AHEAD.xEnd - 24 && cluster.maxX > Lane.AHEAD.xStart + 24) -> Lane.AHEAD
                    cluster.centerX < Lane.AHEAD.xStart -> Lane.LEFT
                    else -> Lane.RIGHT
                }
                val tier = when {
                    cluster.minY < 132 && cluster.heightPx >= 48 -> ElevationTier.EYE_LEVEL
                    cluster.minY < 176 -> ElevationTier.KNEE
                    else -> ElevationTier.GROUND
                }
                hazards.add(
                    ZoneDetection(
                        tier = tier,
                        lane = lane,
                        isNear = true,
                        score = cluster.maxResidual + 0.45f,
                        contourTarget = ContourRegionTarget(
                            xStart = cluster.minX,
                            xEnd = cluster.maxX,
                            yStart = cluster.minY,
                            yEnd = cluster.maxY,
                            groundMaxY = (cluster.maxY + 8).coerceAtMost(236),
                            clipToBounds = true
                        )
                    )
                )
            }
        }

        // B2. 2D Connected-Component Ground Recess / Pothole Cavity Check (filters narrow side-shadows)
        if (floorPlane.isReliable) {
            val recesses = GroundPlaneAnalyzer.findGroundRecessClusters(
                grid = grid,
                size = size,
                plane = floorPlane,
                xStart = Lane.AHEAD.xStart,
                xEnd = Lane.AHEAD.xEnd,
                yStart = scanTopY,
                yEnd = scanBottomY,
                midSplitY = midSplitY,
                recessThreshold = 0.21f
            )
            val primaryRecess = recesses.maxByOrNull { it.maxResidual + it.cellCount * 0.005f }
            if (primaryRecess != null) {
                val isNear = aimZone == CameraAimZone.GROUND_NEAR || primaryRecess.nearCellCount >= (primaryRecess.cellCount / 2)
                hazards.add(
                    ZoneDetection(
                        tier = ElevationTier.GROUND,
                        lane = Lane.AHEAD,
                        isNear = isNear,
                        isDownwardStairs = false,
                        score = primaryRecess.maxResidual + (primaryRecess.cellCount / 180f),
                        contourTarget = ContourRegionTarget(
                            xStart = primaryRecess.minX,
                            xEnd = primaryRecess.maxX,
                            yStart = primaryRecess.minY,
                            yEnd = primaryRecess.maxY,
                            isGroundRecess = true,
                            isStairsOrCliff = false
                        )
                    )
                )
            }
        }

        // C. High-confidence step pattern with downward drop in pixel gradient when depth drop is mild
        if (isDescendingStepTexture && forwardDrop > 0.18f) {
            hazards.add(
                ZoneDetection(
                    tier = ElevationTier.GROUND,
                    lane = Lane.AHEAD,
                    isNear = true,
                    isDownwardStairs = true,
                    score = 0.65f,
                    contourTarget = ContourRegionTarget(
                        xStart = Lane.AHEAD.xStart,
                        xEnd = Lane.AHEAD.xEnd,
                        yStart = 148,
                        yEnd = 216,
                        isGroundRecess = true,
                        isStairsOrCliff = true,
                        nearFootDepth = nearFootDepth
                    )
                )
            )
        }

        // D. Protruding low ground obstacle dead ahead (backup when plane fit unreliable)
        if (hazards.none { it.tier == ElevationTier.GROUND && !it.isDownwardStairs }) {
            val aheadGroundP80 = regionPercentile(grid, size, Lane.AHEAD.xStart, Lane.AHEAD.xEnd, 188, 234, 0.80f)
            val leftGroundMed = regionPercentile(grid, size, Lane.LEFT.xStart, Lane.LEFT.xEnd, 188, 234, 0.50f)
            val rightGroundMed = regionPercentile(grid, size, Lane.RIGHT.xStart, Lane.RIGHT.xEnd, 188, 234, 0.50f)
            val sideFloorBaseline = (leftGroundMed + rightGroundMed) * 0.5f
            if (aheadGroundP80 - sideFloorBaseline > 0.22f && aheadGroundP80 > 0.72f) {
                hazards.add(
                    ZoneDetection(
                        tier = ElevationTier.GROUND,
                        lane = Lane.AHEAD,
                        isNear = true,
                        score = aheadGroundP80 - sideFloorBaseline,
                        contourTarget = ContourRegionTarget(
                            xStart = Lane.AHEAD.xStart,
                            xEnd = Lane.AHEAD.xEnd,
                            yStart = 188,
                            yEnd = 234,
                            isGroundRecess = false,
                            groundMaxY = 240
                        )
                    )
                )
            }
        }

        return hazards
    }

    private fun detectProtrudingObstacles(
        grid: FloatArray,
        size: Int,
        aimZone: CameraAimZone,
        pitchShiftY: Int = 0,
        glareProfile: GroundPlaneAnalyzer.GlareProfile
    ): List<ZoneDetection> {
        val found = mutableListOf<ZoneDetection>()

        val ohStart = 6
        val ohEnd = (48 + pitchShiftY).coerceIn(24, 72)
        val eyeStart = (60 + pitchShiftY).coerceIn(32, 92)
        val eyeEnd = (136 + pitchShiftY).coerceIn(106, 166)
        val kneeStart = eyeEnd
        val kneeEnd = (kneeStart + 50).coerceIn(156, 206)

        // Baseline background depths + global far horizon anchor (immune to wide center cars/barriers)
        val overheadBg = regionPercentile(grid, size, 16, 240, ohStart, ohEnd, 0.40f)
        val eyeBg = regionPercentile(grid, size, 16, 240, eyeStart, eyeEnd, 0.40f)
        val globalFarAnchor = minOf(
            regionPercentile(grid, size, 16, 240, 4, 42, 0.25f),
            regionPercentile(grid, size, 16, 240, eyeStart, eyeEnd, 0.15f)
        )

        for (lane in Lane.entries) {
            if (aimZone == CameraAimZone.OVERHEAD_CLEARANCE) {
                // When user aims upward, evaluate upper & center bands strictly as Overhead clearance
                val cellP80 = regionPercentile(grid, size, lane.xStart, lane.xEnd, 36, 168, 0.80f)
                val nearCoverage = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, 36, 168, 0.62f)
                val ohTarget = ContourRegionTarget(lane.xStart, lane.xEnd, 36, 168, groundMaxY = 195)
                if (nearCoverage >= 0.16f && cellP80 > 0.64f) {
                    found.add(ZoneDetection(ElevationTier.OVERHEAD, lane, isNear = true, score = cellP80, contourTarget = ohTarget))
                } else if (cellP80 > 0.50f && regionFractionAbove(grid, size, lane.xStart, lane.xEnd, 36, 168, 0.48f) >= 0.22f) {
                    found.add(ZoneDetection(ElevationTier.OVERHEAD, lane, isNear = false, score = cellP80, contourTarget = ohTarget))
                }
                continue
            }

            // Glare guard: if upper corner has washed-out milky flash haze, avoid false depth spikes in that glare zone
            val skipCornerGlare = (lane == Lane.LEFT && glareProfile.leftCornerGlare) ||
                (lane == Lane.RIGHT && glareProfile.rightCornerGlare)

            // Evaluate Eye-Level metrics first (shift top down slightly if corner has flash glare)
            val laneEyeStart = if (skipCornerGlare) (eyeStart + 26).coerceAtMost(eyeEnd - 18) else eyeStart
            val eyeNearFrac = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, laneEyeStart, eyeEnd, 0.66f)
            val eyeFarFrac = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, laneEyeStart, eyeEnd, 0.50f)
            val eyeP80 = regionPercentile(grid, size, lane.xStart, lane.xEnd, laneEyeStart, eyeEnd, 0.80f)
            val eyeMed = regionPercentile(grid, size, lane.xStart, lane.xEnd, laneEyeStart, eyeEnd, 0.50f)

            // 1. Overhead band (top ~18% shifted by pitch): ONLY true overhang if open space exists below
            val ohNearFrac = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, ohStart, ohEnd, 0.64f)
            val ohP80 = regionPercentile(grid, size, lane.xStart, lane.xEnd, ohStart, ohEnd, 0.80f)
            val requiredClearanceDelta = if (glareProfile.topBandGlare) 0.24f else 0.18f
            val hasClearanceUnderneath = (ohP80 - eyeMed) > requiredClearanceDelta && eyeMed < 0.52f
            if (!skipCornerGlare && ohNearFrac >= 0.18f && (ohP80 - overheadBg) > 0.20f && hasClearanceUnderneath) {
                found.add(
                    ZoneDetection(
                        ElevationTier.OVERHEAD,
                        lane,
                        isNear = true,
                        score = ohP80,
                        contourTarget = ContourRegionTarget(lane.xStart, lane.xEnd, ohStart, ohEnd, groundMaxY = eyeStart + 10)
                    )
                )
            }

            // 2. Eye-Level band (middle-upper horizon) + Wide-Barrier / 2m Car detector for center lane
            val eyeTarget = ContourRegionTarget(lane.xStart, lane.xEnd, laneEyeStart, eyeEnd, groundMaxY = 216)
            if (eyeNearFrac >= 0.18f && eyeP80 > 0.68f) {
                found.add(ZoneDetection(ElevationTier.EYE_LEVEL, lane, isNear = true, score = eyeP80, contourTarget = eyeTarget))
            } else if (!skipCornerGlare && eyeFarFrac >= 0.22f && (eyeP80 - eyeBg) > 0.20f && eyeP80 > 0.52f) {
                found.add(ZoneDetection(ElevationTier.EYE_LEVEL, lane, isNear = false, score = eyeP80, contourTarget = eyeTarget))
            } else if (lane == Lane.AHEAD) {
                val eyeAheadBlockFrac = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, eyeStart, eyeEnd, 0.42f)
                val kneeAheadMed = regionPercentile(grid, size, lane.xStart, lane.xEnd, kneeStart, kneeEnd, 0.50f)
                val isVerticalPlateau = abs(kneeAheadMed - eyeMed) < 0.24f
                if (eyeMed >= 0.43f &&
                    eyeP80 >= 0.50f &&
                    (eyeMed - globalFarAnchor) >= 0.22f &&
                    eyeAheadBlockFrac >= 0.40f &&
                    (isVerticalPlateau || eyeMed >= 0.50f)
                ) {
                    val isNearBarrier = eyeMed >= 0.48f && eyeP80 >= 0.52f
                    found.add(
                        ZoneDetection(
                            ElevationTier.EYE_LEVEL,
                            lane,
                            isNear = isNearBarrier,
                            score = eyeP80.coerceAtLeast(0.70f),
                            contourTarget = eyeTarget
                        )
                    )
                }
            }

            // 3. Knee-Level band (must clearly protrude closer than adjacent floor baseline)
            if (aimZone == CameraAimZone.FORWARD_PATH) {
                val kneeP80 = regionPercentile(grid, size, lane.xStart, lane.xEnd, kneeStart, kneeEnd, 0.80f)
                val otherLaneMed = when (lane) {
                    Lane.AHEAD -> (regionPercentile(grid, size, Lane.LEFT.xStart, Lane.LEFT.xEnd, kneeStart, kneeEnd, 0.50f) +
                        regionPercentile(grid, size, Lane.RIGHT.xStart, Lane.RIGHT.xEnd, kneeStart, kneeEnd, 0.50f)) * 0.5f
                    Lane.LEFT -> regionPercentile(grid, size, Lane.AHEAD.xStart, Lane.AHEAD.xEnd, kneeStart, kneeEnd, 0.50f)
                    Lane.RIGHT -> regionPercentile(grid, size, Lane.AHEAD.xStart, Lane.AHEAD.xEnd, kneeStart, kneeEnd, 0.50f)
                }
                val kneeNearFrac = regionFractionAbove(grid, size, lane.xStart, lane.xEnd, kneeStart, kneeEnd, 0.72f)
                if (kneeNearFrac >= 0.20f && (kneeP80 - otherLaneMed) > 0.17f) {
                    found.add(
                        ZoneDetection(
                            ElevationTier.KNEE,
                            lane,
                            isNear = true,
                            score = kneeP80,
                            contourTarget = ContourRegionTarget(lane.xStart, lane.xEnd, kneeStart, kneeEnd, groundMaxY = 228)
                        )
                    )
                }
            }
        }

        return found
    }

    private fun format2(value: Float): String = ((value * 100).toInt() / 100.0).toString()

    private fun mergeDetections(detections: List<ZoneDetection>): List<ZoneDetection> {
        val byLane = detections.groupBy { it.lane }
        val result = mutableListOf<ZoneDetection>()

        for ((_, laneItems) in byLane) {
            val bestNamedObject = laneItems
                .filter { it.objectLabel != null }
                .maxByOrNull { it.score }

            val importantGroundHazards = laneItems.filter {
                it.isDownwardStairs || (it.tier == ElevationTier.GROUND && it.contourTarget?.isGroundRecess == true)
            }

            if (bestNamedObject != null) {
                // Keep recognized object + any higher-priority downward stairs/ground recess in same lane
                result.add(bestNamedObject)
                importantGroundHazards.maxByOrNull { it.score }?.let { result.add(it) }
                continue
            }

            // Pick highest-scoring representative for each elevation tier in this lane
            val bestEye = laneItems.filter { it.tier == ElevationTier.EYE_LEVEL }.maxByOrNull { it.score }
            val bestKnee = laneItems.filter { it.tier == ElevationTier.KNEE }.maxByOrNull { it.score }
            val bestOverhead = laneItems.filter { it.tier == ElevationTier.OVERHEAD }.maxByOrNull { it.score }
            val bestGroundProtrusion = laneItems
                .filter { it.tier == ElevationTier.GROUND && !it.isDownwardStairs && it.contourTarget?.isGroundRecess != true }
                .maxByOrNull { it.score }

            if (bestEye != null) {
                result.add(bestEye)
            } else {
                bestOverhead?.let { result.add(it) }
                if (bestKnee != null) {
                    result.add(bestKnee)
                } else {
                    bestGroundProtrusion?.let { result.add(it) }
                }
            }
            importantGroundHazards.maxByOrNull { it.score }?.let { result.add(it) }
        }
        return result
    }

    private fun pickPrimaryHazard(detections: List<ZoneDetection>): ZoneDetection {
        return detections.maxWithOrNull(
            compareBy<ZoneDetection>(
                { it.isDownwardStairs },
                { it.lane == Lane.AHEAD && it.isNear },
                { it.objectLabel != null && it.lane == Lane.AHEAD },
                { it.isNear },
                { it.lane == Lane.AHEAD },
                { it.objectLabel != null },
                { it.tier.rank },
                { it.score }
            )
        ) ?: detections.first()
    }

    /**
     * Minimal fallback when depth model is unavailable: checks high-confidence floor discontinuity
     * or descending step texture without guessing object nouns.
     */
    private fun analyzeFallbackWithoutDepth(bitmap: Bitmap, aimZone: CameraAimZone): HazardAssessment {
        if (aimZone != CameraAimZone.OVERHEAD_CLEARANCE) {
            if (detectGroundDiscontinuity(bitmap)) {
                return HazardAssessment(
                    severity = HazardSeverity.IMMINENT_DANGER,
                    spokenAlert = "STOP! Possible ground hazard, near ahead.",
                    detailedSummary = "Ground discontinuity detected near ahead.",
                    hasDropOff = true,
                    isOfflineEngine = true
                )
            }
            if (detectParallelStepLines(bitmap) && isStairsDescending(bitmap)) {
                return HazardAssessment(
                    severity = HazardSeverity.IMMINENT_DANGER,
                    spokenAlert = "STOP! Possible downward stairs, near ahead.",
                    detailedSummary = "Possible descending step edges detected near ahead.",
                    hasStairsDown = true,
                    isOfflineEngine = true
                )
            }
        }
        return HazardAssessment.clearSafe(isOffline = true)
    }

    /**
     * Detects parallel horizontal step lines in lower half of image (staircase signature).
     */
    fun detectParallelStepLines(bitmap: Bitmap): Boolean {
        val width = bitmap.width
        val height = bitmap.height
        val startY = (height * 0.50).toInt()
        val endY = (height * 0.90).toInt().coerceAtMost(height - 2)
        val xStep = (width / 50).coerceAtLeast(2)

        val horizontalGradientEnergies = mutableListOf<Double>()

        for (y in startY until endY) {
            var rowGradSum = 0.0
            var count = 0
            for (x in (width * 0.20).toInt() until (width * 0.80).toInt() step xStep) {
                val p1 = getLuminance(bitmap[x, y])
                val p2 = getLuminance(bitmap[x, y + 1])
                rowGradSum += abs(p1 - p2)
                count++
            }
            horizontalGradientEnergies.add(if (count > 0) rowGradSum / count else 0.0)
        }

        var peakCount = 0
        for (i in 2 until horizontalGradientEnergies.size - 2) {
            val curr = horizontalGradientEnergies[i]
            val prev = horizontalGradientEnergies[i - 1]
            val next = horizontalGradientEnergies[i + 1]
            if (curr > 25.0 && curr >= prev && curr >= next) {
                peakCount++
            }
        }

        return peakCount >= 3
    }

    /**
     * Detects severe ground drop-off discontinuity in lower walking sector.
     */
    fun detectGroundDiscontinuity(bitmap: Bitmap): Boolean {
        val width = bitmap.width
        val height = bitmap.height
        val groundY = (height * 0.78).toInt()
        val footY = (height * 0.92).toInt()

        var groundLum = 0.0
        var footLum = 0.0
        var samples = 0

        for (x in (width * 0.35).toInt() until (width * 0.65).toInt() step 6) {
            groundLum += getLuminance(bitmap[x, groundY])
            footLum += getLuminance(bitmap[x, footY])
            samples++
        }

        if (samples == 0) return false
        val avgGround = groundLum / samples
        val avgFoot = footLum / samples

        return (avgFoot > 40 && avgGround < 12)
    }

    /**
     * Distinguishes descending stairs (downward drop) from ascending stairs.
     */
    fun isStairsDescending(bitmap: Bitmap): Boolean {
        val width = bitmap.width
        val height = bitmap.height
        val midY = (height * 0.70).toInt()
        val lowerY = (height * 0.88).toInt().coerceAtMost(height - 1)

        var midLum = 0.0
        var lowerLum = 0.0
        var count = 0

        for (x in (width * 0.35).toInt() until (width * 0.65).toInt() step 6) {
            midLum += getLuminance(bitmap[x, midY])
            lowerLum += getLuminance(bitmap[x, lowerY])
            count++
        }

        if (count == 0) return true
        val avgMid = midLum / count
        val avgLower = lowerLum / count

        return avgMid < avgLower * 0.75 || avgMid < 30.0
    }

    private fun regionMean(grid: FloatArray, size: Int, x0: Int, x1: Int, y0: Int, y1: Int): Float {
        var sum = 0f
        var count = 0
        for (y in y0 until y1 step 3) {
            val rowOffset = y * size
            for (x in x0 until x1 step 3) {
                sum += grid[rowOffset + x]
                count++
            }
        }
        return if (count > 0) sum / count else 0f
    }

    private fun regionFractionAbove(
        grid: FloatArray,
        size: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int,
        threshold: Float
    ): Float {
        var above = 0
        var total = 0
        for (y in y0 until y1 step 3) {
            val rowOffset = y * size
            for (x in x0 until x1 step 3) {
                total++
                if (grid[rowOffset + x] > threshold) above++
            }
        }
        return if (total > 0) above.toFloat() / total else 0f
    }

    private fun regionPercentile(
        grid: FloatArray,
        size: Int,
        x0: Int,
        x1: Int,
        y0: Int,
        y1: Int,
        percentile: Float
    ): Float {
        val samples = mutableListOf<Float>()
        for (y in y0 until y1 step 4) {
            val rowOffset = y * size
            for (x in x0 until x1 step 4) {
                samples.add(grid[rowOffset + x])
            }
        }
        if (samples.isEmpty()) return 0f
        samples.sort()
        val idx = (samples.size * percentile).toInt().coerceIn(0, samples.lastIndex)
        return samples[idx]
    }

    private fun getLuminance(pixel: Int): Int {
        val r = (pixel shr 16) and 0xFF
        val g = (pixel shr 8) and 0xFF
        val b = pixel and 0xFF
        return (0.299 * r + 0.587 * g + 0.114 * b).toInt()
    }
}
