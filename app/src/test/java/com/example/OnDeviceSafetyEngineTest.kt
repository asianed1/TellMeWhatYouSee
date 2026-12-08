package com.example

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import androidx.test.core.app.ApplicationProvider
import com.example.model.CameraAimZone
import com.example.model.HazardSeverity
import com.example.safety.DepthMapResult
import com.example.safety.OnDeviceSafetyEngine
import com.example.sensor.DeviceSensorAnalyzer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class OnDeviceSafetyEngineTest {

    private val engine = OnDeviceSafetyEngine()
    private val gridSize = 256

    private fun buildClearWalkingDepthGrid(): FloatArray {
        val grid = FloatArray(gridSize * gridSize)
        for (y in 0 until gridSize) {
            val depth = if (y < 140) {
                // Distant open horizon (0.05f .. 0.25f)
                0.05f + (y / 140f) * 0.20f
            } else {
                // Smooth monotonic sidewalk rising smoothly toward user's feet (0.25f .. 0.90f)
                0.25f + ((y - 140) / 115f) * 0.65f
            }
            val rowOffset = y * gridSize
            for (x in 0 until gridSize) {
                grid[rowOffset + x] = depth
            }
        }
        return grid
    }

    @Test
    fun `clear monotonic sidewalk depth plane returns safe with null speech even with dark shadow on bitmap`() {
        val grid = buildClearWalkingDepthGrid()
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        // Paint a high-contrast dark tree shadow across the pavement bitmap
        val bitmap = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.LTGRAY)
        for (y in 180 until 220) {
            for (x in 80 until 176) {
                bitmap.setPixel(x, y, Color.DKGRAY)
            }
        }

        val result = engine.analyzeDepthMap(depthMap, bitmap, CameraAimZone.FORWARD_PATH)

        assertEquals(HazardSeverity.SAFE, result.severity)
        assertNull("Clear path must remain silent under Quiet-by-Default", result.spokenAlert)
        assertTrue(result.obstacles.isEmpty())
    }

    @Test
    fun `localized ground recess in floor plane detects ground hazard`() {
        val grid = buildClearWalkingDepthGrid()
        // Carve a deep recess (pothole / curb cavity) in ahead corridor around y=195..218
        for (y in 195 until 218) {
            for (x in 100 until 156) {
                grid[y * gridSize + x] = 0.12f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible ground hazard, near ahead.", result.spokenAlert)
        assertTrue(result.hasPotholeOrVoid)
    }

    @Test
    fun `forward depth cliff with descending step edges detects downward stairs`() {
        val grid = buildClearWalkingDepthGrid()
        // Sharp drop-off ahead of near-foot landing (y < 208 falls away cleanly)
        for (y in 140 until 208) {
            for (x in 70 until 186) {
                grid[y * gridSize + x] = 0.18f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        // Bitmap with horizontal step nosings and darker descending stairwell in mid-lower frame
        val bitmap = Bitmap.createBitmap(200, 200, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.WHITE)
        for (y in 105 until 170) {
            for (x in 30 until 170) {
                val color = if ((y % 12) < 4) Color.BLACK else Color.DKGRAY
                bitmap.setPixel(x, y, color)
            }
        }

        val result = engine.analyzeDepthMap(depthMap, bitmap, CameraAimZone.FORWARD_PATH)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible downward stairs, near ahead.", result.spokenAlert)
        assertTrue(result.hasStairsDown)
    }

    @Test
    fun `knee-level protruding obstacle slightly left produces concise caution alert`() {
        val grid = buildClearWalkingDepthGrid()
        // Protruding low bollard / chair in LEFT lane (x: 24..80, y: 140..182)
        for (y in 140 until 182) {
            for (x in 24 until 80) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH)

        assertEquals(HazardSeverity.CAUTION, result.severity)
        assertEquals("Possible knee hazard, near slightly left.", result.spokenAlert)
    }

    @Test
    fun `tall obstacle spanning knee and eye-level ahead promotes cleanly to eye-level hazard`() {
        val grid = buildClearWalkingDepthGrid()
        // Tall trunk / pole / wall directly ahead across eye & knee bands (x: 96..160, y: 70..182)
        for (y in 70 until 182) {
            for (x in 96 until 160) {
                grid[y * gridSize + x] = 0.88f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
        assertEquals(1, result.obstacles.size)
        assertEquals("Eye level", result.obstacles.first().elevation)
    }

    @Test
    fun `overhead clearance aim detects overhanging branch or signage without ground false positives`() {
        val grid = FloatArray(gridSize * gridSize) { 0.12f }
        // Close overhanging mass in upper-mid center when camera is aimed upward
        for (y in 44 until 136) {
            for (x in 96 until 160) {
                grid[y * gridSize + x] = 0.84f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.72f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.OVERHEAD_CLEARANCE)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible overhead hazard, near ahead.", result.spokenAlert)
        assertTrue(result.hasHeadOverhang)
        assertFalse(result.hasPotholeOrVoid)
    }

    @Test
    fun `wide parked car two meters ahead is detected even when near pavement dominates top depth scale`() {
        val grid = buildClearWalkingDepthGrid()
        // Sky/trees at top remain far (0.05..0.12), while a wide car body fills ALL 3 lanes (y: 62..178)
        // at ~0.54f because closer pavement at the user's feet (y: 195..255) occupies 0.70..0.90
        for (y in 62 until 178) {
            for (x in 16 until 240) {
                grid[y * gridSize + x] = 0.54f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.90f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
    }

    @Test
    fun `tall straight-ahead obstacle reaching top edge reports eye-level rather than overhead hazard`() {
        val grid = buildClearWalkingDepthGrid()
        // Solid tall obstacle extending from near top edge (y: 14) down through eye-level (y: 170)
        for (y in 14 until 170) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
        assertFalse("Continuous straight-ahead obstacle must not trigger overhead", result.hasHeadOverhang)
    }

    @Test
    fun `isolated overhanging branch in forward path with open space below triggers overhead hazard`() {
        val grid = buildClearWalkingDepthGrid()
        // Low awning/branch across top strip (y: 8..44) while eye-level below (y: 60..136) stays clear/far
        for (y in 8 until 44) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.84f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible overhead hazard, near ahead.", result.spokenAlert)
        assertTrue(result.hasHeadOverhang)
    }

    @Test
    fun `clear indoor hallway with flanking walls and open center stays safe`() {
        val grid = buildClearWalkingDepthGrid()
        // Side hallway walls in LEFT and RIGHT lanes at moderate depth (0.48f), center AHEAD remains open
        for (y in 40 until 180) {
            for (x in 16 until 80) grid[y * gridSize + x] = 0.48f
            for (x in 176 until 240) grid[y * gridSize + x] = 0.48f
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.SAFE, result.severity)
        assertNull("Clear hallway center should remain silent", result.spokenAlert)
    }

    @Test
    fun `slight downward phone tilt shifts eye-level band upward instead of triggering overhead`() {
        val grid = buildClearWalkingDepthGrid()
        // With -10 deg pitch (pitchShiftY = -25), eye band shifts to y=35..111.
        // An obstacle sitting at y=36..108 is eye-level in front of the user, not overhead.
        for (y in 36 until 108) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.84f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = -10f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
        assertFalse(result.hasHeadOverhang)
    }

    @Test
    fun `uniform surface does not trigger stairs or dropoff fallback`() {
        val bitmap = Bitmap.createBitmap(200, 200, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.GRAY)

        val stairs = engine.detectParallelStepLines(bitmap)
        val dropOff = engine.detectGroundDiscontinuity(bitmap)

        assertFalse("Uniform surface should not detect stairs", stairs)
        assertFalse("Uniform surface should not detect drop-off", dropOff)
    }

    @Test
    fun `parallel horizontal bars trigger stairs pattern detection`() {
        val bitmap = Bitmap.createBitmap(200, 200, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.LTGRAY)

        for (y in 100 until 180 step 12) {
            for (x in 40 until 160) {
                for (offset in 0..4) {
                    if (y + offset < 200) {
                        bitmap.setPixel(x, y + offset, Color.BLACK)
                    }
                }
            }
        }

        val hasStairs = engine.detectParallelStepLines(bitmap)
        assertTrue("Alternating step stripes in lower frame should trigger stairs detection", hasStairs)
    }

    @Test
    fun `ground void discontinuity triggers drop-off detection`() {
        val bitmap = Bitmap.createBitmap(200, 200, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.BLACK)

        for (y in 175 until 200) {
            for (x in 0 until 200) {
                bitmap.setPixel(x, y, Color.WHITE)
            }
        }

        val hasDropOff = engine.detectGroundDiscontinuity(bitmap)
        assertTrue("Sudden black void in ground walking zone should trigger drop-off detection", hasDropOff)
    }

    @Test
    fun `sensor analyzer classifies aim zones and motion shake accurately`() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val analyzer = DeviceSensorAnalyzer(context)

        assertEquals(CameraAimZone.FORWARD_PATH, analyzer.classifyAimZone(0f))
        assertEquals(CameraAimZone.FORWARD_PATH, analyzer.classifyAimZone(-8f))
        assertEquals(CameraAimZone.GROUND_NEAR, analyzer.classifyAimZone(-25f))
        assertEquals(CameraAimZone.OVERHEAD_CLEARANCE, analyzer.classifyAimZone(25f))

        assertFalse("Steady hand must not trigger blur guard", analyzer.isExcessiveShake(0.3f, 0.4f))
        assertTrue("Fast rotational jerk must trigger blur guard", analyzer.isExcessiveShake(2.2f, 0.5f))
        assertTrue("Heavy linear jolt must trigger blur guard", analyzer.isExcessiveShake(0.2f, 5.5f))
    }

    @Test
    fun `debug contour visualizer draws bright green 3px silhouette contour on neutral background`() {
        val grid = buildClearWalkingDepthGrid()
        for (y in 68 until 168) {
            for (x in 94 until 162) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val source = Bitmap.createBitmap(gridSize, gridSize, Bitmap.Config.ARGB_8888)
        source.eraseColor(Color.rgb(190, 195, 200))

        val result = com.example.safety.DebugContourVisualizer.renderAnnotatedSnapshot(
            sourceBitmap = source,
            depthGrid = grid,
            gridSize = gridSize,
            targets = listOf(
                com.example.safety.ContourRegionTarget(
                    xStart = 88,
                    xEnd = 168,
                    yStart = 60,
                    yEnd = 136,
                    groundMaxY = 186
                )
            )
        )

        assertEquals("Green", result.contourColorLabel)
        assertTrue("Expected visible 3px contour pixels", result.contourPixelCount > 250)

        var greenHits = 0
        for (y in 0 until gridSize) {
            for (x in 0 until gridSize) {
                if (result.bitmap.getPixel(x, y) == com.example.safety.DebugContourVisualizer.CONTOUR_GREEN) {
                    greenHits++
                }
            }
        }
        assertEquals(result.contourPixelCount, greenHits)
    }

    @Test
    fun `debug contour visualizer switches to magenta automatically on predominantly green background`() {
        val grid = buildClearWalkingDepthGrid()
        for (y in 68 until 168) {
            for (x in 94 until 162) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val source = Bitmap.createBitmap(gridSize, gridSize, Bitmap.Config.ARGB_8888)
        source.eraseColor(Color.rgb(30, 180, 40))

        val result = com.example.safety.DebugContourVisualizer.renderAnnotatedSnapshot(
            sourceBitmap = source,
            depthGrid = grid,
            gridSize = gridSize,
            targets = listOf(
                com.example.safety.ContourRegionTarget(
                    xStart = 88,
                    xEnd = 168,
                    yStart = 60,
                    yEnd = 136,
                    groundMaxY = 186
                )
            )
        )

        assertEquals("Magenta (green bg)", result.contourColorLabel)
        assertTrue(result.contourPixelCount > 250)

        var magentaHits = 0
        var greenHits = 0
        for (y in 0 until gridSize) {
            for (x in 0 until gridSize) {
                when (result.bitmap.getPixel(x, y)) {
                    com.example.safety.DebugContourVisualizer.CONTOUR_MAGENTA -> magentaHits++
                    com.example.safety.DebugContourVisualizer.CONTOUR_GREEN -> greenHits++
                }
            }
        }
        assertEquals(result.contourPixelCount, magentaHits)
        assertEquals(0, greenHits)
    }

    @Test
    fun `debug contour visualizer returns clean copy with zero contour pixels when targets empty`() {
        val grid = buildClearWalkingDepthGrid()
        val source = Bitmap.createBitmap(gridSize, gridSize, Bitmap.Config.ARGB_8888)
        source.eraseColor(Color.GRAY)

        val result = com.example.safety.DebugContourVisualizer.renderAnnotatedSnapshot(
            sourceBitmap = source,
            depthGrid = grid,
            gridSize = gridSize,
            targets = emptyList()
        )

        assertEquals("None (SAFE)", result.contourColorLabel)
        assertEquals(0, result.contourPixelCount)
        assertEquals(Color.GRAY, result.bitmap.getPixel(128, 128))
    }

    @Test
    fun `analyzeFrameWithDebug produces annotated snapshot and diagnostic metrics end to end`() {
        val grid = buildClearWalkingDepthGrid()
        for (y in 70 until 170) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.88f
            }
        }
        val cropped = Bitmap.createBitmap(gridSize, gridSize, Bitmap.Config.ARGB_8888)
        cropped.eraseColor(Color.rgb(210, 210, 215))

        val stubEstimator = object : com.example.safety.DepthEstimator {
            override fun warmUp(): Boolean = true
            override fun estimateDepthMap(bitmap: Bitmap): DepthMapResult {
                return DepthMapResult(
                    depthGrid = grid,
                    size = gridSize,
                    rawRange = 0.85f,
                    croppedInputBitmap = cropped
                )
            }
            override fun close() = Unit
        }
        val engineWithStub = OnDeviceSafetyEngine(stubEstimator)
        val input = Bitmap.createBitmap(320, 480, Bitmap.Config.ARGB_8888)

        val output = engineWithStub.analyzeFrameWithDebug(
            bitmap = input,
            aimZone = CameraAimZone.FORWARD_PATH,
            pitchDegrees = -2f,
            renderDebugSnapshot = true
        )

        assertEquals(HazardSeverity.IMMINENT_DANGER, output.assessment.severity)
        org.junit.Assert.assertNotNull(output.annotatedSnapshot)
        assertTrue(output.debugSummary.contains("Contour: Green"))
        assertTrue(output.debugSummary.contains("Pitch -2°"))
    }

    @Test
    fun `narrow vertical dark shadow strip beside post is rejected while wide pothole recess triggers ground hazard`() {
        val grid = buildClearWalkingDepthGrid()
        // Narrow vertical shadow sliver (width ~12px < 18px) along x=118..130, y=140..215
        for (y in 140 until 215) {
            for (x in 118 until 130) {
                grid[y * gridSize + x] = 0.14f
            }
        }
        val shadowOnlyMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)
        val shadowResult = engine.analyzeDepthMap(shadowOnlyMap, null, CameraAimZone.GROUND_NEAR, pitchDegrees = -22f)
        assertEquals("Narrow shadow sliver must not false-alarm as pothole", HazardSeverity.SAFE, shadowResult.severity)

        // Now carve a real wide circular/rectangular ground hole (x=100..156, y=175..215)
        for (y in 175 until 215) {
            for (x in 100 until 156) {
                grid[y * gridSize + x] = 0.14f
            }
        }
        val potholeMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)
        val potholeResult = engine.analyzeDepthMap(potholeMap, null, CameraAimZone.GROUND_NEAR, pitchDegrees = -22f)
        assertEquals(HazardSeverity.IMMINENT_DANGER, potholeResult.severity)
        assertTrue(potholeResult.hasPotholeOrVoid)
    }

    @Test
    fun `protruding concrete post on sloped GROUND_NEAR floor plane is detected`() {
        val grid = buildClearWalkingDepthGrid()
        // Protruding concrete bollard rising closer than the sloped floor in GROUND_NEAR zone (x=108..148, y=110..210)
        for (y in 110 until 210) {
            for (x in 108 until 148) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f)

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.GROUND_NEAR, pitchDegrees = -20f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertFalse("Protruding concrete post must not report as a pothole", result.hasPotholeOrVoid)
    }

    @Test
    fun `object detector fuses car ahead with glare-compressed depth and clips contour cleanly`() {
        val grid = buildClearWalkingDepthGrid()
        // Simulated milky flash glare depth peak in upper-left corner (x=6..72, y=8..74)
        for (y in 8 until 74) {
            for (x in 6 until 72) {
                grid[y * gridSize + x] = 0.90f
            }
        }
        // Glare-compressed car ahead (y=74..196, x=72..184) has moderate relative depth (0.56f)
        for (y in 74 until 196) {
            for (x in 72 until 184) {
                grid[y * gridSize + x] = 0.56f
            }
        }

        val bitmap = Bitmap.createBitmap(gridSize, gridSize, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.rgb(45, 50, 58))
        // Paint washed-out white flash haze in upper-left corner
        for (y in 0 until 88) {
            for (x in 0 until 88) {
                bitmap.setPixel(x, y, Color.rgb(240, 240, 242))
            }
        }

        val stubDepth = object : com.example.safety.DepthEstimator {
            override fun warmUp(): Boolean = true
            override fun estimateDepthMap(bitmap: Bitmap) = DepthMapResult(
                depthGrid = grid,
                size = gridSize,
                rawRange = 0.85f,
                croppedInputBitmap = bitmap
            )
            override fun close() = Unit
        }
        val stubDetector = object : com.example.safety.ObjectDetector {
            override fun warmUp(): Boolean = true
            override fun detect(bitmap: Bitmap) = listOf(
                com.example.safety.RecognizedObject(
                    label = "car",
                    confidence = 0.78f,
                    left = 72f / gridSize,
                    top = 74f / gridSize,
                    right = 184f / gridSize,
                    bottom = 196f / gridSize,
                    isHighRiskVehicleOrPerson = true
                )
            )
            override fun close() = Unit
        }

        val fusedEngine = OnDeviceSafetyEngine(stubDepth, stubDetector)
        val output = fusedEngine.analyzeFrameWithDebug(
            bitmap = bitmap,
            aimZone = CameraAimZone.FORWARD_PATH,
            pitchDegrees = -2f,
            renderDebugSnapshot = true
        )

        assertEquals(HazardSeverity.IMMINENT_DANGER, output.assessment.severity)
        assertEquals("STOP! Car, near ahead.", output.assessment.spokenAlert)
        assertTrue(output.debugSummary.contains("GlareGuard"))
        assertTrue(output.debugSummary.contains("Obj:car"))

        // Contour must remain bounded around the car and must not outline upper-left corner (0..40, 0..40)
        val annotated = output.annotatedSnapshot!!
        var topLeftCornerContourHits = 0
        for (y in 4 until 40) {
            for (x in 4 until 40) {
                if (annotated.getPixel(x, y) == com.example.safety.DebugContourVisualizer.CONTOUR_GREEN) {
                    topLeftCornerContourHits++
                }
            }
        }
        assertEquals("Upper-left glare corner must not carry object contour", 0, topLeftCornerContourHits)
    }

    @Test
    fun `glare analyzer detects upper corner flash haze without false positives on dark scenes`() {
        val cleanDark = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        cleanDark.eraseColor(Color.rgb(25, 28, 32))
        val cleanProfile = com.example.safety.GroundPlaneAnalyzer.analyzeUpperCornerGlare(cleanDark)
        assertFalse(cleanProfile.anyUpperGlare)

        val glareBitmap = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        glareBitmap.eraseColor(Color.rgb(25, 28, 32))
        for (y in 0 until 92) {
            for (x in 0 until 92) {
                glareBitmap.setPixel(x, y, Color.rgb(235, 236, 238))
            }
        }
        val glareProfile = com.example.safety.GroundPlaneAnalyzer.analyzeUpperCornerGlare(glareBitmap)
        assertTrue(glareProfile.leftCornerGlare)
        assertFalse(glareProfile.rightCornerGlare)
        assertTrue(glareProfile.anyUpperGlare)
    }

    @Test
    fun `low-magnitude rawRange indoor depth map is not discarded as flat and still detects obstacle`() {
        val grid = buildClearWalkingDepthGrid()
        for (y in 68 until 168) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        // DepthAnythingV2 relative disparity can have small rawRange (e.g. 0.015f) in indoor scenes
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.015f, modelName = "DAv2")

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
    }

    @Test
    fun `closed door or frontal wall filling center frame triggers obstacle warning instead of clear path`() {
        val grid = buildClearWalkingDepthGrid()
        // Solid door/wall spanning y=16..184 across center/whole width at moderate distance (0.44f..0.48f),
        // with near floor (y=195..255) rising cleanly to 0.90f
        for (y in 16 until 184) {
            for (x in 12 until 244) {
                grid[y * gridSize + x] = 0.46f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.25f, modelName = "DAv2")

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertEquals("STOP! Possible eye-level hazard, near ahead.", result.spokenAlert)
    }

    @Test
    fun `wide multi-lane sofa ahead triggers knee barrier detection even without object labels`() {
        val grid = buildClearWalkingDepthGrid()
        // Distant room wall above y=120; wide sofa spanning ALL 3 lanes from y=126..190
        for (y in 126 until 190) {
            for (x in 12 until 244) {
                grid[y * gridSize + x] = 0.64f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.42f, modelName = "DAv2")

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertTrue(result.obstacles.isNotEmpty())
    }

    @Test
    fun `ascending stairs with parallel indoor step edges triggers ascending stairs caution`() {
        val grid = buildClearWalkingDepthGrid()
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.55f, modelName = "DAv2")

        // Subtle indoor bright/mid wooden steps rising smoothly upward across y=100..210
        val bitmap = Bitmap.createBitmap(240, 240, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.rgb(175, 170, 162))
        for (y in 110 until 212 step 16) {
            for (x in 30 until 210) {
                for (t in 0..3) {
                    if (y + t < 240) bitmap.setPixel(x, y + t, Color.rgb(115, 110, 102))
                }
            }
        }

        val result = engine.analyzeDepthMap(depthMap, bitmap, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.CAUTION, result.severity)
        assertTrue(result.hasStairsUp)
        assertEquals("Possible stairs going up, near ahead.", result.spokenAlert)
    }

    @Test
    fun `depth engine failure warns user with caution and error telemetry instead of clear path`() {
        val brokenEstimator = object : com.example.safety.DepthEstimator {
            override fun warmUp(): Boolean = false
            override fun estimateDepthMap(bitmap: Bitmap): DepthMapResult? = null
            override fun diagnosticStatus(): String = "DAv2 Err:test failure"
            override fun close() = Unit
        }
        val safeEngine = OnDeviceSafetyEngine(brokenEstimator)
        val input = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.rgb(120, 120, 120))
        }

        val output = safeEngine.analyzeFrameWithDebug(input, CameraAimZone.FORWARD_PATH, pitchDegrees = 0f)

        assertEquals(HazardSeverity.CAUTION, output.assessment.severity)
        assertEquals("Depth sensor unavailable. Use caution.", output.assessment.spokenAlert)
        assertTrue(output.debugSummary.contains("DAv2 Err:test failure"))
    }

    @Test
    fun `soft glare-washed ascending stairs in GROUND_NEAR trigger stairs going up instead of eye-level side wall`() {
        val grid = buildClearWalkingDepthGrid()
        // Side stairwell wall in LEFT lane near top, while stairs slope away smoothly in AHEAD
        for (y in 80 until 140) {
            for (x in 16 until 84) {
                grid[y * gridSize + x] = 0.72f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.75f, modelName = "MiDaS")

        // Washed-out indoor wooden stairs with 2px soft step transitions and brighter bottom glare
        val bitmap = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.rgb(188, 184, 178))
        for (y in 84 until 220 step 20) {
            for (x in 64 until 192) {
                if (y < 256) bitmap.setPixel(x, y, Color.rgb(174, 170, 164))
                if (y + 1 < 256) bitmap.setPixel(x, y + 1, Color.rgb(162, 158, 152))
                if (y + 2 < 256) bitmap.setPixel(x, y + 2, Color.rgb(166, 162, 156))
            }
        }

        val result = engine.analyzeDepthMap(depthMap, bitmap, CameraAimZone.GROUND_NEAR, pitchDegrees = -22f)

        assertEquals(HazardSeverity.CAUTION, result.severity)
        assertTrue("Washed-out ascending wooden stairs must set hasStairsUp", result.hasStairsUp)
        assertEquals("Possible stairs going up, near ahead.", result.spokenAlert)
    }

    @Test
    fun `ground-aimed scan does not mislabel protruding obstacle as eye-level hazard`() {
        val grid = buildClearWalkingDepthGrid()
        for (y in 90 until 180) {
            for (x in 92 until 164) {
                grid[y * gridSize + x] = 0.86f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.80f, modelName = "MiDaS")

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.GROUND_NEAR, pitchDegrees = -19f)

        assertEquals(HazardSeverity.IMMINENT_DANGER, result.severity)
        assertFalse(
            "Downward ground scan must not report eye-level hazard",
            result.spokenAlert?.contains("eye-level") == true
        )
    }

    @Test
    fun `wide obstacle straddling mid-frame eye-knee boundary triggers ahead barrier warning`() {
        val grid = buildClearWalkingDepthGrid()
        // Night sky / open upper half (y < 94) stays far (0.05..0.15), while vehicle body spans y=94..176
        for (y in 94 until 176) {
            for (x in 16 until 240) {
                grid[y * gridSize + x] = 0.44f
            }
        }
        val depthMap = DepthMapResult(depthGrid = grid, size = gridSize, rawRange = 0.85f, modelName = "MiDaS")

        val result = engine.analyzeDepthMap(depthMap, null, CameraAimZone.FORWARD_PATH, pitchDegrees = -11f)

        assertTrue(result.severity != HazardSeverity.SAFE)
        assertTrue(
            "Wide mid-frame barrier should be detected in center ahead lane",
            result.obstacles.any { it.direction == "straight ahead" }
        )
    }
}
