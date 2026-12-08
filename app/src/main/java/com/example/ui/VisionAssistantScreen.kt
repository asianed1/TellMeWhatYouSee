package com.example.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BugReport
import androidx.compose.material.icons.filled.FlashAuto
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.model.DetectedObstacle
import com.example.model.HazardSeverity
import com.example.model.OperatingMode
import com.example.ui.theme.CautionAmber
import com.example.ui.theme.CyberCyan
import com.example.ui.theme.DangerRed
import com.example.ui.theme.HighContrastBackground
import com.example.ui.theme.HighContrastSurface
import com.example.ui.theme.HighContrastSurfaceElevated
import com.example.ui.theme.HighContrastTextPrimary
import com.example.ui.theme.HighContrastTextSecondary
import com.example.ui.theme.SafeGreen
import com.example.ui.theme.SafetyYellow
import com.example.viewmodel.VisionAssistantViewModel

@OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)
@Composable
fun VisionAssistantScreen(
    viewModel: VisionAssistantViewModel,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        hasCameraPermission = isGranted
    }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    val insets = WindowInsets.statusBars.asPaddingValues()

    // Pulsing animation for Red Alert
    val infiniteTransition = rememberInfiniteTransition(label = "pulse")
    val pulseAlpha by infiniteTransition.animateFloat(
        initialValue = 0.5f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(400),
            repeatMode = RepeatMode.Reverse
        ),
        label = "pulseAlpha"
    )

    val currentSeverity = uiState.currentAssessment?.severity ?: HazardSeverity.SAFE

    val borderColor by animateColorAsState(
        targetValue = when (currentSeverity) {
            HazardSeverity.IMMINENT_DANGER -> DangerRed.copy(alpha = pulseAlpha)
            HazardSeverity.CAUTION -> CautionAmber
            HazardSeverity.SAFE -> Color.Transparent
        },
        label = "borderColor"
    )

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(HighContrastBackground)
            .border(width = 6.dp, color = borderColor)
            .testTag("main_tactile_surface")
            .combinedClickable(
                onClick = { viewModel.onUserTriggerScan() },
                onDoubleClick = { viewModel.repeatLastAlert() },
                onLongClick = { viewModel.toggleTorch() }
            )
            .semantics {
                contentDescription = "Tactile screen surface. Tap screen or press Volume Up or Down to scan. Double tap to repeat alert. Long press for flashlight."
            }
    ) {
        // Camera viewfinder layer
        if (hasCameraPermission) {
            CameraViewfinder(
                modifier = Modifier
                    .fillMaxSize()
                    .alpha(0.6f),
                onCameraReady = { captureLambda, torchLambda ->
                    viewModel.frameProvider = captureLambda
                    viewModel.torchController = torchLambda
                }
            )
        }

        // Dark gradient scrim for maximum text contrast
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colors = listOf(
                            HighContrastBackground.copy(alpha = 0.88f),
                            Color.Transparent,
                            HighContrastBackground.copy(alpha = 0.94f)
                        )
                    )
                )
        )

        val showDebugSnapshot = uiState.isDebugViewEnabled && uiState.debugSnapshotBitmap != null

        // Main UI Controls and Status
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(insets)
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            // TOP STATUS BAR
            TopAccessibilityBar(
                isDepthModelReady = uiState.isDepthModelReady,
                isObjectDetectorReady = uiState.isObjectDetectorReady,
                operatingMode = uiState.operatingMode,
                isTorchOn = uiState.isTorchActive,
                angleGuidance = uiState.telemetry.angleGuidanceText,
                isAngleOptimal = uiState.telemetry.isWalkingAngleOptimal,
                onToggleMode = { viewModel.toggleOperatingMode() },
                onToggleTorch = { viewModel.toggleTorch() },
                onStopAudio = { viewModel.stopAllSpeech() }
            )

            // CENTER: DEBUG SNAPSHOT (when active) + HAZARD ASSESSMENT HERO BANNER
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(vertical = 8.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                if (showDebugSnapshot) {
                    DebugSnapshotCard(
                        snapshot = uiState.debugSnapshotBitmap!!,
                        metricsSummary = uiState.debugMetricsText,
                        severity = currentSeverity,
                        onTapScan = { viewModel.onUserTriggerScan() }
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                }

                CenterHazardHero(
                    severity = currentSeverity,
                    alertText = uiState.lastAlertText,
                    isAnalyzing = uiState.isAnalyzing,
                    isOffline = true,
                    hasStairsDown = uiState.currentAssessment?.hasStairsDown == true,
                    hasStairsUp = uiState.currentAssessment?.hasStairsUp == true,
                    hasDropOff = uiState.currentAssessment?.hasDropOff == true,
                    hasPothole = uiState.currentAssessment?.hasPotholeOrVoid == true,
                    compactMode = showDebugSnapshot,
                    onTapScan = { viewModel.onUserTriggerScan() }
                )
            }

            // BOTTOM: OBSTACLES RADAR, DEBUG & FLASH TOGGLES, AND SIMULATOR TEST PANEL
            BottomAssistancePanel(
                obstacles = uiState.currentAssessment?.obstacles ?: emptyList(),
                isDebugViewEnabled = uiState.isDebugViewEnabled,
                isAutoFlashEnabled = uiState.isAutoFlashEnabled,
                onToggleDebugView = { viewModel.toggleDebugView() },
                onToggleAutoFlash = { viewModel.toggleAutoFlash() },
                onSimulate = { severity, title, spoken, stairsDown, stairsUp, dropOff, pothole ->
                    viewModel.simulateHazard(
                        severity = severity,
                        title = title,
                        spoken = spoken,
                        hasStairsDown = stairsDown,
                        hasStairsUp = stairsUp,
                        hasDropOff = dropOff,
                        hasPothole = pothole
                    )
                }
            )
        }
    }
}

@Composable
fun DebugSnapshotCard(
    snapshot: Bitmap,
    metricsSummary: String?,
    severity: HazardSeverity,
    onTapScan: () -> Unit
) {
    val frameColor = when (severity) {
        HazardSeverity.IMMINENT_DANGER -> DangerRed
        HazardSeverity.CAUTION -> CautionAmber
        HazardSeverity.SAFE -> SafeGreen
    }
    val imageBitmap = remember(snapshot) { snapshot.asImageBitmap() }

    Surface(
        color = HighContrastSurface.copy(alpha = 0.96f),
        shape = RoundedCornerShape(18.dp),
        modifier = Modifier
            .fillMaxWidth()
            .border(width = 2.dp, color = frameColor, shape = RoundedCornerShape(18.dp))
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onTapScan)
            .testTag("debug_snapshot_card")
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Box(
                modifier = Modifier
                    .sizeIn(maxWidth = 224.dp, maxHeight = 224.dp)
                    .fillMaxWidth()
                    .aspectRatio(1f)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.Black),
                contentAlignment = Alignment.Center
            ) {
                Image(
                    bitmap = imageBitmap,
                    contentDescription = "Captured camera snapshot with adaptive 3-pixel obstacle silhouette contour",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize()
                )

                Surface(
                    color = Color.Black.copy(alpha = 0.72f),
                    shape = RoundedCornerShape(6.dp),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
                ) {
                    Text(
                        text = "ANALYZED VIEW • 3PX CONTOUR",
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        color = CyberCyan,
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                    )
                }
            }

            if (!metricsSummary.isNullOrBlank()) {
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = metricsSummary,
                    fontSize = 11.sp,
                    lineHeight = 14.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Medium,
                    color = HighContrastTextPrimary,
                    textAlign = TextAlign.Center,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("debug_metrics_text")
                )
            }
        }
    }
}

@Composable
fun TopAccessibilityBar(
    isDepthModelReady: Boolean,
    isObjectDetectorReady: Boolean,
    operatingMode: OperatingMode,
    isTorchOn: Boolean,
    angleGuidance: String,
    isAngleOptimal: Boolean,
    onToggleMode: () -> Unit,
    onToggleTorch: () -> Unit,
    onStopAudio: () -> Unit
) {
    val engineReady = isDepthModelReady || isObjectDetectorReady
    val engineLabel = when {
        isDepthModelReady && isObjectDetectorReady -> "Depth + AI"
        isDepthModelReady -> "Depth Core"
        isObjectDetectorReady -> "AI Core"
        else -> "Safety Core"
    }
    Surface(
        color = HighContrastSurface.copy(alpha = 0.95f),
        shape = RoundedCornerShape(16.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Self-Contained Depth & Object Engine Indicator
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.semantics {
                        contentDescription = when {
                            isDepthModelReady && isObjectDetectorReady ->
                                "On-device depth and object recognition engines ready. Works completely offline."
                            isDepthModelReady ->
                                "On-device depth engine ready. Works completely offline."
                            else ->
                                "Local safety core initializing."
                        }
                    }
                ) {
                    Icon(
                        imageVector = Icons.Default.Memory,
                        contentDescription = null,
                        tint = if (engineReady) SafeGreen else CautionAmber,
                        modifier = Modifier.size(22.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = engineLabel,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (engineReady) SafeGreen else CautionAmber
                    )
                }

                // Action Buttons
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    // Flashlight Toggle
                    IconButton(
                        onClick = onToggleTorch,
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .size(48.dp)
                            .background(
                                if (isTorchOn) SafetyYellow else HighContrastSurfaceElevated,
                                CircleShape
                            )
                            .testTag("torch_toggle_button")
                    ) {
                        Icon(
                            imageVector = if (isTorchOn) Icons.Default.FlashOn else Icons.Default.FlashOff,
                            contentDescription = if (isTorchOn) "Turn off flashlight" else "Turn on flashlight",
                            tint = if (isTorchOn) Color.Black else HighContrastTextPrimary
                        )
                    }

                    // Mode Switcher (Tap vs Auto Continuous)
                    Button(
                        onClick = onToggleMode,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (operatingMode == OperatingMode.CONTINUOUS_AUTO) CyberCyan else HighContrastSurfaceElevated
                        ),
                        shape = RoundedCornerShape(20.dp),
                        modifier = Modifier
                            .height(48.dp)
                            .testTag("mode_toggle_button")
                    ) {
                        Text(
                            text = if (operatingMode == OperatingMode.CONTINUOUS_AUTO) "Auto Scan" else "Tap Mode",
                            color = if (operatingMode == OperatingMode.CONTINUOUS_AUTO) Color.Black else HighContrastTextPrimary,
                            fontWeight = FontWeight.Bold,
                            fontSize = 12.sp
                        )
                    }

                    // Stop Speech
                    IconButton(
                        onClick = onStopAudio,
                        modifier = Modifier
                            .minimumInteractiveComponentSize()
                            .size(48.dp)
                            .background(HighContrastSurfaceElevated, CircleShape)
                            .testTag("stop_speech_button")
                    ) {
                        Icon(
                            imageVector = Icons.Default.Stop,
                            contentDescription = "Stop speech audio",
                            tint = DangerRed
                        )
                    }
                }
            }

            // Aim Intent Indicator Bar (informational only; user dictates aim)
            Spacer(modifier = Modifier.height(6.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.semantics {
                    contentDescription = "Active camera focus: $angleGuidance"
                }
            ) {
                Box(
                    modifier = Modifier
                        .size(8.dp)
                        .background(SafeGreen, CircleShape)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = angleGuidance,
                    fontSize = 11.sp,
                    color = SafeGreen,
                    fontWeight = FontWeight.Medium
                )
            }
        }
    }
}

@Composable
fun CenterHazardHero(
    severity: HazardSeverity,
    alertText: String,
    isAnalyzing: Boolean,
    isOffline: Boolean,
    hasStairsDown: Boolean,
    hasStairsUp: Boolean,
    hasDropOff: Boolean,
    hasPothole: Boolean,
    compactMode: Boolean = false,
    onTapScan: () -> Unit
) {
    val cardColor = when (severity) {
        HazardSeverity.IMMINENT_DANGER -> DangerRed
        HazardSeverity.CAUTION -> CautionAmber
        HazardSeverity.SAFE -> HighContrastSurface.copy(alpha = 0.95f)
    }

    val contentColor = when (severity) {
        HazardSeverity.IMMINENT_DANGER -> Color.White
        HazardSeverity.CAUTION -> Color.Black
        HazardSeverity.SAFE -> HighContrastTextPrimary
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = cardColor),
        shape = RoundedCornerShape(if (compactMode) 18.dp else 24.dp),
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = if (compactMode) 2.dp else 12.dp)
            .testTag("hazard_hero_card")
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(if (compactMode) 14.dp else 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            if (isAnalyzing) {
                CircularProgressIndicator(
                    color = contentColor,
                    modifier = Modifier
                        .size(if (compactMode) 36.dp else 48.dp)
                        .testTag("scanning_spinner")
                )
                Spacer(modifier = Modifier.height(if (compactMode) 10.dp else 16.dp))
                Text(
                    text = "Scanning Depth & Hazards...",
                    fontSize = if (compactMode) 17.sp else 20.sp,
                    fontWeight = FontWeight.Bold,
                    color = contentColor
                )
            } else {
                when (severity) {
                    HazardSeverity.IMMINENT_DANGER -> {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Default.Warning,
                                contentDescription = "Critical Warning",
                                tint = contentColor,
                                modifier = Modifier.size(if (compactMode) 26.dp else 36.dp)
                            )
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(
                                text = "CRITICAL STOP",
                                fontSize = if (compactMode) 22.sp else 28.sp,
                                fontWeight = FontWeight.Black,
                                color = contentColor
                            )
                        }
                    }
                    HazardSeverity.CAUTION -> {
                        Text(
                            text = "CAUTION OBSTACLE",
                            fontSize = if (compactMode) 19.sp else 22.sp,
                            fontWeight = FontWeight.ExtraBold,
                            color = contentColor
                        )
                    }
                    HazardSeverity.SAFE -> {
                        Text(
                            text = "CLEAR PATH",
                            fontSize = if (compactMode) 18.sp else 20.sp,
                            fontWeight = FontWeight.Bold,
                            color = SafeGreen
                        )
                    }
                }

                Spacer(modifier = Modifier.height(if (compactMode) 6.dp else 12.dp))

                Text(
                    text = alertText,
                    fontSize = if (compactMode) 16.sp else 19.sp,
                    lineHeight = if (compactMode) 22.sp else 26.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = contentColor,
                    textAlign = TextAlign.Center
                )

                if (hasStairsDown || hasStairsUp || hasDropOff || hasPothole) {
                    Spacer(modifier = Modifier.height(if (compactMode) 6.dp else 10.dp))
                    Surface(
                        color = Color.Black.copy(alpha = 0.35f),
                        shape = RoundedCornerShape(8.dp)
                    ) {
                        val badgeText = when {
                            hasStairsDown -> "⚠️ DESCENDING STAIRS DETECTED"
                            hasStairsUp -> "⚠️ ASCENDING STAIRS DETECTED"
                            hasPothole -> "⚠️ POTHOLE / GROUND HOLE DETECTED"
                            hasDropOff -> "⚠️ DROP-OFF AHEAD"
                            else -> "⚠️ HAZARD DETECTED"
                        }
                        Text(
                            text = badgeText,
                            color = Color.White,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                        )
                    }
                }

                Spacer(modifier = Modifier.height(if (compactMode) 10.dp else 16.dp))

                // Big tactile button for scan trigger
                Button(
                    onClick = onTapScan,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (severity == HazardSeverity.SAFE) SafetyYellow else Color.Black.copy(alpha = 0.7f)
                    ),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(if (compactMode) 48.dp else 56.dp)
                        .testTag("scan_now_button")
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = Icons.Default.Refresh,
                            contentDescription = null,
                            tint = if (severity == HazardSeverity.SAFE) Color.Black else Color.White
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "TAP SCREEN TO SCAN",
                            fontSize = if (compactMode) 15.sp else 16.sp,
                            fontWeight = FontWeight.Black,
                            color = if (severity == HazardSeverity.SAFE) Color.Black else Color.White
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun BottomAssistancePanel(
    obstacles: List<DetectedObstacle>,
    isDebugViewEnabled: Boolean,
    isAutoFlashEnabled: Boolean,
    onToggleDebugView: () -> Unit,
    onToggleAutoFlash: () -> Unit,
    onSimulate: (HazardSeverity, String, String?, Boolean, Boolean, Boolean, Boolean) -> Unit
) {
    var showSimulator by remember { mutableStateOf(false) }

    Surface(
        color = HighContrastSurface.copy(alpha = 0.95f),
        shape = RoundedCornerShape(20.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            // Detected Obstacles Clock Radar Strip
            if (obstacles.isNotEmpty()) {
                Text(
                    text = "Obstacles in Camera FOV:",
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    color = HighContrastTextSecondary
                )
                Spacer(modifier = Modifier.height(6.dp))
                LazyRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    items(obstacles) { item ->
                        Surface(
                            color = HighContrastSurfaceElevated,
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Column(modifier = Modifier.padding(8.dp)) {
                                Text(
                                    text = "${item.name} (${item.direction})",
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = SafetyYellow
                                )
                                Text(
                                    text = "${item.proximity} • ${item.elevation}",
                                    fontSize = 11.sp,
                                    color = HighContrastTextPrimary
                                )
                            }
                        }
                    }
                }
                Spacer(modifier = Modifier.height(10.dp))
            }

            // Debug View, Auto-Flash (for external light accessory), & Simulator Toggle Row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Button(
                    onClick = onToggleDebugView,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (isDebugViewEnabled) SafeGreen.copy(alpha = 0.22f) else HighContrastSurfaceElevated
                    ),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("toggle_debug_button")
                ) {
                    Icon(
                        imageVector = Icons.Default.BugReport,
                        contentDescription = if (isDebugViewEnabled) "Hide debug contour view" else "Show debug contour view",
                        tint = if (isDebugViewEnabled) SafeGreen else HighContrastTextSecondary,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(
                        text = if (isDebugViewEnabled) "Debug: ON" else "Debug: OFF",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        color = if (isDebugViewEnabled) SafeGreen else HighContrastTextPrimary
                    )
                }

                Button(
                    onClick = onToggleAutoFlash,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (isAutoFlashEnabled) SafetyYellow.copy(alpha = 0.22f) else HighContrastSurfaceElevated
                    ),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp)
                        .testTag("toggle_auto_flash_button")
                ) {
                    Icon(
                        imageVector = if (isAutoFlashEnabled) Icons.Default.FlashAuto else Icons.Default.FlashOff,
                        contentDescription = if (isAutoFlashEnabled) {
                            "Auto flash enabled. Tap to turn off for external light"
                        } else {
                            "Auto flash disabled for external light. Tap to re-enable"
                        },
                        tint = if (isAutoFlashEnabled) SafetyYellow else HighContrastTextSecondary,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(
                        text = if (isAutoFlashEnabled) "Flash: Auto" else "Flash: Off",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        color = if (isAutoFlashEnabled) SafetyYellow else HighContrastTextPrimary
                    )
                }

                Button(
                    onClick = { showSimulator = !showSimulator },
                    colors = ButtonDefaults.buttonColors(containerColor = HighContrastSurfaceElevated),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 6.dp),
                    modifier = Modifier
                        .weight(0.85f)
                        .height(48.dp)
                        .testTag("toggle_simulator_button")
                ) {
                    Text(
                        text = if (showSimulator) "Hide" else "Tests",
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        color = CyberCyan
                    )
                }
            }

            // Hazard Simulator Drawer
            AnimatedVisibility(visible = showSimulator) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 10.dp)
                ) {
                    Text(
                        text = "Safety Test Scenarios (Instant Alarm & Haptic Verification):",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        color = SafetyYellow
                    )
                    Spacer(modifier = Modifier.height(8.dp))

                    // Row 1: Critical Fall Hazards & Potholes
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        // Scenario 1: Downward Stairs
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.IMMINENT_DANGER,
                                    "STOP! Possible downward stairs, near ahead.",
                                    "STOP! Possible downward stairs, near ahead.",
                                    true,
                                    false,
                                    false,
                                    false
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = DangerRed),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_stairs_down_button")
                        ) {
                            Text("Stairs Down", fontSize = 10.sp, color = Color.White)
                        }

                        // Scenario 2: Ground Hazard / Hole
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.IMMINENT_DANGER,
                                    "STOP! Possible ground hazard, near ahead.",
                                    "STOP! Possible ground hazard, near ahead.",
                                    false,
                                    false,
                                    false,
                                    true
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = DangerRed),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_pothole_button")
                        ) {
                            Text("Ground", fontSize = 10.sp, color = Color.White)
                        }

                        // Scenario 3: Eye-Level Hazard
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.IMMINENT_DANGER,
                                    "STOP! Possible eye-level hazard, near ahead.",
                                    "STOP! Possible eye-level hazard, near ahead.",
                                    false,
                                    false,
                                    false,
                                    false
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = DangerRed),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_dropoff_button")
                        ) {
                            Text("Eye-Level", fontSize = 10.sp, color = Color.White)
                        }
                    }

                    Spacer(modifier = Modifier.height(6.dp))

                    // Row 2: Knee, Overhead, Clear Path
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        // Scenario 4: Knee Hazard
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.CAUTION,
                                    "Possible knee hazard, near slightly left.",
                                    "Possible knee hazard, near slightly left.",
                                    false,
                                    false,
                                    false,
                                    false
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = CautionAmber),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_stairs_up_button")
                        ) {
                            Text("Knee", fontSize = 10.sp, color = Color.Black)
                        }

                        // Scenario 5: Overhead Hazard
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.CAUTION,
                                    "Possible overhead hazard, near ahead.",
                                    "Possible overhead hazard, near ahead.",
                                    false,
                                    false,
                                    false,
                                    false
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = CautionAmber),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_caution_button")
                        ) {
                            Text("Obstacle", fontSize = 10.sp, color = Color.Black)
                        }

                        // Scenario 6: Clear Path (Quiet-by-Default)
                        Button(
                            onClick = {
                                onSimulate(
                                    HazardSeverity.SAFE,
                                    "Open sidewalk path",
                                    null, // Silent under Quiet-by-Default!
                                    false,
                                    false,
                                    false,
                                    false
                                )
                            },
                            colors = ButtonDefaults.buttonColors(containerColor = SafeGreen),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .testTag("sim_safe_button")
                        ) {
                            Text("Clear", fontSize = 10.sp, color = Color.Black)
                        }
                    }
                }
            }
        }
    }
}
