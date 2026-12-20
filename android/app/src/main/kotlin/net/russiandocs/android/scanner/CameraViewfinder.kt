package net.russiandocs.android.scanner

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.delay
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

internal enum class LivePreviewHint(val label: String, val isReady: Boolean) {
    TOO_DARK("Темно", isReady = false),
    LOW_SHARPNESS("Наведите фокус", isReady = false),
    READY("Готово к съёмке", isReady = true),
}

internal fun classifyPreviewLuma(meanY: Double, meanAbsLap: Double): LivePreviewHint = when {
    meanY < 45.0 -> LivePreviewHint.TOO_DARK
    meanAbsLap < 3.5 -> LivePreviewHint.LOW_SHARPNESS
    else -> LivePreviewHint.READY
}

/**
 * Lightweight Layer 0 center-50% Y-plane sampler (~0.2-0.5 ms per call):
 * computes mean luminance and immediate-neighbor Laplacian energy on a strided grid.
 */
internal fun analyzePreviewYPlane(
    yBuffer: ByteBuffer,
    width: Int,
    height: Int,
    rowStride: Int,
    pixelStride: Int,
): LivePreviewHint {
    if (width < 8 || height < 8 || rowStride <= 0 || pixelStride <= 0) {
        return LivePreviewHint.LOW_SHARPNESS
    }
    val x0 = (width / 4).coerceAtLeast(1)
    val x1 = (width * 3 / 4).coerceAtMost(width - 2)
    val y0 = (height / 4).coerceAtLeast(1)
    val y1 = (height * 3 / 4).coerceAtMost(height - 2)
    if (x1 <= x0 || y1 <= y0) return LivePreviewHint.LOW_SHARPNESS

    val stepX = ((x1 - x0) / 64).coerceAtLeast(2)
    val stepY = ((y1 - y0) / 64).coerceAtLeast(2)
    val basePos = yBuffer.position()
    val limit = yBuffer.limit()

    fun sample(x: Int, y: Int): Int {
        val idx = basePos + y * rowStride + x * pixelStride
        return if (idx in 0 until limit) yBuffer.get(idx).toInt() and 0xFF else 0
    }

    var sumY = 0L
    var sumLap = 0L
    var count = 0L
    var y = y0
    while (y < y1) {
        var x = x0
        while (x < x1) {
            val c = sample(x, y)
            val l = sample(x - 1, y)
            val r = sample(x + 1, y)
            val u = sample(x, y - 1)
            val d = sample(x, y + 1)
            sumY += c
            sumLap += abs(4 * c - l - r - u - d)
            count++
            x += stepX
        }
        y += stepY
    }
    if (count == 0L) return LivePreviewHint.LOW_SHARPNESS
    return classifyPreviewLuma(sumY.toDouble() / count, sumLap.toDouble() / count)
}

class CameraCaptureController {
    internal var captureAction: (() -> Unit)? = null
    internal var activePadAction: (() -> Unit)? = null
    internal var capturePadSampleAction: ((String) -> Unit)? = null

    fun takePhoto() {
        captureAction?.invoke()
    }

    fun runActivePadTest() {
        activePadAction?.invoke()
    }

    fun capturePadSample(label: String) {
        capturePadSampleAction?.invoke(label)
    }
}

@OptIn(ExperimentalCamera2Interop::class)
private class CameraXActivePadHardware(
    private val camera: Camera,
) : ActivePadHardware {
    @Volatile
    private var lockedExpNs: Long? = null
    @Volatile
    private var lockedIso: Int? = null
    @Volatile
    private var torchRequested: Boolean = false

    override val hasFlashUnit: Boolean
        get() = camera.cameraInfo.hasFlashUnit()

    private fun applyManualOptions(): Boolean {
        val exp = lockedExpNs ?: return false
        val iso = lockedIso ?: return false
        return runCatching {
            val c2 = Camera2CameraControl.from(camera.cameraControl)
            val opts = CaptureRequestOptions.Builder()
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                .setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                .setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, iso)
                .setCaptureRequestOption(CaptureRequest.CONTROL_POST_RAW_SENSITIVITY_BOOST, 100)
                .setCaptureRequestOption(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_FAST)
                .setCaptureRequestOption(
                    CaptureRequest.FLASH_MODE,
                    if (torchRequested) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF,
                )
                .build()
            c2.setCaptureRequestOptions(opts)
            true
        }.getOrDefault(false)
    }

    override fun setTorch(enabled: Boolean) {
        torchRequested = enabled
        if (lockedExpNs != null && lockedIso != null) {
            // Under CONTROL_AE_MODE_OFF, Camera2 drives LED exclusively via CaptureRequest.FLASH_MODE
            applyManualOptions()
        } else {
            camera.cameraControl.enableTorch(enabled)
        }
    }

    override fun setAeLock(locked: Boolean) {
        runCatching {
            val c2 = Camera2CameraControl.from(camera.cameraControl)
            if (locked) {
                val opts = CaptureRequestOptions.Builder()
                    .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, true)
                    .build()
                c2.setCaptureRequestOptions(opts)
            } else {
                c2.clearCaptureRequestOptions()
            }
        }
    }

    override fun lockManualExposure(exposureTimeNs: Long, iso: Int): Boolean {
        lockedExpNs = exposureTimeNs
        lockedIso = iso
        return applyManualOptions()
    }

    override fun clearExposureOverride() {
        lockedExpNs = null
        lockedIso = null
        torchRequested = false
        runCatching {
            Camera2CameraControl.from(camera.cameraControl).clearCaptureRequestOptions()
        }
        runCatching {
            camera.cameraControl.enableTorch(false)
        }
    }
}

private data class Camera2FrameMeta(
    val sensorTimestampNs: Long,
    val exposureTimeNs: Long?,
    val iso: Int?,
    val flashFired: Boolean?,
)

private class Camera2ExposureRing {
    private val lock = Any()
    private val ring = Array<Camera2FrameMeta?>(12) { null }
    private var cursor = 0
    @Volatile
    private var latest: Camera2FrameMeta? = null

    fun record(sensorTsNs: Long, expNs: Long?, iso: Int?, flashFired: Boolean?) {
        val m = Camera2FrameMeta(sensorTsNs, expNs, iso, flashFired)
        latest = m
        synchronized(lock) {
            ring[cursor] = m
            cursor = (cursor + 1) % ring.size
        }
    }

    fun lookup(proxyTimestampNs: Long): Camera2FrameMeta? {
        synchronized(lock) {
            var best: Camera2FrameMeta? = null
            var bestDelta = Long.MAX_VALUE
            for (item in ring) {
                if (item == null) continue
                val d = abs(item.sensorTimestampNs - proxyTimestampNs)
                if (d < bestDelta) {
                    bestDelta = d
                    best = item
                }
            }
            if (best != null && bestDelta <= 100_000_000L) return best
        }
        return latest
    }
}

@OptIn(ExperimentalCamera2Interop::class)
@Composable
fun DocumentCameraCard(
    hasCameraPermission: Boolean,
    isCapturing: Boolean,
    controller: CameraCaptureController,
    onRequestPermission: () -> Unit,
    onPhotoCaptured: (ByteArray) -> Unit,
    onCameraError: (String) -> Unit,
    showAdminPadTest: Boolean = false,
    onActivePadResult: (ActivePadResult) -> Unit = {},
    onPadSampleSaved: (SavedPadSample) -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var torchEnabled by remember { mutableStateOf(false) }
    var hasFlash by remember { mutableStateOf(false) }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var cameraRef by remember { mutableStateOf<Camera?>(null) }
    var focusTapOffset by remember { mutableStateOf<Offset?>(null) }
    var liveHint by remember { mutableStateOf<LivePreviewHint?>(null) }
    var padRunning by remember { mutableStateOf(false) }
    val activePadRef = remember { AtomicReference<ActivePadStateMachine?>(null) }
    val pendingPadSampleRef = remember { AtomicReference<Pair<String, ByteArray>?>(null) }

    LaunchedEffect(focusTapOffset) {
        if (focusTapOffset != null) {
            delay(900)
            focusTapOffset = null
        }
    }

    val executor = remember { Executors.newSingleThreadExecutor() }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val lastAnalysisNs = remember { AtomicLong(0L) }
    val exposureRing = remember { Camera2ExposureRing() }
    DisposableEffect(Unit) {
        onDispose {
            activePadRef.getAndSet(null)?.cancel()
            pendingPadSampleRef.set(null)
            executor.shutdown()
            analysisExecutor.shutdown()
        }
    }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(24.dp))
            .background(Color(0xFF0F161E)),
    ) {
        if (hasCameraPermission && cameraError == null) {
            val previewView = remember {
                PreviewView(context).apply {
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
            }
            val imageCapture = remember {
                ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
            }

            LaunchedEffect(lifecycleOwner) {
                val future = ProcessCameraProvider.getInstance(context)
                future.addListener(
                    {
                        try {
                            val provider = future.get()
                            val preview = Preview.Builder().build().also {
                                it.surfaceProvider = previewView.surfaceProvider
                            }
                            provider.unbindAll()
                            val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) {
                                CameraSelector.DEFAULT_BACK_CAMERA
                            } else {
                                CameraSelector.DEFAULT_FRONT_CAMERA
                            }
                            val analysisBuilder = ImageAnalysis.Builder()
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                            Camera2Interop.Extender(analysisBuilder).setSessionCaptureCallback(
                                object : CameraCaptureSession.CaptureCallback() {
                                    override fun onCaptureCompleted(
                                        session: CameraCaptureSession,
                                        request: CaptureRequest,
                                        result: TotalCaptureResult,
                                    ) {
                                        val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
                                        val exp = result.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                                        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY)
                                        val flashState = result.get(CaptureResult.FLASH_STATE)
                                        val fired = flashState?.let { it == CaptureResult.FLASH_STATE_FIRED }
                                        exposureRing.record(ts, exp, iso, fired)
                                    }
                                },
                            )
                            val imageAnalysis = analysisBuilder
                                .build()
                                .also { analysis ->
                                    analysis.setAnalyzer(analysisExecutor) { proxy ->
                                        try {
                                            val yPlane = proxy.planes.firstOrNull()
                                            val padSm = activePadRef.get()
                                            if (padSm != null && yPlane != null) {
                                                val meta = exposureRing.lookup(proxy.imageInfo.timestamp)
                                                val grid = ActivePadSampler.sampleLumaGrid(
                                                    yPlane = yPlane.buffer.duplicate(),
                                                    width = proxy.width,
                                                    height = proxy.height,
                                                    rowStride = yPlane.rowStride,
                                                    pixelStride = yPlane.pixelStride,
                                                    timestampMs = SystemClock.elapsedRealtime(),
                                                    exposureTimeNs = meta?.exposureTimeNs,
                                                    iso = meta?.iso,
                                                    flashFired = meta?.flashFired,
                                                )
                                                val padResult = padSm.onFrame(grid)
                                                if (padResult != null) {
                                                    activePadRef.compareAndSet(padSm, null)
                                                    val pending = pendingPadSampleRef.getAndSet(null)
                                                    if (pending != null) {
                                                        executor.execute {
                                                            runCatching {
                                                                val root = PadCorpusCollector.defaultRootDir(context)
                                                                PadCorpusCollector.saveSample(
                                                                    rootDir = root,
                                                                    label = pending.first,
                                                                    jpegBytes = pending.second,
                                                                    padResult = padResult,
                                                                )
                                                            }.onSuccess { saved ->
                                                                ContextCompat.getMainExecutor(context).execute {
                                                                    padRunning = false
                                                                    torchEnabled = false
                                                                    onActivePadResult(padResult)
                                                                    onPadSampleSaved(saved)
                                                                }
                                                            }.onFailure { err ->
                                                                ContextCompat.getMainExecutor(context).execute {
                                                                    padRunning = false
                                                                    torchEnabled = false
                                                                    onActivePadResult(padResult)
                                                                    onCameraError("Ошибка сохранения PAD: ${err.message}")
                                                                }
                                                            }
                                                        }
                                                    } else {
                                                        ContextCompat.getMainExecutor(context).execute {
                                                            padRunning = false
                                                            torchEnabled = false
                                                            onActivePadResult(padResult)
                                                        }
                                                    }
                                                }
                                            } else {
                                                val nowNs = System.nanoTime()
                                                val prevNs = lastAnalysisNs.get()
                                                if (nowNs - prevNs >= 330_000_000L && lastAnalysisNs.compareAndSet(prevNs, nowNs)) {
                                                    if (yPlane != null) {
                                                        val hint = analyzePreviewYPlane(
                                                            yBuffer = yPlane.buffer.duplicate(),
                                                            width = proxy.width,
                                                            height = proxy.height,
                                                            rowStride = yPlane.rowStride,
                                                            pixelStride = yPlane.pixelStride,
                                                        )
                                                        ContextCompat.getMainExecutor(context).execute {
                                                            liveHint = hint
                                                        }
                                                    }
                                                }
                                            }
                                        } finally {
                                            proxy.close()
                                        }
                                    }
                                }
                            val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, imageCapture, imageAnalysis)
                            cameraRef = cam
                            hasFlash = cam.cameraInfo.hasFlashUnit()
                        } catch (t: Throwable) {
                            cameraError = "Камера недоступна на этом устройстве"
                        }
                    },
                    ContextCompat.getMainExecutor(context),
                )
            }

            fun triggerActivePadBurst(pendingSample: Pair<String, ByteArray>? = null) {
                val cam = cameraRef ?: return
                if (activePadRef.get() != null) return
                // Ensure baseline starts with torch OFF
                if (torchEnabled) {
                    torchEnabled = false
                    cam.cameraControl.enableTorch(false)
                }
                val sm = ActivePadStateMachine(CameraXActivePadHardware(cam))
                val immediate = sm.start(SystemClock.elapsedRealtime())
                if (immediate != null) {
                    if (pendingSample != null) {
                        executor.execute {
                            runCatching {
                                val root = PadCorpusCollector.defaultRootDir(context)
                                PadCorpusCollector.saveSample(root, pendingSample.first, pendingSample.second, immediate)
                            }.onSuccess { saved ->
                                ContextCompat.getMainExecutor(context).execute {
                                    padRunning = false
                                    onActivePadResult(immediate)
                                    onPadSampleSaved(saved)
                                }
                            }
                        }
                    } else {
                        onActivePadResult(immediate)
                    }
                } else {
                    pendingPadSampleRef.set(pendingSample)
                    padRunning = true
                    activePadRef.set(sm)
                }
            }

            DisposableEffect(imageCapture, cameraRef) {
                controller.activePadAction = { triggerActivePadBurst(null) }
                controller.capturePadSampleAction = { label ->
                    if (!padRunning && activePadRef.get() == null) {
                        padRunning = true
                        if (torchEnabled) {
                            torchEnabled = false
                            cameraRef?.cameraControl?.enableTorch(false)
                        }
                        imageCapture.takePicture(
                            executor,
                            object : ImageCapture.OnImageCapturedCallback() {
                                override fun onCaptureSuccess(image: ImageProxy) {
                                    try {
                                        val bytes = imageProxyToJpegBytes(image)
                                        ContextCompat.getMainExecutor(context).execute {
                                            triggerActivePadBurst(label to bytes)
                                        }
                                    } catch (t: Throwable) {
                                        ContextCompat.getMainExecutor(context).execute {
                                            padRunning = false
                                            onCameraError("Ошибка снимка PAD: ${t.message}")
                                        }
                                    } finally {
                                        image.close()
                                    }
                                }

                                override fun onError(exception: ImageCaptureException) {
                                    ContextCompat.getMainExecutor(context).execute {
                                        padRunning = false
                                        onCameraError("Ошибка снимка PAD: ${exception.message}")
                                    }
                                }
                            },
                        )
                    }
                }
                controller.captureAction = {
                    imageCapture.takePicture(
                        executor,
                        object : ImageCapture.OnImageCapturedCallback() {
                            override fun onCaptureSuccess(image: ImageProxy) {
                                try {
                                    val bytes = imageProxyToJpegBytes(image)
                                    ContextCompat.getMainExecutor(context).execute {
                                        onPhotoCaptured(bytes)
                                    }
                                } catch (t: Throwable) {
                                    ContextCompat.getMainExecutor(context).execute {
                                        onCameraError("Ошибка чтения кадра: ${t.message}")
                                    }
                                } finally {
                                    image.close()
                                }
                            }

                            override fun onError(exception: ImageCaptureException) {
                                ContextCompat.getMainExecutor(context).execute {
                                    onCameraError("Не удалось сделать снимок: ${exception.message}")
                                }
                            }
                        },
                    )
                }
                onDispose {
                    controller.captureAction = null
                    controller.activePadAction = null
                    controller.capturePadSampleAction = null
                }
            }

            AndroidView(
                factory = { previewView },
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(cameraRef) {
                        detectTapGestures { offset ->
                            val cam = cameraRef ?: return@detectTapGestures
                            val point = previewView.meteringPointFactory.createPoint(offset.x, offset.y)
                            val action = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                                .setAutoCancelDuration(3, TimeUnit.SECONDS)
                                .build()
                            cam.cameraControl.startFocusAndMetering(action)
                            focusTapOffset = offset
                        }
                    },
            )
        }

        // Open, orientation-agnostic safe-margin corner brackets + tap-to-focus ring
        FreeFrameOverlay(
            focusPoint = focusTapOffset,
            modifier = Modifier.fillMaxSize(),
        )

        if (!hasCameraPermission || cameraError != null) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Surface(
                    shape = CircleShape,
                    color = Color.White.copy(alpha = 0.12f),
                    modifier = Modifier.size(64.dp),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.CameraAlt,
                            contentDescription = null,
                            tint = Color.White,
                            modifier = Modifier.size(30.dp),
                        )
                    }
                }
                Spacer(Modifier.height(14.dp))
                Text(
                    text = cameraError ?: "Наведите камеру на документ",
                    style = MaterialTheme.typography.titleMedium,
                    color = Color.White,
                    textAlign = TextAlign.Center,
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = if (cameraError != null) {
                        "Можно выбрать фото из галереи или открыть встроенный демо-документ"
                    } else {
                        "Паспорт, СТС, права, СНИЛС или свидетельство — любой поворот, 100% офлайн"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = Color.White.copy(alpha = 0.72f),
                    textAlign = TextAlign.Center,
                )
                if (!hasCameraPermission) {
                    Spacer(Modifier.height(16.dp))
                    FilledTonalButton(onClick = onRequestPermission) {
                        Text("Включить камеру")
                    }
                }
            }
        } else {
            // Top-center live advisory hint pill (never blocks shutter) & flash toggle
            val hint = liveHint
            Surface(
                color = Color.Black.copy(alpha = 0.52f),
                shape = RoundedCornerShape(50),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 14.dp, start = 58.dp, end = 58.dp),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (!isCapturing && hint != null) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(
                                    if (hint.isReady) Color(0xFF4ADE80) else Color(0xFFFFC107),
                                ),
                        )
                        Spacer(Modifier.width(6.dp))
                    }
                    Text(
                        text = when {
                            isCapturing -> "Снимаю..."
                            hint != null -> hint.label
                            else -> "Документ целиком · любой поворот"
                        },
                        style = MaterialTheme.typography.labelMedium,
                        color = Color.White,
                    )
                }
            }

            if (showAdminPadTest && hasFlash) {
                Surface(
                    onClick = { if (!padRunning && !isCapturing) controller.runActivePadTest() },
                    shape = RoundedCornerShape(50),
                    color = if (padRunning) Color(0xFFD97706) else Color.Black.copy(alpha = 0.56f),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(12.dp),
                ) {
                    Text(
                        text = if (padRunning) "PAD…" else "PAD",
                        style = MaterialTheme.typography.labelMedium,
                        color = Color.White,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                    )
                }
            }

            if (hasFlash) {
                IconButton(
                    onClick = {
                        if (!padRunning) {
                            torchEnabled = !torchEnabled
                            cameraRef?.cameraControl?.enableTorch(torchEnabled)
                        }
                    },
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(10.dp)
                        .background(Color.Black.copy(alpha = 0.48f), CircleShape),
                ) {
                    Icon(
                        imageVector = if (torchEnabled) Icons.Rounded.FlashOn else Icons.Rounded.FlashOff,
                        contentDescription = "Вспышка",
                        tint = if (torchEnabled) Color(0xFFFFD54F) else Color.White,
                    )
                }
            }

            // Shutter button at bottom center
            Surface(
                onClick = { if (!isCapturing) controller.takePhoto() },
                shape = CircleShape,
                color = Color.White.copy(alpha = if (isCapturing) 0.5f else 0.96f),
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 16.dp)
                    .size(66.dp)
                    .border(3.dp, Color.White.copy(alpha = 0.45f), CircleShape)
                    .padding(5.dp),
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primary),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        imageVector = Icons.Rounded.CameraAlt,
                        contentDescription = "Снять документ",
                        tint = Color.White,
                        modifier = Modifier.size(26.dp),
                    )
                }
            }
        }
    }
}

/**
 * Wide, orientation-agnostic corner guides near the edges of the viewfinder so both
 * vertical documents (passport spreads, STS, birth certificates) and horizontal cards (DL, SNILS)
 * fit naturally without implying a fixed aspect ratio.
 */
@Composable
private fun FreeFrameOverlay(
    focusPoint: Offset?,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier) {
        val marginX = size.width * 0.06f
        val top = 160f.coerceAtMost(size.height * 0.14f)
        val bottom = (size.height - 235f).coerceAtLeast(size.height * 0.78f)
        val left = marginX
        val right = size.width - marginX

        val cornerLen = 40f
        val stroke = 5.5f
        val bracketColor = Color.White.copy(alpha = 0.72f)

        // Top-left
        drawLine(bracketColor, Offset(left, top + cornerLen), Offset(left, top), stroke, StrokeCap.Round)
        drawLine(bracketColor, Offset(left, top), Offset(left + cornerLen, top), stroke, StrokeCap.Round)
        // Top-right
        drawLine(bracketColor, Offset(right - cornerLen, top), Offset(right, top), stroke, StrokeCap.Round)
        drawLine(bracketColor, Offset(right, top), Offset(right, top + cornerLen), stroke, StrokeCap.Round)
        // Bottom-left
        drawLine(bracketColor, Offset(left, bottom - cornerLen), Offset(left, bottom), stroke, StrokeCap.Round)
        drawLine(bracketColor, Offset(left, bottom), Offset(left + cornerLen, bottom), stroke, StrokeCap.Round)
        // Bottom-right
        drawLine(bracketColor, Offset(right - cornerLen, bottom), Offset(right, bottom), stroke, StrokeCap.Round)
        drawLine(bracketColor, Offset(right, bottom), Offset(right, bottom - cornerLen), stroke, StrokeCap.Round)

        // Tap-to-focus visual ring
        if (focusPoint != null) {
            drawCircle(
                color = Color(0xFF7CC4FA),
                radius = 52f,
                center = focusPoint,
                style = Stroke(width = 4f),
            )
        }
    }
}

private fun imageProxyToJpegBytes(image: ImageProxy): ByteArray {
    if (image.format == ImageFormat.JPEG) {
        val buf = image.planes[0].buffer
        val bytes = ByteArray(buf.remaining())
        buf.get(bytes)
        return bytes
    }
    // Fallback for YUV_420_888
    val yBuffer = image.planes[0].buffer
    val uBuffer = image.planes[1].buffer
    val vBuffer = image.planes[2].buffer
    val ySize = yBuffer.remaining()
    val uSize = uBuffer.remaining()
    val vSize = vBuffer.remaining()
    val nv21 = ByteArray(ySize + uSize + vSize)
    yBuffer.get(nv21, 0, ySize)
    vBuffer.get(nv21, ySize, vSize)
    uBuffer.get(nv21, ySize + vSize, uSize)
    val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
    val out = ByteArrayOutputStream()
    yuv.compressToJpeg(Rect(0, 0, image.width, image.height), 94, out)
    return out.toByteArray()
}
