package net.russiandocs.android.scanner

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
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
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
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
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class CameraCaptureController {
    internal var captureAction: (() -> Unit)? = null

    fun takePhoto() {
        captureAction?.invoke()
    }
}

@Composable
fun DocumentCameraCard(
    hasCameraPermission: Boolean,
    isCapturing: Boolean,
    controller: CameraCaptureController,
    onRequestPermission: () -> Unit,
    onPhotoCaptured: (ByteArray) -> Unit,
    onCameraError: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var torchEnabled by remember { mutableStateOf(false) }
    var hasFlash by remember { mutableStateOf(false) }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var cameraRef by remember { mutableStateOf<Camera?>(null) }
    var focusTapOffset by remember { mutableStateOf<Offset?>(null) }

    LaunchedEffect(focusTapOffset) {
        if (focusTapOffset != null) {
            delay(900)
            focusTapOffset = null
        }
    }

    val executor = remember { Executors.newSingleThreadExecutor() }
    DisposableEffect(Unit) {
        onDispose { executor.shutdown() }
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
                            val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, imageCapture)
                            cameraRef = cam
                            hasFlash = cam.cameraInfo.hasFlashUnit()
                        } catch (t: Throwable) {
                            cameraError = "Камера недоступна на этом устройстве"
                        }
                    },
                    ContextCompat.getMainExecutor(context),
                )
            }

            DisposableEffect(imageCapture) {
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
                onDispose { controller.captureAction = null }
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
            // Top hint pill & flash toggle
            Surface(
                color = Color.Black.copy(alpha = 0.48f),
                shape = RoundedCornerShape(50),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(14.dp),
            ) {
                Text(
                    text = if (isCapturing) "Снимаю..." else "Документ целиком · любой поворот",
                    style = MaterialTheme.typography.labelMedium,
                    color = Color.White,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                )
            }

            if (hasFlash) {
                IconButton(
                    onClick = {
                        torchEnabled = !torchEnabled
                        cameraRef?.cameraControl?.enableTorch(torchEnabled)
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
