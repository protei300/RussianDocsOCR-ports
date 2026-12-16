package net.russiandocs.android.scanner

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import net.russiandocs.android.engine.AndroidAssetsSetup
import net.russiandocs.android.engine.AndroidImageCodec
import net.russiandocs.android.engine.AndroidRuntimeConfig
import net.russiandocs.android.engine.DeviceProfileResolver
import net.russiandocs.android.engine.MemorySnapshot
import net.russiandocs.android.engine.PerformanceProfile
import net.russiandocs.android.engine.ProgressStageSink
import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import java.util.concurrent.atomic.AtomicReference

/**
 * Holds scan UI state, preview bitmap, and active [Recognizer] across configuration changes
 * (screen rotation, dark/light theme switch) so users never lose an in-progress or completed scan.
 */
class ScannerViewModel(application: Application) : AndroidViewModel(application) {

    var uiState by mutableStateOf<ScannerUiState>(ScannerUiState.Home)
        private set

    var selectedProfile by mutableStateOf(PerformanceProfile.AUTO)
    var showDiagnostics by mutableStateOf(false)

    private var recognizer: Recognizer? = null
    private var recognizerKey: String = ""
    private var activeJob: Job? = null
    private val currentPreviewBitmap = AtomicReference<Bitmap?>(null)

    fun updateField(key: String, updatedValue: String) {
        val resultState = uiState as? ScannerUiState.Result ?: return
        val newFields = LinkedHashMap(resultState.data.fields)
        newFields[key] = updatedValue
        uiState = ScannerUiState.Result(resultState.data.copy(fields = newFields))
    }

    fun resetToHome() {
        activeJob?.cancel()
        uiState = ScannerUiState.Home
        replacePreviewBitmap(null)
    }

    fun recognizeUri(uri: Uri) {
        viewModelScope.launch {
            val bytes = withContext(Dispatchers.IO) {
                runCatching {
                    getApplication<Application>().contentResolver.openInputStream(uri)?.use { it.readBytes() }
                }.getOrNull()
            }
            if (bytes == null) {
                uiState = ScannerUiState.Unrecognized(
                    title = "Не удалось открыть файл",
                    message = "Выберите другое изображение из галереи или сделайте снимок камерой.",
                )
            } else {
                recognizeBytes(bytes)
            }
        }
    }

    fun recognizeDemoAsset(assetPath: String) {
        viewModelScope.launch {
            val bytes = withContext(Dispatchers.IO) {
                runCatching {
                    getApplication<Application>().assets.open(assetPath).use { it.readBytes() }
                }.getOrNull()
            }
            if (bytes == null) {
                uiState = ScannerUiState.Unrecognized(
                    title = "Демо-файл не найден",
                    message = "Встроенный образец $assetPath отсутствует в этой сборке.",
                )
            } else {
                recognizeBytes(bytes)
            }
        }
    }

    fun recognizeBytes(rawBytes: ByteArray) {
        activeJob?.cancel()
        replacePreviewBitmap(null)

        val appCtx = getApplication<Application>()
        val resolved = DeviceProfileResolver.resolve(appCtx, selectedProfile)
        val inputThumb = decodeThumbnail(rawBytes)
        replacePreviewBitmap(inputThumb)

        val tStartNs = System.nanoTime()
        uiState = ScannerUiState.Processing(
            stageLabel = "Подготовка офлайн-движка...",
            progress = 0.08f,
            elapsedSec = 0.0,
            previewBitmap = inputThumb,
        )

        val tickerJob = viewModelScope.launch {
            while (isActive) {
                delay(150)
                val cur = uiState
                if (cur is ScannerUiState.Processing) {
                    uiState = cur.copy(elapsedSec = (System.nanoTime() - tStartNs) / 1e9)
                } else {
                    break
                }
            }
        }

        activeJob = viewModelScope.launch {
            try {
                val nextState = withContext(Dispatchers.Default) {
                    NativeLibraries.load()
                    val setup = AndroidAssetsSetup.prepare(appCtx, useMmap = true)

                    val desiredKey = resolved.cacheKey
                    val rec = if (recognizer != null && recognizerKey == desiredKey) {
                        recognizer!!
                    } else {
                        recognizer?.close()
                        AndroidRuntimeConfig.resetMetrics()
                        AndroidRuntimeConfig.xnnpackMode = resolved.xnnpackMode
                        AndroidRuntimeConfig.disableCpuMemArena = resolved.disableCpuMemArena
                        Recognizer(
                            device = Device.CPU,
                            intraOpThreads = 2,
                            ocrTier = OcrTier.ACCURATE,
                            detectDocuments = true,
                            sessionPolicy = resolved.sessionPolicy,
                            enablePageRegistration = true,
                            sequentialQuality = true,
                        ).also {
                            recognizer = it
                            recognizerKey = desiredKey
                        }
                    }

                    val sink = ProgressStageSink { _, progress, label ->
                        viewModelScope.launch(Dispatchers.Main.immediate) {
                            val cur = uiState
                            if (cur is ScannerUiState.Processing) {
                                uiState = cur.copy(stageLabel = label, progress = progress)
                            }
                        }
                    }

                    val img = Io.decodeRgb(rawBytes)
                    rawBytes.fill(0)
                    try {
                        val tRun0 = System.nanoTime()
                        rec.run(
                            img,
                            RunOptions(
                                imgSize = 1500,
                                docconf = 0.5,
                                sink = sink,
                                wipeImages = true,
                            ),
                        ).use { res ->
                            val runMs = (System.nanoTime() - tRun0) / 1e6
                            val mem = MemorySnapshot.capture()
                            val canvasPreview = res.canvas?.let { AndroidImageCodec.toPreviewBitmap(it) }

                            if (res.docType == "NONE" || res.ocr.isEmpty()) {
                                ScannerUiState.Unrecognized(
                                    title = "Документ не распознан",
                                    message = "Попробуйте убрать блики, положить документ на контрастный фон и сфотографировать целиком.",
                                    previewBitmap = canvasPreview ?: inputThumb,
                                )
                            } else {
                                if (canvasPreview != null) {
                                    replacePreviewBitmap(canvasPreview)
                                }
                                ScannerUiState.Result(
                                    ScanSuccessState(
                                        docType = res.docType,
                                        confidence = res.docConfidence,
                                        fields = LinkedHashMap(res.ocr),
                                        normalizedDates = HashMap(res.ocrNormalized),
                                        fieldChecks = HashMap(res.fieldChecks),
                                        quality = LinkedHashMap(res.quality),
                                        leasingDetected = res.leasing?.get("leasing") == true,
                                        previewBitmap = canvasPreview ?: inputThumb,
                                        runMs = runMs,
                                        peakPssMb = mem.totalPssMb,
                                        extractedMb = setup.extractedBytes / (1024.0 * 1024.0),
                                    ),
                                )
                            }
                        }
                    } finally {
                        img.zeroAndClose()
                    }
                }
                uiState = nextState
            } catch (_: CancellationException) {
                rawBytes.fill(0)
            } catch (err: Throwable) {
                rawBytes.fill(0)
                uiState = ScannerUiState.Unrecognized(
                    title = "Ошибка распознавания",
                    message = err.message ?: "Не удалось обработать изображение.",
                    previewBitmap = inputThumb,
                )
            } finally {
                tickerJob.cancel()
            }
        }
    }

    private fun decodeThumbnail(bytes: ByteArray): Bitmap? {
        return runCatching {
            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
            var sample = 1
            val maxDim = maxOf(opts.outWidth, opts.outHeight)
            while (maxDim / sample > 800) sample *= 2
            val decOpts = BitmapFactory.Options().apply { inSampleSize = sample }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decOpts)
        }.getOrNull()
    }

    private fun replacePreviewBitmap(next: Bitmap?) {
        val prev = currentPreviewBitmap.getAndSet(next)
        if (prev != null && prev !== next && !prev.isRecycled) {
            viewModelScope.launch(Dispatchers.Main) {
                delay(200)
                if (!prev.isRecycled) prev.recycle()
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        activeJob?.cancel()
        recognizer?.close()
        recognizer = null
        currentPreviewBitmap.getAndSet(null)?.let { if (!it.isRecycled) it.recycle() }
    }
}
