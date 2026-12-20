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
import net.russiandocs.docproc.pipeline.LinkedDocuments
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import net.russiandocs.docproc.registration.ReadStampEntry
import net.russiandocs.docproc.registration.RegistrationPageReader
import java.util.Collections
import java.util.IdentityHashMap

/**
 * Holds scan UI state, preview bitmap, and active [Recognizer] across configuration changes
 * (screen rotation, dark/light theme switch) so users never lose an in-progress or completed scan.
 */
class ScannerViewModel(application: Application) : AndroidViewModel(application) {

    var uiState by mutableStateOf<ScannerUiState>(ScannerUiState.Home)
        private set

    var pendingLinkBase by mutableStateOf<ScanSuccessState?>(null)
        private set

    var statusNotice by mutableStateOf<String?>(null)
        private set

    var selectedProfile by mutableStateOf(PerformanceProfile.AUTO)
    var showDiagnostics by mutableStateOf(false)

    private var recognizer: Recognizer? = null
    private var registrationReader: RegistrationPageReader? = null
    private var recognizerKey: String = ""
    private var activeJob: Job? = null
    private val bitmapLock = Any()
    private val managedBitmaps: MutableSet<Bitmap> = Collections.newSetFromMap(IdentityHashMap())

    fun consumeStatusNotice() {
        statusNotice = null
    }

    fun startLinkingCompanion() {
        val current = (uiState as? ScannerUiState.Result)?.data ?: return
        if (current.linkedSide != null) return
        if (DocFormatting.addCompanionButtonLabel(current.docType) == null) return
        activeJob?.cancel()
        pendingLinkBase = current
        uiState = ScannerUiState.Home
    }

    fun cancelLinking() {
        val base = pendingLinkBase ?: return
        activeJob?.cancel()
        pendingLinkBase = null
        uiState = ScannerUiState.Result(base)
        pruneOrphanedBitmaps()
    }

    fun recognizeUriForLinking(uri: Uri) {
        val current = (uiState as? ScannerUiState.Result)?.data
        if (current != null && current.linkedSide == null && DocFormatting.addCompanionButtonLabel(current.docType) != null) {
            pendingLinkBase = current
        }
        recognizeUri(uri)
    }

    fun updateField(key: String, updatedValue: String) {
        val resultState = uiState as? ScannerUiState.Result ?: return
        val newFields = LinkedHashMap(resultState.data.fields)
        newFields[key] = updatedValue
        uiState = ScannerUiState.Result(resultState.data.copy(fields = newFields))
    }

    fun resetToHome() {
        activeJob?.cancel()
        pendingLinkBase = null
        uiState = ScannerUiState.Home
        pruneOrphanedBitmaps()
    }

    fun recognizeUri(uri: Uri) {
        viewModelScope.launch {
            val bytes = withContext(Dispatchers.IO) {
                runCatching {
                    getApplication<Application>().contentResolver.openInputStream(uri)?.use { it.readBytes() }
                }.getOrNull()
            }
            if (bytes == null) {
                val base = pendingLinkBase
                if (base != null) {
                    pendingLinkBase = null
                    uiState = ScannerUiState.Result(base)
                    statusNotice = "Не удалось открыть файл второй стороны"
                    pruneOrphanedBitmaps()
                } else {
                    uiState = ScannerUiState.Unrecognized(
                        title = "Не удалось открыть файл",
                        message = "Выберите другое изображение из галереи или сделайте снимок камерой.",
                    )
                }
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
                val base = pendingLinkBase
                if (base != null) {
                    pendingLinkBase = null
                    uiState = ScannerUiState.Result(base)
                    statusNotice = "Демо-файл второй стороны не найден"
                    pruneOrphanedBitmaps()
                } else {
                    uiState = ScannerUiState.Unrecognized(
                        title = "Демо-файл не найден",
                        message = "Встроенный образец $assetPath отсутствует в этой сборке.",
                    )
                }
            } else {
                recognizeBytes(bytes)
            }
        }
    }

    fun recognizeBytes(rawBytes: ByteArray) {
        activeJob?.cancel()
        val baseToLink = pendingLinkBase

        val appCtx = getApplication<Application>()
        val resolved = DeviceProfileResolver.resolve(appCtx, selectedProfile)
        val inputThumb = decodeThumbnail(rawBytes)
        registerBitmap(inputThumb)

        val tStartNs = System.nanoTime()
        uiState = ScannerUiState.Processing(
            stageLabel = "Подготовка офлайн-движка...",
            progress = 0.08f,
            elapsedSec = 0.0,
            previewBitmap = inputThumb,
        )
        pruneOrphanedBitmaps(extraKeep = inputThumb)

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
                val (nextState, notice) = withContext(Dispatchers.Default) {
                    NativeLibraries.load()
                    val setup = AndroidAssetsSetup.prepare(appCtx, useMmap = true)

                    val desiredKey = resolved.cacheKey
                    val rec = if (recognizer != null && recognizerKey == desiredKey) {
                        recognizer!!
                    } else {
                        recognizer?.close()
                        registrationReader?.close()
                        registrationReader = null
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

                    fun getRegReader(): RegistrationPageReader =
                        registrationReader ?: RegistrationPageReader(
                            modelsRoot = AndroidRuntimeConfig.modelsRoot,
                            device = Device.CPU,
                            threads = 2,
                            staged = resolved.sessionPolicy == net.russiandocs.android.engine.SessionPolicy.STAGED,
                        ).also { registrationReader = it }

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
                            var effectiveDocType = res.docType
                            var effectiveConf = res.docConfidence
                            val finalFields = LinkedHashMap(res.ocr)
                            val finalNormalized = HashMap(res.ocrNormalized)
                            var stamps: List<ReadStampEntry> = emptyList()

                            val isRegPage = effectiveDocType == "INTPASSPORTADDR_ALL"
                            val canReadStamps = RegistrationPageReader.isAvailable(AndroidRuntimeConfig.modelsRoot)

                            if (canReadStamps && (isRegPage || effectiveDocType == "NONE")) {
                                val regReader = getRegReader()
                                val targetCanvas = if (isRegPage) (res.canvas ?: img) else img
                                val shouldRead = if (isRegPage) {
                                    true
                                } else {
                                    regReader.bestStampConfidence(img) >= RegistrationPageReader.STAMP_CONF_FALLBACK
                                }
                                if (shouldRead) {
                                    viewModelScope.launch(Dispatchers.Main.immediate) {
                                        val cur = uiState
                                        if (cur is ScannerUiState.Processing) {
                                            uiState = cur.copy(
                                                stageLabel = "Чтение штампов регистрации (StampOCR v4)...",
                                                progress = 0.88f,
                                            )
                                        }
                                    }
                                    val regReading = regReader.readCanvas(targetCanvas)
                                    stamps = regReading.stamps
                                    if (stamps.isNotEmpty()) {
                                        if (effectiveDocType == "NONE") {
                                            effectiveDocType = "INTPASSPORTADDR_ALL"
                                            effectiveConf = stamps.maxOf { it.confidence }
                                        }
                                        val primary = stamps.firstOrNull { it.current } ?: stamps.first()
                                        populateStampFields(primary, finalFields, finalNormalized)
                                    }
                                }
                            }

                            val runMs = (System.nanoTime() - tRun0) / 1e6
                            val mem = MemorySnapshot.capture()
                            val canvasPreview = (res.canvas ?: img).let { AndroidImageCodec.toPreviewBitmap(it) }
                            registerBitmap(canvasPreview)
                            val newPreview = canvasPreview ?: inputThumb

                            if (effectiveDocType == "NONE" || (finalFields.isEmpty() && stamps.isEmpty())) {
                                if (baseToLink != null) {
                                    ScannerUiState.Result(baseToLink) to
                                        "Вторая сторона не распознана — попробуйте снять чётче"
                                } else {
                                    ScannerUiState.Unrecognized(
                                        title = "Документ не распознан",
                                        message = "Попробуйте убрать блики, положить документ на контрастный фон и сфотографировать целиком.",
                                        previewBitmap = newPreview,
                                    ) to null
                                }
                            } else if (baseToLink != null && !LinkedDocuments.canLink(baseToLink.docType, effectiveDocType)) {
                                ScannerUiState.Result(baseToLink) to
                                    "Отсканирован «${DocFormatting.docTitle(effectiveDocType)}» — нельзя связать с «${DocFormatting.docTitle(baseToLink.docType)}»"
                            } else if (baseToLink != null) {
                                val baseIsPrimary = LinkedDocuments.isPrimarySide(baseToLink.docType)
                                val merge = LinkedDocuments.mergeMaps(
                                    primaryDocType = baseToLink.docType,
                                    primaryFields = baseToLink.fields,
                                    primaryNormalized = baseToLink.normalizedDates,
                                    primaryChecks = baseToLink.fieldChecks,
                                    primaryLeasing = if (baseToLink.leasingDetected) mapOf("leasing" to true) else null,
                                    secondaryDocType = effectiveDocType,
                                    secondaryFields = finalFields,
                                    secondaryNormalized = finalNormalized,
                                    secondaryChecks = HashMap(res.fieldChecks),
                                    secondaryLeasing = res.leasing,
                                )
                                val primaryConf = if (baseIsPrimary) baseToLink.confidence else effectiveConf
                                val primaryPreview = if (baseIsPrimary) baseToLink.previewBitmap else newPreview
                                val primaryGate = if (baseIsPrimary) baseToLink.qualityGate else res.qualityGate
                                val secondaryConf = if (baseIsPrimary) effectiveConf else baseToLink.confidence
                                val secondaryPreview = if (baseIsPrimary) newPreview else baseToLink.previewBitmap
                                val secondaryGate = if (baseIsPrimary) res.qualityGate else baseToLink.qualityGate
                                val mergedStamps = when {
                                    baseToLink.docType.startsWith("INTPASSPORTADDR") && baseToLink.stamps.isNotEmpty() -> baseToLink.stamps
                                    effectiveDocType.startsWith("INTPASSPORTADDR") && stamps.isNotEmpty() -> stamps
                                    baseToLink.stamps.isNotEmpty() -> baseToLink.stamps
                                    else -> stamps
                                }
                                val merged = ScanSuccessState(
                                    docType = merge.primaryDocType,
                                    confidence = primaryConf,
                                    fields = merge.fields,
                                    normalizedDates = merge.normalized,
                                    fieldChecks = merge.fieldChecks,
                                    quality = if (baseIsPrimary) baseToLink.quality else LinkedHashMap(res.quality),
                                    qualityGate = primaryGate,
                                    leasingDetected = merge.leasing?.get("leasing") == true,
                                    stamps = mergedStamps,
                                    previewBitmap = primaryPreview,
                                    linkedSide = LinkedSideInfo(
                                        docType = merge.secondaryDocType,
                                        confidence = secondaryConf,
                                        previewBitmap = secondaryPreview,
                                        qualityGate = secondaryGate,
                                        licenceNumberMatch = merge.licenceNumberMatch,
                                    ),
                                    runMs = baseToLink.runMs + runMs,
                                    peakPssMb = maxOf(baseToLink.peakPssMb, mem.totalPssMb),
                                    extractedMb = maxOf(baseToLink.extractedMb, setup.extractedBytes / (1024.0 * 1024.0)),
                                )
                                ScannerUiState.Result(merged) to
                                    "Стороны объединены: ${DocFormatting.linkedDocTitle(merged.docType, merged.linkedSide?.docType)}"
                            } else {
                                ScannerUiState.Result(
                                    ScanSuccessState(
                                        docType = effectiveDocType,
                                        confidence = effectiveConf,
                                        fields = finalFields,
                                        normalizedDates = finalNormalized,
                                        fieldChecks = HashMap(res.fieldChecks),
                                        quality = LinkedHashMap(res.quality),
                                        qualityGate = res.qualityGate,
                                        leasingDetected = res.leasing?.get("leasing") == true,
                                        stamps = stamps,
                                        previewBitmap = newPreview,
                                        runMs = runMs,
                                        peakPssMb = mem.totalPssMb,
                                        extractedMb = setup.extractedBytes / (1024.0 * 1024.0),
                                    ),
                                ) to null
                            }
                        }
                    } finally {
                        img.zeroAndClose()
                    }
                }
                pendingLinkBase = null
                uiState = nextState
                if (notice != null) {
                    statusNotice = notice
                }
                pruneOrphanedBitmaps()
            } catch (_: CancellationException) {
                rawBytes.fill(0)
            } catch (err: Throwable) {
                rawBytes.fill(0)
                if (baseToLink != null) {
                    pendingLinkBase = null
                    uiState = ScannerUiState.Result(baseToLink)
                    statusNotice = "Вторая сторона не распознана — попробуйте снять чётче"
                } else {
                    uiState = ScannerUiState.Unrecognized(
                        title = "Ошибка распознавания",
                        message = err.message ?: "Не удалось обработать изображение.",
                        previewBitmap = inputThumb,
                    )
                }
                pruneOrphanedBitmaps()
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

    private fun registerBitmap(bitmap: Bitmap?) {
        if (bitmap == null || bitmap.isRecycled) return
        synchronized(bitmapLock) {
            managedBitmaps.add(bitmap)
        }
    }

    private fun collectActiveBitmaps(extraKeep: Bitmap? = null): Set<Bitmap> {
        val active: MutableSet<Bitmap> = Collections.newSetFromMap(IdentityHashMap())
        if (extraKeep != null) active.add(extraKeep)
        pendingLinkBase?.let { base ->
            base.previewBitmap?.let { active.add(it) }
            base.linkedSide?.previewBitmap?.let { active.add(it) }
        }
        when (val s = uiState) {
            is ScannerUiState.Processing -> s.previewBitmap?.let { active.add(it) }
            is ScannerUiState.Result -> {
                s.data.previewBitmap?.let { active.add(it) }
                s.data.linkedSide?.previewBitmap?.let { active.add(it) }
            }
            is ScannerUiState.Unrecognized -> s.previewBitmap?.let { active.add(it) }
            is ScannerUiState.Home -> Unit
        }
        return active
    }

    private fun pruneOrphanedBitmaps(extraKeep: Bitmap? = null) {
        val active = collectActiveBitmaps(extraKeep)
        val orphaned = synchronized(bitmapLock) {
            val stale = managedBitmaps.filter { it !in active }
            managedBitmaps.removeAll(stale.toSet())
            stale
        }
        if (orphaned.isEmpty()) return
        viewModelScope.launch(Dispatchers.Main) {
            delay(200)
            val stillActive = collectActiveBitmaps()
            for (bmp in orphaned) {
                if (bmp !in stillActive && !bmp.isRecycled) {
                    bmp.recycle()
                }
            }
        }
    }

    private fun recycleAllManagedBitmaps() {
        val all = synchronized(bitmapLock) {
            val copy = managedBitmaps.toList()
            managedBitmaps.clear()
            copy
        }
        for (bmp in all) {
            if (!bmp.isRecycled) bmp.recycle()
        }
    }

    private fun populateStampFields(
        stamp: ReadStampEntry,
        outFields: LinkedHashMap<String, String>,
        outNormalized: HashMap<String, String>,
    ) {
        stamp.fields["date"]?.takeIf { it.isNotBlank() }?.let { rawDate ->
            outFields["Reg_date"] = rawDate
            stamp.canonicalDate?.let { outNormalized["Reg_date"] = it }
        }
        stamp.fields["addr_line"]?.takeIf { it.isNotBlank() }?.let { outFields["Address"] = it }
        stamp.fields["house"]?.takeIf { it.isNotBlank() }?.let { outFields["House_number"] = it }
        stamp.fields["korp"]?.takeIf { it.isNotBlank() }?.let { outFields["Korp_number"] = it }
        stamp.fields["flat"]?.takeIf { it.isNotBlank() }?.let { outFields["Apartment_number"] = it }
        stamp.fields["code"]?.takeIf { it.isNotBlank() }?.let { outFields["Issue_organisation_code"] = it }
        stamp.fields["issuer_line"]?.takeIf { it.isNotBlank() }?.let { outFields["Issue_organization_ru"] = it }
    }

    override fun onCleared() {
        super.onCleared()
        activeJob?.cancel()
        recognizer?.close()
        recognizer = null
        registrationReader?.close()
        registrationReader = null
        recycleAllManagedBitmaps()
    }
}
