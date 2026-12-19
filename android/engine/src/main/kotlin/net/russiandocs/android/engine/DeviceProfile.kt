package net.russiandocs.android.engine

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import kotlinx.serialization.json.JsonElement
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.pipeline.StageSink
import net.russiandocs.docproc.tensors.NdArray
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc

public enum class PerformanceProfile {
    /** Automatically picks the safest/fastest profile for device RAM (<=4 GB, 6 GB, 8+ GB). */
    AUTO,

    /** Minimum RAM footprint (~560 MB peak, ~280 MB steady): STAGED + CPU + noArena. */
    LOW_RAM,

    /** Balanced (~720 MB peak): STAGED + XNNPACK (detectors) + noArena. */
    BALANCED,

    /** Fastest repeat scans (~1110 MB peak, for 8+ GB devices): LAZY_PINNED + XNNPACK + noArena. */
    FAST,
}

public data class ResolvedRuntimeProfile(
    val selected: PerformanceProfile,
    val effective: PerformanceProfile,
    val sessionPolicy: SessionPolicy,
    val xnnpackMode: XnnpackMode,
    val disableCpuMemArena: Boolean,
    val totalRamGb: Double,
) {
    public val shortLabel: String
        get() = when (effective) {
            PerformanceProfile.LOW_RAM -> "Экономный RAM"
            PerformanceProfile.BALANCED -> "Сбалансированный · XNNPACK"
            PerformanceProfile.FAST -> "Быстрый · XNNPACK"
            PerformanceProfile.AUTO -> "Авто"
        }

    public val cacheKey: String
        get() = "${sessionPolicy.name}|${xnnpackMode.name}|$disableCpuMemArena"
}

public object DeviceProfileResolver {

    public fun totalRamGb(context: Context): Double {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return 4.0
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.totalMem / (1024.0 * 1024.0 * 1024.0)
    }

    public fun resolve(context: Context, requested: PerformanceProfile): ResolvedRuntimeProfile {
        val ramGb = totalRamGb(context)
        val effective = when (requested) {
            PerformanceProfile.AUTO -> when {
                ramGb < 4.5 -> PerformanceProfile.LOW_RAM
                ramGb < 7.5 -> PerformanceProfile.BALANCED
                else -> PerformanceProfile.FAST
            }
            else -> requested
        }
        return when (effective) {
            PerformanceProfile.LOW_RAM -> ResolvedRuntimeProfile(
                selected = requested,
                effective = effective,
                sessionPolicy = SessionPolicy.STAGED,
                xnnpackMode = XnnpackMode.OFF,
                disableCpuMemArena = true,
                totalRamGb = ramGb,
            )
            PerformanceProfile.BALANCED -> ResolvedRuntimeProfile(
                selected = requested,
                effective = effective,
                sessionPolicy = SessionPolicy.STAGED,
                xnnpackMode = XnnpackMode.DETECTORS_ONLY,
                disableCpuMemArena = true,
                totalRamGb = ramGb,
            )
            PerformanceProfile.FAST -> ResolvedRuntimeProfile(
                selected = requested,
                effective = effective,
                sessionPolicy = SessionPolicy.LAZY_PINNED,
                xnnpackMode = XnnpackMode.DETECTORS_ONLY,
                disableCpuMemArena = true,
                totalRamGb = ramGb,
            )
            PerformanceProfile.AUTO -> resolve(context, PerformanceProfile.BALANCED)
        }
    }
}

/**
 * Lightweight [StageSink] that reports pipeline progress without copying pixels on image stages.
 */
public class ProgressStageSink(
    private val onStage: (stageKey: String, progress: Float, label: String) -> Unit,
) : StageSink {

    private var lastReported = ""

    override fun emit(stage: String, payload: JsonElement) {
        val mapped = when {
            stage == "documents" -> 0.14f to "Поиск документа в кадре..."
            stage == "doctype.label" -> 0.28f to "Определение типа и поворота..."
            stage == "quality" -> 0.42f to "Проверка качества и подлинности..."
            stage == "borders.segments" -> 0.56f to "Выравнивание границ документа..."
            stage == "fields.bbox" -> 0.70f to "Поиск текстовых полей..."
            stage.startsWith("words.") -> 0.78f to "Разбиение полей на слова..."
            stage == "quads" -> 0.82f to "Подготовка областей к чтению..."
            stage == "join" || stage.startsWith("ocr.") -> 0.92f to "Распознавание текста (OCR)..."
            stage == "checks" -> 0.98f to "Проверка контрольных сумм..."
            else -> null
        } ?: return

        if (mapped.second != lastReported) {
            lastReported = mapped.second
            onStage(stage, mapped.first, mapped.second)
        }
    }

    override fun emitArray(stage: String, array: NdArray) {}

    // Never call image.toArray() — zero pixel copy overhead in production.
    override fun emitImage(stage: String, image: Image) {}
}

public object AndroidImageCodec {

    /** Converts an RGB [Image] (from `Results.canvas`) to a scaled preview [Bitmap] for UI display. */
    public fun toPreviewBitmap(image: Image, maxLongestSide: Int = 1280): Bitmap? {
        if (image.isEmpty || image.width <= 0 || image.height <= 0) return null
        val src = image.mat
        val w = src.cols()
        val h = src.rows()
        val scale = minOf(1.0, maxLongestSide.toDouble() / maxOf(w, h).toDouble())
        val dstW = maxOf(1, (w * scale).toInt())
        val dstH = maxOf(1, (h * scale).toInt())

        val resized = if (scale < 1.0) {
            Mat().also { Imgproc.resize(src, it, org.opencv.core.Size(dstW.toDouble(), dstH.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA) }
        } else {
            src
        }
        val rgba = Mat()
        return try {
            Imgproc.cvtColor(resized, rgba, Imgproc.COLOR_RGB2RGBA)
            Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888).also { bmp ->
                Utils.matToBitmap(rgba, bmp)
            }
        } finally {
            rgba.release()
            if (resized !== src) resized.release()
        }
    }
}
