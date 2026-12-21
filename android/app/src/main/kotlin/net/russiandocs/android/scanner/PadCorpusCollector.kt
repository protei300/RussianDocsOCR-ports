package net.russiandocs.android.scanner

import android.content.Context
import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

data class PadCorpusCounts(
    val genuine: Int,
    val screen: Int,
) {
    val total: Int get() = genuine + screen
}

data class SavedPadSample(
    val dir: File,
    val label: String,
    val jpegBytes: Int,
    val padResult: ActivePadResult,
    val counts: PadCorpusCounts,
)

/**
 * Local offline collector for Week 2 Screen PAD pilot pairs (`genuine` vs `screen`).
 *
 * Stores each capture in app-private external files (`<ext>/pad_corpus/<ts>_<label>_<model>/`)
 * so captures never leak into the public media gallery, require zero extra storage permissions,
 * and can be pulled cleanly over USB via `adb pull`.
 */
object PadCorpusCollector {

    const val LABEL_GENUINE = "genuine"
    const val LABEL_SCREEN = "screen"
    const val CORPUS_DIR_NAME = "pad_corpus"

    fun defaultRootDir(context: Context): File {
        val base = context.getExternalFilesDir(CORPUS_DIR_NAME)
            ?: File(context.filesDir, CORPUS_DIR_NAME)
        if (!base.exists()) base.mkdirs()
        return base
    }

    fun countSamples(rootDir: File): PadCorpusCounts {
        if (!rootDir.isDirectory) return PadCorpusCounts(0, 0)
        var genuine = 0
        var screen = 0
        val children = rootDir.listFiles() ?: return PadCorpusCounts(0, 0)
        for (child in children) {
            if (!child.isDirectory) continue
            val meta = File(child, "meta.json")
            val jpg = File(child, "frame_orig.jpg")
            if (!meta.isFile || !jpg.isFile) continue
            val name = child.name
            when {
                name.contains("_${LABEL_GENUINE}_") || name.endsWith("_$LABEL_GENUINE") -> genuine++
                name.contains("_${LABEL_SCREEN}_") || name.endsWith("_$LABEL_SCREEN") -> screen++
            }
        }
        return PadCorpusCounts(genuine, screen)
    }

    fun saveSample(
        rootDir: File,
        label: String,
        jpegBytes: ByteArray,
        padResult: ActivePadResult,
        deviceManufacturer: String = Build.MANUFACTURER ?: "unknown",
        deviceModel: String = Build.MODEL ?: "unknown",
        androidSdk: Int = Build.VERSION.SDK_INT,
        appVersion: String = BuildConfig.VERSION_NAME,
        nowMs: Long = System.currentTimeMillis(),
    ): SavedPadSample {
        require(label == LABEL_GENUINE || label == LABEL_SCREEN) {
            "Unsupported PAD label: $label"
        }
        if (!rootDir.exists()) rootDir.mkdirs()

        val fmt = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val stamp = fmt.format(Date(nowMs))
        val safeModel = deviceModel.replace(Regex("[^A-Za-z0-9_-]"), "_").take(24).ifBlank { "device" }
        val sampleDir = File(rootDir, "${stamp}_${label}_${safeModel}")
        sampleDir.mkdirs()

        val jpgFile = File(sampleDir, "frame_orig.jpg")
        jpgFile.writeBytes(jpegBytes)

        val isoFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val json = buildMetaJson(
            label = label,
            timestampUtc = isoFmt.format(Date(nowMs)),
            deviceManufacturer = deviceManufacturer,
            deviceModel = deviceModel,
            androidSdk = androidSdk,
            appVersion = appVersion,
            jpegBytes = jpegBytes.size,
            padResult = padResult,
        )
        File(sampleDir, "meta.json").writeText(json, Charsets.UTF_8)

        return SavedPadSample(
            dir = sampleDir,
            label = label,
            jpegBytes = jpegBytes.size,
            padResult = padResult,
            counts = countSamples(rootDir),
        )
    }

    internal fun buildMetaJson(
        label: String,
        timestampUtc: String,
        deviceManufacturer: String,
        deviceModel: String,
        androidSdk: Int,
        appVersion: String,
        jpegBytes: Int,
        padResult: ActivePadResult,
    ): String {
        val sb = StringBuilder(2048)
        sb.append("{\n")
        sb.append("  \"schema\": \"rdocs_pad_sample_v1\",\n")
        sb.append("  \"label\": ").append(q(label)).append(",\n")
        sb.append("  \"timestamp_utc\": ").append(q(timestampUtc)).append(",\n")
        sb.append("  \"device_manufacturer\": ").append(q(deviceManufacturer)).append(",\n")
        sb.append("  \"device_model\": ").append(q(deviceModel)).append(",\n")
        sb.append("  \"android_sdk\": ").append(androidSdk).append(",\n")
        sb.append("  \"app_version\": ").append(q(appVersion)).append(",\n")
        sb.append("  \"jpeg_bytes\": ").append(jpegBytes).append(",\n")
        sb.append("  \"active_pad\": {\n")
        sb.append("    \"status\": ").append(q(padResult.status.name)).append(",\n")
        sb.append("    \"verdict\": ").append(q(padResult.verdict.name)).append(",\n")
        sb.append("    \"reason\": ").append(q(padResult.reason)).append(",\n")
        val m = padResult.metrics
        if (m == null) {
            sb.append("    \"metrics\": null,\n")
        } else {
            sb.append("    \"metrics\": {\n")
            sb.append("      \"duration_ms\": ").append(m.durationMs).append(",\n")
            sb.append("      \"off_off_mad\": ").append(num(m.offOffMad)).append(",\n")
            sb.append("      \"on_on_mad\": ").append(num(m.onOnMad)).append(",\n")
            sb.append("      \"recovery_error\": ").append(num(m.recoveryError)).append(",\n")
            sb.append("      \"torch_delta_luma\": ").append(num(m.torchDeltaLuma)).append(",\n")
            sb.append("      \"torch_snr\": ").append(num(m.torchSnr)).append(",\n")
            sb.append("      \"valid_windows\": ").append(m.validWindows).append(",\n")
            sb.append("      \"total_windows\": ").append(m.totalWindows).append(",\n")
            sb.append("      \"clipped_on_fraction\": ").append(num(m.clippedOnFraction)).append(",\n")
            sb.append("      \"radiance_ratio\": ").append(numOrNull(m.radianceRatio)).append(",\n")
            sb.append("      \"symmetric_radiance_ratio\": ").append(numOrNull(m.symmetricRadianceRatio)).append(",\n")
            sb.append("      \"post_torch_ratio\": ").append(numOrNull(m.postTorchRatio)).append(",\n")
            sb.append("      \"recovery_radiance_ratio\": ").append(numOrNull(m.recoveryRadianceRatio)).append(",\n")
            sb.append("      \"off3_settle_mad\": ").append(numOrNull(m.off3SettleMad)).append(",\n")
            sb.append("      \"gain_ratio_on_off\": ").append(numOrNull(m.gainRatioOnOff)).append(",\n")
            sb.append("      \"exposure_locked\": ").append(m.exposureLocked?.toString() ?: "null").append("\n")
            sb.append("    },\n")
        }
        val b = padResult.burst
        if (b == null) {
            sb.append("    \"burst\": null\n")
        } else {
            sb.append("    \"burst\": {\n")
            sb.append("      \"off1\": ").append(frameJson(b.off1)).append(",\n")
            sb.append("      \"off2\": ").append(frameJson(b.off2)).append(",\n")
            sb.append("      \"on1\": ").append(frameJson(b.on1)).append(",\n")
            sb.append("      \"on2\": ").append(frameJson(b.on2)).append(",\n")
            sb.append("      \"off3\": ").append(frameJson(b.off3)).append("\n")
            sb.append("    }\n")
        }
        sb.append("  }\n")
        sb.append("}\n")
        return sb.toString()
    }

    private fun frameJson(f: LumaGridFrame): String {
        val means = f.windowMean.joinToString(",") { num(it) }
        val clips = f.windowClipped.joinToString(",") { if (it) "1" else "0" }
        return "{\"timestamp_ms\":${f.timestampMs},\"rows\":${f.rows},\"cols\":${f.cols}," +
            "\"exposure_ns\":${f.exposureTimeNs?.toString() ?: "null"}," +
            "\"iso\":${f.iso?.toString() ?: "null"}," +
            "\"flash_fired\":${f.flashFired?.toString() ?: "null"}," +
            "\"window_mean\":[$means],\"window_clipped\":[$clips]}"
    }

    private fun num(v: Double): String =
        if (v.isFinite()) String.format(Locale.US, "%.4f", v) else "null"

    private fun numOrNull(v: Double?): String =
        if (v != null && v.isFinite()) String.format(Locale.US, "%.4f", v) else "null"

    private fun q(s: String): String {
        val escaped = buildString(s.length + 4) {
            append('"')
            for (ch in s) {
                when (ch) {
                    '"' -> append("\\\"")
                    '\\' -> append("\\\\")
                    '\n' -> append("\\n")
                    '\r' -> append("\\r")
                    '\t' -> append("\\t")
                    else -> if (ch.code < 0x20) append(String.format(Locale.US, "\\u%04x", ch.code)) else append(ch)
                }
            }
            append('"')
        }
        return escaped
    }
}
