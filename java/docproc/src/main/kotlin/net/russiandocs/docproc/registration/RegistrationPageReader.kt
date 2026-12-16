package net.russiandocs.docproc.registration

import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.modules.AddressLinesDetector
import net.russiandocs.docproc.modules.RegistrationStamps
import net.russiandocs.docproc.pipeline.Dates
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.postprocess.ObbBox
import net.russiandocs.docproc.tensors.PyNum
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc

public data class ReadStampEntry(
    /** 1-based spatial index (left page first, top to bottom). */
    val index: Int,
    /** `registered`, `deregistered`, or `unclear`. */
    val kind: String,
    val confidence: Double,
    val fields: Map<String, String>,
    val canonicalDate: String?,
    /** Index of the registration stamp this `deregistered` stamp cancels, if any. */
    val cancels: Int?,
    /** True on the latest uncancelled `registered` stamp. */
    val current: Boolean,
    val quad: List<Pt>?,
)

public data class RegistrationPageReading(
    /** Stamps ordered freshest first (by date when all have dates, else by spatial position). */
    val stamps: List<ReadStampEntry>,
    /** `"date"`, `"position"`, or null when no stamps found. */
    val orderBy: String?,
)

/**
 * High-level reader for all registration stamps on a rectified RGB registration page (or cut-out stamp).
 * Port of the stamp-cutting, reading, ordering and cancellation logic in `service/ml/registration/page.py`.
 */
public class RegistrationPageReader(
    private val modelsRoot: String = ModelPaths.root(),
    private val device: Device = Device.CPU,
    private val threads: Int = 2,
    private val staged: Boolean = false,
    private val spreadAspect: Double = 1.2,
) : AutoCloseable {

    private var _stampDetector: RegistrationStamps? = null
    private var _stampReader: StampReader? = null

    private fun detectStamps(canvasRgb: Image): List<ObbBox> {
        val paths = ModelPaths.load(modelsRoot)
        return if (staged) {
            RegistrationStamps.openOrNull(modelsRoot, paths, device, threads)?.use { it.predict(canvasRgb) }
                ?: emptyList()
        } else {
            val det = _stampDetector
                ?: RegistrationStamps.openOrNull(modelsRoot, paths, device, threads).also { _stampDetector = it }
            det?.predict(canvasRgb) ?: emptyList()
        }
    }

    private fun reader(): StampReader =
        _stampReader ?: StampReader(
            modelsRoot = modelsRoot,
            device = device,
            threads = threads,
            deskew = true,
            staged = staged,
        ).also { _stampReader = it }

    /** Best stamp confidence on [rgb] (used for `NONE` → `stamp_fragment` fallback, threshold 0.92). */
    public fun bestStampConfidence(rgb: Image): Double =
        detectStamps(rgb).maxOfOrNull { it.conf } ?: 0.0

    /**
     * Detects and reads every registration stamp on [canvasRgb], ordering freshest-first
     * and linking `deregistered` → `cancels` + `current`.
     */
    public fun readCanvas(
        canvasRgb: Image,
        toInput: ((List<Pt>) -> List<Pt>?)? = null,
    ): RegistrationPageReading {
        val obbs = detectStamps(canvasRgb)
        if (obbs.isEmpty()) {
            return RegistrationPageReading(emptyList(), null)
        }

        val h = canvasRgb.height
        val w = canvasRgb.width
        val isSpread = w.toDouble() > spreadAspect * h.toDouble()

        val sortedObbs = obbs.sortedWith(
            compareBy(
                { ob -> if (isSpread && ob.cx >= w / 2.0) 1 else 0 },
                { ob -> ob.cy },
                { ob -> ob.cx },
            ),
        )

        // Cut all stamp crops first so staged mode doesn't keep detector + reader open together.
        data class CutStamp(
            val index: Int,
            val kind: String,
            val conf: Double,
            val cropBgr: Image,
            val quad: List<Pt>?,
        )

        val cuts = ArrayList<CutStamp>(sortedObbs.size)
        try {
            for ((idx0, ob) in sortedObbs.withIndex()) {
                val cropRgb = AddressLinesDetector.cropRotated(canvasRgb, ob)
                if (cropRgb.isEmpty) {
                    cropRgb.close()
                    continue
                }
                val bgrMat = Mat()
                val cropBgr = try {
                    Imgproc.cvtColor(cropRgb.mat, bgrMat, Imgproc.COLOR_RGB2BGR)
                    Image.wrap(bgrMat)
                } finally {
                    cropRgb.zeroAndClose()
                }
                val cw = cropBgr.width.toDouble()
                val ch = cropBgr.height.toDouble()
                val cropMap = AddressLinesDetector.cropGeometry(ob)
                val canvasQuad = cropMap.toInput(
                    listOf(Pt(0.0, 0.0), Pt(cw, 0.0), Pt(cw, ch), Pt(0.0, ch)),
                )
                val finalQuad = if (toInput != null && canvasQuad != null) toInput(canvasQuad) else canvasQuad
                cuts.add(
                    CutStamp(
                        index = idx0 + 1,
                        kind = RegistrationStamps.KINDS[ob.label] ?: "unclear",
                        conf = PyNum.roundDecimal(ob.conf, 4),
                        cropBgr = cropBgr,
                        quad = finalQuad,
                    ),
                )
            }

            val rdr = reader()
            val rawEntries = ArrayList<MutableStamp>(cuts.size)
            for (cut in cuts) {
                val reading = rdr.read(cut.cropBgr)
                val canonDate = reading.fields["date"]?.let { Dates.canonicalDate("Issue_date", it) }
                rawEntries.add(
                    MutableStamp(
                        index = cut.index,
                        kind = cut.kind,
                        confidence = cut.conf,
                        fields = reading.fields,
                        canonicalDate = canonDate,
                        quad = cut.quad,
                    ),
                )
            }

            val orderBy = orderAndLink(rawEntries)
            return RegistrationPageReading(
                stamps = rawEntries.map {
                    ReadStampEntry(
                        index = it.index,
                        kind = it.kind,
                        confidence = it.confidence,
                        fields = it.fields,
                        canonicalDate = it.canonicalDate,
                        cancels = it.cancels,
                        current = it.current,
                        quad = it.quad,
                    )
                },
                orderBy = orderBy,
            )
        } finally {
            for (cut in cuts) {
                cut.cropBgr.zeroAndClose()
            }
        }
    }

    private class MutableStamp(
        val index: Int,
        val kind: String,
        val confidence: Double,
        val fields: Map<String, String>,
        val canonicalDate: String?,
        val quad: List<Pt>?,
        var cancels: Int? = null,
        var current: Boolean = false,
    )

    private fun orderAndLink(stamps: MutableList<MutableStamp>): String? {
        if (stamps.isEmpty()) return null
        val byPos = stamps.sortedBy { it.index }
        val dateKeys = byPos.map { s ->
            val d = s.canonicalDate ?: return@map null
            val parts = d.split('.')
            if (parts.size == 3) "${parts[2]}-${parts[1]}-${parts[0]}" else null
        }
        val allHaveDates = dateKeys.all { it != null }
        val orderBy = if (allHaveDates) "date" else "position"
        val chrono = if (allHaveDates) {
            byPos.indices.sortedWith(compareBy({ dateKeys[it]!! }, { byPos[it].index })).map { byPos[it] }
        } else {
            byPos
        }

        val openRegs = ArrayDeque<MutableStamp>()
        for (s in chrono) {
            s.cancels = null
            s.current = false
            when (s.kind) {
                "registered" -> openRegs.addLast(s)
                "deregistered" -> if (openRegs.isNotEmpty()) {
                    s.cancels = openRegs.removeLast().index
                }
            }
        }
        if (openRegs.isNotEmpty()) {
            openRegs.last().current = true
        }

        stamps.clear()
        stamps.addAll(chrono.reversed()) // freshest first
        return orderBy
    }

    override fun close() {
        _stampDetector?.close()
        _stampDetector = null
        _stampReader?.close()
        _stampReader = null
    }

    public companion object {
        public const val STAMP_CONF_FALLBACK: Double = 0.92

        public fun isAvailable(modelsRoot: String): Boolean {
            val paths = runCatching { ModelPaths.load(modelsRoot) }.getOrNull() ?: return false
            val regDir = paths["RegistrationStamps"]?.let {
                java.io.File(ModelPaths.resolve(modelsRoot, paths, "RegistrationStamps"), "ONNX")
            }
            val hasReg = regDir != null &&
                java.io.File(regDir, "model.onnx").isFile &&
                java.io.File(regDir, "model.json").isFile
            return hasReg && StampReader.isAvailable(modelsRoot)
        }
    }
}
