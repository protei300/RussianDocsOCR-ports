package net.russiandocs.docproc.registration

import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.tensors.PyNum
import java.util.LinkedHashMap

public data class StampTextBox(
    val field: String,
    val conf: Double,
    val quad: List<Pt>,
    val text: String,
)

public data class StampReading(
    /** Joined per-field text (`date`, `addr_line`, `house`, `korp`, `flat`, `code`, `issuer_line`). */
    val fields: Map<String, String>,
    /** Individual field detections in reading order, coordinates in input stamp pixels. */
    val boxes: List<StampTextBox>,
    /** Residual alignment angle applied (degrees). */
    val alignAngleDeg: Double,
)

/**
 * Reads 7-class printed and handwritten registration stamp fields via `StampFields` + `OCR/stamp_v4`.
 * Port of `service/ml/registration/stamp.py`.
 *
 * When [staged] is true, opens `StampFieldsDetector`, runs detection, closes it, then opens `StampOcr`
 * and closes it after reading all patches — keeping peak RAM minimal on low-memory devices.
 */
public class StampReader(
    private val modelsRoot: String = ModelPaths.root(),
    private val device: Device = Device.CPU,
    private val threads: Int = 2,
    private val deskew: Boolean = true,
    private val staged: Boolean = false,
) : AutoCloseable {

    private var _det: StampFieldsDetector? = null
    private var _ocr: StampOcr? = null

    private fun detector(): StampFieldsDetector =
        _det ?: StampFieldsDetector(StampFieldsDetector.defaultModelPath(modelsRoot).path, device, threads)
            .also { _det = it }

    private fun ocrEngine(): StampOcr =
        _ocr ?: StampOcr(
            StampOcr.resolveModelDir(modelsRoot)?.path
                ?: error("StampOCR weights not found under $modelsRoot/document_processing/models/OCR/stamp_v4"),
            threads,
        ).also { _ocr = it }

    /**
     * Reads one upright BGR stamp crop.
     * All intermediate cropped line patches and aligned images are zeroed and closed before returning.
     */
    public fun read(stampBgr: Image): StampReading {
        val aligned = if (deskew) {
            StampAlignment.alignStamp(stampBgr)
        } else {
            StampAlignment.AlignedStamp(stampBgr, StampAlignment.identity3(), 0.0, isNewImage = false)
        }
        try {
            return readAligned(aligned.image, aligned.toInput, aligned.angleDeg)
        } finally {
            if (aligned.isNewImage) {
                aligned.image.zeroAndClose()
            }
        }
    }

    private fun readAligned(alignedBgr: Image, toInput: Array<DoubleArray>, alignAngle: Double): StampReading {
        val detected = if (staged) {
            StampFieldsDetector(StampFieldsDetector.defaultModelPath(modelsRoot).path, device, threads).use {
                it.predict(alignedBgr)
            }
        } else {
            detector().predict(alignedBgr)
        }

        if (detected.isEmpty()) {
            return StampReading(emptyMap(), emptyList(), alignAngle)
        }

        // Crop all line patches before running OCR so staged mode only keeps one network loaded at a time.
        data class PendingCrop(
            val field: String,
            val conf: Double,
            val quadInput: List<Pt>,
            val patch: Image,
        )

        val pending = ArrayList<PendingCrop>(detected.size)
        try {
            for (b in detected) {
                val horiz = b.field in HORIZONTAL_FIELDS
                val patch = StampOcr.cropField(alignedBgr, b.quad, px = 0.3, py = 0.15, horizontal = horiz)
                    ?: continue
                val mappedQuad = b.quad.map { pt -> applyH(toInput, pt) }
                pending.add(
                    PendingCrop(
                        field = b.field,
                        conf = PyNum.roundDecimal(b.conf, 4),
                        quadInput = mappedQuad,
                        patch = patch,
                    ),
                )
            }

            val texts = ArrayList<String>(pending.size)
            if (pending.isNotEmpty()) {
                if (staged) {
                    val dir = StampOcr.resolveModelDir(modelsRoot)?.path
                        ?: error("StampOCR weights not found under $modelsRoot")
                    StampOcr(dir, threads).use { ocr ->
                        for (p in pending) {
                            val raw = ocr.readLine(p.patch)
                            texts.add(if (p.field == "date") cleanDateText(raw) else raw)
                        }
                    }
                } else {
                    val ocr = ocrEngine()
                    for (p in pending) {
                        val raw = ocr.readLine(p.patch)
                        texts.add(if (p.field == "date") cleanDateText(raw) else raw)
                    }
                }
            }

            val grouped = LinkedHashMap<String, MutableList<String>>()
            val boxes = ArrayList<StampTextBox>(pending.size)
            for (i in pending.indices) {
                val p = pending[i]
                val t = texts[i]
                if (t.isNotEmpty()) {
                    grouped.getOrPut(p.field) { mutableListOf() }.add(t)
                }
                boxes.add(StampTextBox(field = p.field, conf = p.conf, quad = p.quadInput, text = t))
            }

            val fields = LinkedHashMap<String, String>()
            for (f in StampFieldsDetector.CLASSES) {
                val list = grouped[f]
                if (!list.isNullOrEmpty()) {
                    fields[f] = list.joinToString("\n")
                }
            }
            return StampReading(fields = fields, boxes = boxes, alignAngleDeg = alignAngle)
        } finally {
            for (p in pending) {
                p.patch.zeroAndClose()
            }
        }
    }

    override fun close() {
        _det?.close()
        _det = null
        _ocr?.close()
        _ocr = null
    }

    public companion object {
        private val HORIZONTAL_FIELDS = setOf("house", "korp", "flat", "code")
        private val RE_DATE_YEAR_SUFFIX = Regex("""\s*[Гг]\.?\s*$""")

        public fun isAvailable(modelsRoot: String): Boolean =
            StampFieldsDetector.isAvailable(modelsRoot) && StampOcr.isAvailable(modelsRoot)

        public fun cleanDateText(text: String): String =
            RE_DATE_YEAR_SUFFIX.replace(text.trim(), "").trim()

        private fun applyH(h: Array<DoubleArray>, pt: Pt): Pt {
            val denom = h[2][0] * pt.x + h[2][1] * pt.y + h[2][2]
            val inv = if (kotlin.math.abs(denom) > 1e-12) 1.0 / denom else 1.0
            val x = (h[0][0] * pt.x + h[0][1] * pt.y + h[0][2]) * inv
            val y = (h[1][0] * pt.x + h[1][1] * pt.y + h[1][2]) * inv
            return Pt(PyNum.roundDecimal(x, 1), PyNum.roundDecimal(y, 1))
        }
    }
}
