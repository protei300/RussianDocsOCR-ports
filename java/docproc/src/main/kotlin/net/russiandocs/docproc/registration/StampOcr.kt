package net.russiandocs.docproc.registration

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.inference.Session
import net.russiandocs.docproc.modules.AddressLinesDetector
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.postprocess.ObbBox
import net.russiandocs.docproc.tensors.NdArray
import org.opencv.core.Mat
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Stamp OCR v4 (or fallback v3): reads a 32-px-high BGR line crop and returns a CTC `[T, C]` probability matrix.
 * Port of `service/ml/registration/ocr.py`.
 */
public class StampOcr(
    modelDir: String,
    threads: Int = 2,
) : AutoCloseable {

    public val alphabet: String
    private val charIndex: Map<Char, Int>
    private val session: Session

    init {
        val dir = File(modelDir)
        val meta = Json.parseToJsonElement(File(dir, "model.json").readText())
            .jsonObject["Outputs"]!!.jsonArray[0].jsonObject
        alphabet = meta["Alphabet"]!!.jsonPrimitive.content
        charIndex = alphabet.withIndex().associate { (i, ch) -> ch to (i + 1) }
        session = Session(File(dir, "model.onnx").path, Device.CPU, threads)
    }

    /**
     * Resizes BGR [patch] using PIL-exact separable bilinear resampling to 32 px height (width <= 1024)
     * and returns `[T, C]` float32 CTC probabilities.
     */
    public fun probs(patch: Image): NdArray {
        val h = patch.height
        val w = patch.width
        val targetW = min(1024, max(1, (w.toLong() * 32L / max(1, h).toLong()).toInt()))
        val resizedBgr = pilBilinearResizeU8(patch.mat, targetW, 32)
        val input = NdArray.fromUInt8(resizedBgr, 1, 32, targetW, 3)
        val out = session.run(listOf(input))[0]
        // Output shape is [1, T, C] -> strip batch dimension to [T, C]
        val s = out.shape
        return if (s.size == 3 && s[0] == 1) {
            NdArray.fromFloat32(out.asFloat32(), s[1], s[2])
        } else {
            out
        }
    }

    /** Greedy CTC decode (column 0 is blank, column i > 0 maps to `alphabet[i - 1]`). */
    public fun greedyDecode(probs: NdArray): String {
        val tSteps = probs.shape[0]
        val classes = probs.shape[1]
        val data = probs.asFloat32()
        val sb = StringBuilder()
        var prev = -1
        for (t in 0 until tSteps) {
            val base = t * classes
            var bestIdx = 0
            var bestVal = data[base]
            for (c in 1 until classes) {
                val v = data[base + c]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            if (bestIdx != prev && bestIdx != 0 && bestIdx - 1 < alphabet.length) {
                sb.append(alphabet[bestIdx - 1])
            }
            prev = bestIdx
        }
        return sb.toString()
    }

    /** Reads one BGR line patch directly to text via greedy CTC decoding. */
    public fun readLine(patch: Image): String = greedyDecode(probs(patch))

    override fun close() {
        session.close()
    }

    public companion object {
        /** Prefers `OCR/stamp_v4/ONNX`, falling back to `OCR/stamp_v3/ONNX`. */
        public fun resolveModelDir(modelsRoot: String): File? {
            val v4 = File(modelsRoot, "document_processing/models/OCR/stamp_v4/ONNX")
            if (File(v4, "model.onnx").isFile && File(v4, "model.json").isFile) return v4
            val v3 = File(modelsRoot, "document_processing/models/OCR/stamp_v3/ONNX")
            if (File(v3, "model.onnx").isFile && File(v3, "model.json").isFile) return v3
            return null
        }

        public fun isAvailable(modelsRoot: String): Boolean = resolveModelDir(modelsRoot) != null

        public fun openOrNull(modelsRoot: String, threads: Int = 2): StampOcr? {
            val dir = resolveModelDir(modelsRoot) ?: return null
            return StampOcr(dir.path, threads)
        }

        /**
         * Orders corners as top-left, top-right, bottom-right, bottom-left of the line.
         * Port of `service/ml/registration/ocr.py::line_order`.
         */
        public fun lineOrder(quad: List<Pt>, horizontal: Boolean = false): List<Pt> {
            var q = quad
            val fdx = q[1].x - q[0].x
            val fdy = q[1].y - q[0].y
            val sdx = q[2].x - q[1].x
            val sdy = q[2].y - q[1].y
            val fLen = hypot(fdx, fdy)
            val sLen = hypot(sdx, sdy)
            val swap = if (horizontal) {
                abs(fdx) / max(1e-12, fLen) < abs(sdx) / max(1e-12, sLen)
            } else {
                fLen < sLen
            }
            if (swap) {
                q = listOf(q[1], q[2], q[3], q[0])
            }
            if (q[1].x < q[0].x) {
                q = listOf(q[2], q[3], q[0], q[1])
            }
            return q
        }

        /**
         * Upright patch of a field box, grown by [px] of its height along the line and [py] across it.
         * Port of `service/ml/registration/ocr.py::crop`.
         */
        public fun cropField(
            bgr: Image,
            quad: List<Pt>,
            px: Double = 0.3,
            py: Double = 0.15,
            horizontal: Boolean = false,
        ): Image? {
            val q = lineOrder(quad, horizontal = horizontal)
            val w = hypot(q[1].x - q[0].x, q[1].y - q[0].y)
            val h = hypot(q[3].x - q[0].x, q[3].y - q[0].y)
            if (w < 2.0 || h < 2.0) return null
            val ang = atan2(q[1].y - q[0].y, q[1].x - q[0].x)
            val cx = (q[0].x + q[1].x + q[2].x + q[3].x) * 0.25
            val cy = (q[0].y + q[1].y + q[2].y + q[3].y) * 0.25
            val box = ObbBox(
                cx = cx,
                cy = cy,
                w = w + 2.0 * px * h,
                h = h * (1.0 + 2.0 * py),
                angle = ang,
                conf = 1.0,
                cls = 0,
                label = "",
            )
            val patch = AddressLinesDetector.cropRotated(bgr, box)
            if (patch.isEmpty) {
                patch.close()
                return null
            }
            return patch
        }

        /**
         * Exact Pillow `Image.BILINEAR` (separable triangle filter with support = max(1, scale))
         * on 3-channel uint8 Mat. Matches `PIL.Image.resize(..., Image.BILINEAR)` to within <= 1 LSB
         * even on heavy downscales where OpenCV `INTER_LINEAR` aliases.
         */
        internal fun pilBilinearResizeU8(src: Mat, dstW: Int, dstH: Int): ByteArray {
            val srcH = src.rows()
            val srcW = src.cols()
            val c = 3
            val raw = ByteArray(srcH * srcW * c)
            if (src.isContinuous) {
                src.get(0, 0, raw)
            } else {
                val rowBytes = srcW * c
                val row = ByteArray(rowBytes)
                for (y in 0 until srcH) {
                    src.get(y, 0, row)
                    row.copyInto(raw, y * rowBytes)
                }
            }

            // Horizontal pass: srcH x srcW -> srcH x dstW (float)
            val tmp = FloatArray(srcH * dstW * c)
            val scaleX = srcW.toDouble() / dstW.toDouble()
            val filterScaleX = max(1.0, scaleX)
            val supportX = filterScaleX
            val xBounds = IntArray(dstW * 2)
            val xWeights = Array(dstW) { x ->
                val center = (x + 0.5) * scaleX
                val xmin = max(0, floor(center - supportX).toInt())
                val xmax = min(srcW, ceil(center + supportX).toInt())
                xBounds[x * 2] = xmin
                xBounds[x * 2 + 1] = xmax
                val count = max(1, xmax - xmin)
                val w = FloatArray(count)
                var sum = 0.0
                for (i in 0 until count) {
                    val dist = abs((xmin + i + 0.5 - center) / filterScaleX)
                    val wt = if (dist < 1.0) 1.0 - dist else 0.0
                    w[i] = wt.toFloat()
                    sum += wt
                }
                if (sum > 0.0) {
                    val inv = (1.0 / sum).toFloat()
                    for (i in 0 until count) w[i] *= inv
                }
                w
            }

            for (y in 0 until srcH) {
                val srcRow = y * srcW * c
                val dstRow = y * dstW * c
                for (x in 0 until dstW) {
                    val xmin = xBounds[x * 2]
                    val xmax = xBounds[x * 2 + 1]
                    val w = xWeights[x]
                    var r0 = 0f
                    var r1 = 0f
                    var r2 = 0f
                    var k = 0
                    for (sx in xmin until xmax) {
                        val wt = w[k++]
                        val off = srcRow + sx * c
                        r0 += (raw[off].toInt() and 0xff) * wt
                        r1 += (raw[off + 1].toInt() and 0xff) * wt
                        r2 += (raw[off + 2].toInt() and 0xff) * wt
                    }
                    val doff = dstRow + x * c
                    tmp[doff] = r0
                    tmp[doff + 1] = r1
                    tmp[doff + 2] = r2
                }
            }

            // Vertical pass: srcH x dstW -> dstH x dstW (uint8)
            val out = ByteArray(dstH * dstW * c)
            val scaleY = srcH.toDouble() / dstH.toDouble()
            val filterScaleY = max(1.0, scaleY)
            val supportY = filterScaleY
            for (y in 0 until dstH) {
                val center = (y + 0.5) * scaleY
                val ymin = max(0, floor(center - supportY).toInt())
                val ymax = min(srcH, ceil(center + supportY).toInt())
                val count = max(1, ymax - ymin)
                val wy = FloatArray(count)
                var sum = 0.0
                for (i in 0 until count) {
                    val dist = abs((ymin + i + 0.5 - center) / filterScaleY)
                    val wt = if (dist < 1.0) 1.0 - dist else 0.0
                    wy[i] = wt.toFloat()
                    sum += wt
                }
                if (sum > 0.0) {
                    val inv = (1.0 / sum).toFloat()
                    for (i in 0 until count) wy[i] *= inv
                }
                val outRow = y * dstW * c
                for (x in 0 until dstW) {
                    var r0 = 0f
                    var r1 = 0f
                    var r2 = 0f
                    var k = 0
                    for (sy in ymin until ymax) {
                        val wt = wy[k++]
                        val off = (sy * dstW + x) * c
                        r0 += tmp[off] * wt
                        r1 += tmp[off + 1] * wt
                        r2 += tmp[off + 2] * wt
                    }
                    val doff = outRow + x * c
                    out[doff] = (r0 + 0.5f).toInt().coerceIn(0, 255).toByte()
                    out[doff + 1] = (r1 + 0.5f).toInt().coerceIn(0, 255).toByte()
                    out[doff + 2] = (r2 + 0.5f).toInt().coerceIn(0, 255).toByte()
                }
            }
            return out
        }
    }
}
