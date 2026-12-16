package net.russiandocs.docproc.registration

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.inference.Session
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.tensors.NdArray
import net.russiandocs.docproc.tensors.PyNum
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

public data class StampFieldBox(
    val field: String,
    val conf: Double,
    val quad: List<Pt>,
)

/**
 * YOLO-OBB detector for 7-class printed and handwritten registration stamp fields.
 * Port of `service/ml/registration/fields_net.py`.
 *
 * Input is an upright stamp in BGR. Raw output is `[1, 4 + numClasses + 1, anchors]` without embedded NMS.
 */
public class StampFieldsDetector(
    modelPath: String,
    device: Device = Device.CPU,
    threads: Int = 2,
    confOverride: Double? = null,
    overlapOverride: Double? = null,
    sizeOverride: Int? = null,
) : AutoCloseable {

    public val classes: List<String>
    public val conf: Double
    public val overlap: Double
    public val inputSize: Int
    private val session: Session

    init {
        val modelFile = File(modelPath)
        val configFile = File(modelFile.parentFile, "model.json")
        var cfgClasses = CLASSES
        var cfgSize = 640
        var cfgConf = 0.4
        var cfgOverlap = 0.7

        if (configFile.isFile) {
            val root = Json.parseToJsonElement(configFile.readText()).jsonObject
            val outCfg = root["Outputs"]!!.jsonArray[0].jsonObject
            val labels = outCfg["Labels"]!!.jsonArray.map { it.jsonPrimitive.content }
            require(labels == CLASSES || labels == LEGACY_CLASSES) {
                "Stamp field classes must be $CLASSES or $LEGACY_CLASSES, got $labels"
            }
            cfgClasses = labels
            root["Inputs"]?.jsonArray?.firstOrNull()?.jsonObject?.get("Shape")?.jsonArray?.firstOrNull()?.let {
                cfgSize = it.jsonPrimitive.int
            }
            for (k in listOf("Confidence", "CLS")) {
                outCfg[k]?.jsonPrimitive?.double?.let {
                    cfgConf = it
                    break
                }
            }
            for (k in listOf("Overlap", "IOU")) {
                outCfg[k]?.jsonPrimitive?.double?.let {
                    cfgOverlap = it
                    break
                }
            }
        }

        classes = cfgClasses
        inputSize = sizeOverride ?: cfgSize
        conf = confOverride ?: cfgConf
        overlap = overlapOverride ?: cfgOverlap
        session = Session(modelPath, device, threads)
    }

    /** Detects oriented stamp fields on an upright BGR stamp image. */
    public fun predict(bgr: Image): List<StampFieldBox> {
        val (tensor, ratio, padLeft, padTop) = prepare(bgr)
        val raw = session.run(listOf(tensor))[0]
        val shape = raw.shape
        val nClasses = classes.size
        require(shape.size == 3 && shape[0] == 1 && shape[1] == 4 + nClasses + 1) {
            "Expected $nClasses-class raw OBB output [1, ${4 + nClasses + 1}, A], got ${shape.contentToString()}"
        }
        val anchors = shape[2]
        val data = raw.asFloat32()

        // Filter anchors by max class confidence > conf
        val perClassIdx = Array(nClasses) { ArrayList<Int>() }
        val perClassScore = Array(nClasses) { ArrayList<Double>() }
        for (a in 0 until anchors) {
            var bestCls = 0
            var bestScore = data[4 * anchors + a].toDouble()
            for (c in 1 until nClasses) {
                val s = data[(4 + c) * anchors + a].toDouble()
                if (s > bestScore) {
                    bestScore = s
                    bestCls = c
                }
            }
            if (bestScore > conf) {
                perClassIdx[bestCls].add(a)
                perClassScore[bestCls].add(bestScore)
            }
        }

        val out = ArrayList<StampFieldBox>()
        val angleRow = (4 + nClasses) * anchors
        for (cls in 0 until nClasses) {
            val idxs = perClassIdx[cls]
            if (idxs.isEmpty()) continue
            val m = idxs.size
            val boxes = Array(m) { k ->
                val a = idxs[k]
                doubleArrayOf(
                    data[0 * anchors + a].toDouble(),
                    data[1 * anchors + a].toDouble(),
                    data[2 * anchors + a].toDouble(),
                    data[3 * anchors + a].toDouble(),
                    data[angleRow + a].toDouble(),
                )
            }
            val scores = DoubleArray(m) { perClassScore[cls][it] }
            val kept = rotatedNms(boxes, scores, overlap)
            for (k in kept) {
                val b = boxes[k]
                val cx = (b[0] - padLeft) / ratio
                val cy = (b[1] - padTop) / ratio
                val bw = b[2] / ratio
                val bh = b[3] / ratio
                val angle = b[4]
                out.add(
                    StampFieldBox(
                        field = classes[cls],
                        conf = scores[k],
                        quad = xywhrToCorners(cx, cy, bw, bh, angle),
                    ),
                )
            }
        }

        return out.sortedWith(
            compareBy(
                { box -> box.quad.sumOf { it.y } / box.quad.size },
                { box -> box.quad.sumOf { it.x } / box.quad.size },
            ),
        )
    }

    private data class PreparedInput(
        val tensor: NdArray,
        val ratio: Double,
        val padLeft: Int,
        val padTop: Int,
    )

    /** RGB/NCHW float32; caps longest side at [inputSize], preserving smaller images exactly. */
    private fun prepare(bgr: Image): PreparedInput {
        val h = bgr.height
        val w = bgr.width
        val ratio = min(1.0, inputSize.toDouble() / max(h, w).toDouble())
        val nw = PyNum.roundHalfEvenToInt(w * ratio)
        val nh = PyNum.roundHalfEvenToInt(h * ratio)

        val rgb = Mat()
        Imgproc.cvtColor(bgr.mat, rgb, Imgproc.COLOR_BGR2RGB)
        val resized = if (nw != w || nh != h) {
            Mat().also {
                Imgproc.resize(rgb, it, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
                rgb.release()
            }
        } else {
            rgb
        }
        val left = PyNum.roundHalfEvenToInt((inputSize - nw) / 2.0 - 0.1)
        val top = PyNum.roundHalfEvenToInt((inputSize - nh) / 2.0 - 0.1)
        val right = inputSize - nw - left
        val bottom = inputSize - nh - top

        val padded = Mat()
        try {
            Core.copyMakeBorder(
                resized,
                padded,
                top,
                bottom,
                left,
                right,
                Core.BORDER_CONSTANT,
                Scalar(114.0, 114.0, 114.0),
            )
            val pixels = ByteArray(inputSize * inputSize * 3)
            padded.get(0, 0, pixels)
            val plane = inputSize * inputSize
            val floats = FloatArray(3 * plane)
            val inv255 = 1f / 255f
            var pIdx = 0
            for (i in 0 until plane) {
                floats[i] = (pixels[pIdx].toInt() and 0xff) * inv255
                floats[plane + i] = (pixels[pIdx + 1].toInt() and 0xff) * inv255
                floats[2 * plane + i] = (pixels[pIdx + 2].toInt() and 0xff) * inv255
                pIdx += 3
            }
            return PreparedInput(
                tensor = NdArray.fromFloat32(floats, 1, 3, inputSize, inputSize),
                ratio = ratio,
                padLeft = left,
                padTop = top,
            )
        } finally {
            resized.release()
            padded.release()
        }
    }

    override fun close() {
        session.close()
    }

    public companion object {
        public val CLASSES: List<String> = listOf("date", "addr_line", "house", "korp", "flat", "code", "issuer_line")
        public val LEGACY_CLASSES: List<String> = CLASSES.subList(0, 5)

        public fun defaultModelPath(modelsRoot: String): File =
            File(modelsRoot, "document_processing/models/StampFields/ONNX/model.onnx")

        public fun isAvailable(modelsRoot: String): Boolean {
            val f = defaultModelPath(modelsRoot)
            return f.isFile && File(f.parentFile, "model.json").isFile
        }

        public fun openOrNull(
            modelsRoot: String,
            device: Device = Device.CPU,
            threads: Int = 2,
        ): StampFieldsDetector? {
            if (!isAvailable(modelsRoot)) return null
            return StampFieldsDetector(defaultModelPath(modelsRoot).path, device, threads)
        }

        private fun probIou(b1: DoubleArray, b2: DoubleArray): Double {
            val eps = 1e-7
            val a1 = b1[2] * b1[2] / 12.0
            val bb1 = b1[3] * b1[3] / 12.0
            val c1 = cos(b1[4])
            val s1 = sin(b1[4])
            val aa1 = a1 * c1 * c1 + bb1 * s1 * s1
            val b11 = a1 * s1 * s1 + bb1 * c1 * c1
            val cc1 = (a1 - bb1) * c1 * s1

            val a2 = b2[2] * b2[2] / 12.0
            val bb2 = b2[3] * b2[3] / 12.0
            val c2 = cos(b2[4])
            val s2 = sin(b2[4])
            val aa2 = a2 * c2 * c2 + bb2 * s2 * s2
            val b22 = a2 * s2 * s2 + bb2 * c2 * c2
            val cc2 = (a2 - bb2) * c2 * s2

            val aSum = aa1 + aa2
            val bSum = b11 + b22
            val cSum = cc1 + cc2
            val dx = b1[0] - b2[0]
            val dy = b1[1] - b2[1]
            val determinant = aSum * bSum - cSum * cSum
            val t1 = (aSum * dy * dy + bSum * dx * dx) / (determinant + eps) * 0.25
            val t2 = -cSum * dx * dy / (determinant + eps) * 0.5
            val det1 = max(aa1 * b11 - cc1 * cc1, 0.0)
            val det2 = max(aa2 * b22 - cc2 * cc2, 0.0)
            val t3 = ln(determinant / (4.0 * sqrt(det1 * det2) + eps) + eps) * 0.5
            val distance = (t1 + t2 + t3).coerceIn(eps, 100.0)
            return 1.0 - sqrt(1.0 - exp(-distance) + eps)
        }

        private fun rotatedNms(boxes: Array<DoubleArray>, scores: DoubleArray, threshold: Double): List<Int> {
            val order = boxes.indices.sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it })
            val kept = ArrayList<Int>(order.size)
            for (pos in order.indices) {
                val cur = order[pos]
                var suppressed = false
                for (prevPos in 0 until pos) {
                    if (probIou(boxes[order[prevPos]], boxes[cur]) >= threshold) {
                        suppressed = true
                        break
                    }
                }
                if (!suppressed) kept.add(cur)
            }
            return kept
        }

        private fun xywhrToCorners(cx: Double, cy: Double, w: Double, h: Double, r: Double): List<Pt> {
            val c = cos(r)
            val s = sin(r)
            val v1x = w / 2.0 * c
            val v1y = w / 2.0 * s
            val v2x = -h / 2.0 * s
            val v2y = h / 2.0 * c
            return listOf(
                Pt(cx + v1x + v2x, cy + v1y + v2y),
                Pt(cx + v1x - v2x, cy + v1y - v2y),
                Pt(cx - v1x - v2x, cy - v1y - v2y),
                Pt(cx - v1x + v2x, cy - v1y + v2y),
            )
        }
    }
}
