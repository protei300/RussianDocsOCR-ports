package net.russiandocs.docproc.modules

import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Interpolation
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.inference.Session
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.tensors.NdArray
import net.russiandocs.docproc.tensors.PyNum
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Calibrated scalar summary produced by [QualityNet] v2.
 */
public data class QualityNetResult(
    val valid: Boolean,
    val blurRisk: Double = 0.0,
    val glareRisk: Double = 0.0,
    val blurP50: Double = 0.0,
    val blurP90: Double = 0.0,
    val glareMax: Double = 0.0,
    val glareP95: Double = 0.0,
    val infoCells: Int = 0,
    val glareMap: FloatArray? = null,
)

/**
 * Compact aspect-preserving multi-head QualityNet v2 (0.82 MB FP32 ONNX).
 *
 * Port of `document_processing/pipeline_modules/quality_net/quality_net.py`.
 *
 * Contract (shared identically across Python, Go, .NET, Kotlin/JVM, Android):
 * - Input `input`: `float32 [1, 3, 512, 512]` RGB in `[0, 1]`.
 *   Resize with `INTER_AREA` only when `max(h, w) > 512`, preserving aspect ratio;
 *   place at top-left `[0:nh, 0:nw]` of a zero-filled `512x512` canvas.
 * - Output `spatial_map`: `float32 [1, 3, 32, 32]` sigmoid channels `[info_mask, blur_map, glare_map]`.
 * - Output `global_risk`: `float32 [1, 2]` sigmoid `[blur_risk, glare_risk]`.
 */
public class QualityNet private constructor(
    private val session: Session,
) : AutoCloseable {

    private val spatialIndex: Int = session.outputNames.indexOf("spatial_map").let { if (it >= 0) it else 0 }
    private val globalIndex: Int = session.outputNames.indexOf("global_risk").let { if (it >= 0) it else 1 }

    /** Evaluates the cropped/rectified RGB document image for blur and glare. */
    public fun predict(docImg: Image?): QualityNetResult {
        if (docImg == null || docImg.isEmpty || docImg.width <= 0 || docImg.height <= 0) {
            return QualityNetResult(valid = false)
        }
        val (tensor, validGrid) = preprocess(docImg)
        val outputs = session.run(listOf(tensor))
        return summarizeOutputs(outputs[spatialIndex], outputs[globalIndex], validGrid)
    }

    override fun close() {
        session.close()
    }

    public companion object {
        public const val MODEL_NAME: String = "QualityNet"
        public const val INPUT_SIZE: Int = 512
        public const val GRID_SIZE: Int = 32
        public const val INFO_CELL_MIN: Float = 0.18f

        /**
         * Resolves `QualityNet/ONNX/model.onnx`, preferring `models_path.yaml` when present
         * and falling back to `document_processing/models/QualityNet/ONNX/model.onnx`.
         */
        public fun resolveModelPath(root: String, paths: Map<String, String>): String? {
            if (paths.containsKey(MODEL_NAME)) {
                val fromYaml = runCatching {
                    File(ModelPaths.resolve(root, paths, MODEL_NAME), "ONNX/model.onnx")
                }.getOrNull()
                if (fromYaml != null && fromYaml.isFile) {
                    return fromYaml.path
                }
            }
            val fallback = File(root, "document_processing/models/QualityNet/ONNX/model.onnx")
            return if (fallback.isFile) fallback.path else null
        }

        /** Opens [QualityNet] via [Session] (supports JVM and Android APK mmap + XNNPACK), or returns null. */
        public fun openOrNull(
            root: String,
            paths: Map<String, String>,
            device: Device,
            threads: Int,
        ): QualityNet? {
            val modelPath = resolveModelPath(root, paths) ?: return null
            return QualityNet(Session(modelPath, device, threads))
        }

        /**
         * Aspect-preserving `512x512` preprocessing without upscaling.
         * Returns `(nchwFloat32Tensor, validGrid32x32)`.
         */
        internal fun preprocess(docImg: Image): Pair<NdArray, BooleanArray> {
            val srcMat = docImg.mat
            var convertedMat: Mat? = null
            var u8Mat: Mat? = null
            var ownedRgbImage: Image? = null
            var resizedImage: Image? = null
            try {
                val ch = srcMat.channels()
                val rgbMat = when (ch) {
                    1 -> Mat().also {
                        convertedMat = it
                        Imgproc.cvtColor(srcMat, it, Imgproc.COLOR_GRAY2RGB)
                    }
                    4 -> Mat().also {
                        convertedMat = it
                        Imgproc.cvtColor(srcMat, it, Imgproc.COLOR_RGBA2RGB)
                    }
                    else -> srcMat
                }

                val rgbU8 = if (CvType.depth(rgbMat.type()) != CvType.CV_8U) {
                    Mat().also {
                        u8Mat = it
                        val clamped = Mat()
                        try {
                            Core.min(rgbMat, org.opencv.core.Scalar.all(255.0), clamped)
                            Core.max(clamped, org.opencv.core.Scalar.all(0.0), clamped)
                            clamped.convertTo(it, CvType.CV_8U)
                        } finally {
                            clamped.release()
                        }
                    }
                } else {
                    rgbMat
                }

                val h = rgbU8.rows()
                val w = rgbU8.cols()
                val m = max(h, w)
                val nh: Int
                val nw: Int
                val placedMat: Mat
                if (m > INPUT_SIZE) {
                    val scale = INPUT_SIZE.toDouble() / m.toDouble()
                    nw = max(2, PyNum.roundHalfEvenToInt(w * scale))
                    nh = max(2, PyNum.roundHalfEvenToInt(h * scale))
                    val borrowed = Image.wrap(rgbU8.clone()).also { ownedRgbImage = it }
                    val resized = Io.resize(borrowed, nw, nh, Interpolation.AREA).also { resizedImage = it }
                    placedMat = resized.mat
                } else {
                    nh = h
                    nw = w
                    placedMat = rgbU8
                }

                val planeSize = INPUT_SIZE * INPUT_SIZE
                val nchw = FloatArray(3 * planeSize)
                val rowBytes = nw * 3
                val rowBuf = ByteArray(rowBytes)
                val inv255 = 1.0f / 255.0f

                if (placedMat.isContinuous) {
                    val all = ByteArray(nh * rowBytes)
                    placedMat.get(0, 0, all)
                    for (y in 0 until nh) {
                        val dstRow = y * INPUT_SIZE
                        val srcRow = y * rowBytes
                        for (x in 0 until nw) {
                            val p = srcRow + x * 3
                            val d = dstRow + x
                            nchw[d] = (all[p].toInt() and 0xFF) * inv255
                            nchw[planeSize + d] = (all[p + 1].toInt() and 0xFF) * inv255
                            nchw[2 * planeSize + d] = (all[p + 2].toInt() and 0xFF) * inv255
                        }
                    }
                } else {
                    for (y in 0 until nh) {
                        placedMat.get(y, 0, rowBuf)
                        val dstRow = y * INPUT_SIZE
                        for (x in 0 until nw) {
                            val p = x * 3
                            val d = dstRow + x
                            nchw[d] = (rowBuf[p].toInt() and 0xFF) * inv255
                            nchw[planeSize + d] = (rowBuf[p + 1].toInt() and 0xFF) * inv255
                            nchw[2 * planeSize + d] = (rowBuf[p + 2].toInt() and 0xFF) * inv255
                        }
                    }
                }

                val valid = BooleanArray(GRID_SIZE * GRID_SIZE)
                val vh = max(1, min(GRID_SIZE, (nh + 8) / 16))
                val vw = max(1, min(GRID_SIZE, (nw + 8) / 16))
                for (y in 0 until vh) {
                    val rowOff = y * GRID_SIZE
                    for (x in 0 until vw) {
                        valid[rowOff + x] = true
                    }
                }

                return NdArray.fromFloat32(nchw, 1, 3, INPUT_SIZE, INPUT_SIZE) to valid
            } finally {
                resizedImage?.close()
                ownedRgbImage?.close()
                u8Mat?.release()
                convertedMat?.release()
            }
        }

        /** Summarizes raw ONNX tensors into calibrated scalar quality metrics. */
        public fun summarizeOutputs(
            spatialMap: NdArray,
            globalRisk: NdArray,
            validGrid: BooleanArray,
        ): QualityNetResult {
            val sp = spatialMap.asFloat32()
            val gr = globalRisk.asFloat32()
            val cellCount = GRID_SIZE * GRID_SIZE
            require(sp.size >= 3 * cellCount) {
                "QualityNet: spatial_map must hold at least ${3 * cellCount} floats, got ${sp.size}"
            }
            require(gr.size >= 2) {
                "QualityNet: global_risk must hold at least 2 floats, got ${gr.size}"
            }
            require(validGrid.size == cellCount) {
                "QualityNet: validGrid must hold $cellCount cells, got ${validGrid.size}"
            }

            val bOff = cellCount
            val gOff = 2 * cellCount

            var infoCount = 0
            for (i in 0 until cellCount) {
                if (validGrid[i] && sp[i] >= INFO_CELL_MIN) infoCount++
            }
            val useInfoMask = infoCount >= 4
            var selCount = if (useInfoMask) infoCount else 0
            if (!useInfoMask) {
                for (i in 0 until cellCount) {
                    if (validGrid[i]) selCount++
                }
            }
            if (selCount == 0) {
                return QualityNetResult(valid = false)
            }

            val bVals = DoubleArray(selCount)
            val gVals = DoubleArray(selCount)
            var idx = 0
            var gMax = Double.NEGATIVE_INFINITY
            for (i in 0 until cellCount) {
                val include = if (useInfoMask) (validGrid[i] && sp[i] >= INFO_CELL_MIN) else validGrid[i]
                if (!include) continue
                val bv = sp[bOff + i].toDouble()
                val gv = sp[gOff + i].toDouble()
                bVals[idx] = bv
                gVals[idx] = gv
                if (gv > gMax) gMax = gv
                idx++
            }

            bVals.sort()
            gVals.sort()

            return QualityNetResult(
                valid = true,
                blurRisk = PyNum.roundDecimal(gr[0].toDouble(), 4),
                glareRisk = PyNum.roundDecimal(gr[1].toDouble(), 4),
                blurP50 = PyNum.roundDecimal(percentileSorted(bVals, 50.0), 4),
                blurP90 = PyNum.roundDecimal(percentileSorted(bVals, 90.0), 4),
                glareMax = PyNum.roundDecimal(gMax, 4),
                glareP95 = PyNum.roundDecimal(percentileSorted(gVals, 95.0), 4),
                infoCells = selCount,
                glareMap = sp.copyOfRange(gOff, gOff + cellCount),
            )
        }

        internal fun percentileSorted(sorted: DoubleArray, q: Double): Double {
            if (sorted.isEmpty()) return 0.0
            if (sorted.size == 1) return sorted[0]
            val pos = (q / 100.0) * (sorted.size - 1)
            val lo = floor(pos).toInt()
            val hi = ceil(pos).toInt()
            return if (lo == hi) sorted[lo] else sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo])
        }
    }
}
