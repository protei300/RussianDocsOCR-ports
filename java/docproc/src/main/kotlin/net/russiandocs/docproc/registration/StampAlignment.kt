package net.russiandocs.docproc.registration

import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.DocDeskewer
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point as CvPoint
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Residual stamp tilt estimation and alignment, with the inverse 3x3 homography back to input pixels.
 * Port of `document_processing/pipeline_modules/registration_stamps/alignment.py`.
 */
public object StampAlignment {

    public data class AlignedStamp(
        /** Upright BGR image. Owned by caller when [isNewImage] is true. */
        val image: Image,
        /** 3x3 output-to-input homography matrix. */
        val toInput: Array<DoubleArray>,
        /** Counterclockwise angle applied, in degrees (0.0 when no-op). */
        val angleDeg: Double,
        /** True when [image] is a newly allocated Mat that the caller must close/wipe. */
        val isNewImage: Boolean,
    )

    private fun weightedMedian(values: DoubleArray, weights: DoubleArray): Double {
        val idx = values.indices.sortedBy { values[it] }
        var total = 0.0
        for (w in weights) total += w
        val half = total / 2.0
        var acc = 0.0
        for (i in idx) {
            acc += weights[i]
            if (acc >= half) return values[i]
        }
        return values[idx.last()]
    }

    /**
     * OpenCV counterclockwise correction angle in degrees; 0.0 when unreliable.
     * Accepts BGR or single-channel grayscale [Image].
     */
    public fun estimateStampAngle(image: Image): Double {
        val h = image.height
        val w = image.width
        if (min(h, w) < 16) return 0.0

        val ownedGray: Mat? = if (image.channels >= 3) {
            Mat().also { Imgproc.cvtColor(image.mat, it, Imgproc.COLOR_BGR2GRAY) }
        } else {
            null
        }
        val gray = ownedGray ?: image.mat
        try {
            val mm = Core.minMaxLoc(gray)
            if (mm.maxVal.toInt() - mm.minVal.toInt() < 8) return 0.0

            val edges = Mat()
            val lines = Mat()
            try {
                Imgproc.Canny(gray, edges, 50.0, 130.0)
                Imgproc.HoughLinesP(
                    edges,
                    lines,
                    1.0,
                    Math.PI / 1800.0,
                    max(30, (w * 0.1).toInt()),
                    max(50, (w * 0.3).toInt()).toDouble(),
                    12.0,
                )
                val angles = ArrayList<Double>()
                val lengths = ArrayList<Double>()
                for (r in 0 until lines.rows()) {
                    val v = lines.get(r, 0) ?: continue
                    val x1 = v[0]
                    val y1 = v[1]
                    val x2 = v[2]
                    val y2 = v[3]
                    var angle = Math.toDegrees(atan2(y2 - y1, x2 - x1)) + 90.0
                    angle = ((angle % 180.0) + 180.0) % 180.0 - 90.0
                    if (abs(angle) <= 8.0) {
                        angles.add(angle)
                        lengths.add(hypot(x2 - x1, y2 - y1))
                    }
                }
                if (angles.isNotEmpty()) {
                    val aArr = angles.toDoubleArray()
                    val lArr = lengths.toDoubleArray()
                    val angle = weightedMedian(aArr, lArr)
                    val devs = DoubleArray(aArr.size) { abs(aArr[it] - angle) }
                    val mad = weightedMedian(devs, lArr)
                    var sumLen = 0.0
                    var supLen = 0.0
                    var maxLen = 0.0
                    for (i in aArr.indices) {
                        sumLen += lArr[i]
                        if (abs(aArr[i] - angle) < 1.0) supLen += lArr[i]
                        if (lArr[i] > maxLen) maxLen = lArr[i]
                    }
                    val support = if (sumLen > 0.0) supLen / sumLen else 0.0
                    if (mad < 0.8 && support >= 0.6 && (aArr.size >= 2 || maxLen > 0.65 * w)) {
                        return if (abs(angle) >= 0.5) angle else 0.0
                    }
                }
            } finally {
                edges.release()
                lines.release()
            }

            // Sparse noise and dark/blank patches do not provide a text-line profile.
            val binary = Mat()
            val share = try {
                Imgproc.threshold(gray, binary, 0.0, 255.0, Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU)
                Core.countNonZero(binary).toDouble() / (gray.rows().toDouble() * gray.cols().toDouble())
            } finally {
                binary.release()
            }
            if (share < 0.005 || share > 0.6) return 0.0

            val deskewer = DocDeskewer(
                angleRange = 6.0,
                angleSteps = 121,
                minAngle = 0.5,
                scale = 0.8,
                coarseSteps = 25,
            )
            // DocDeskewer.findAngle calls Io.toGray (COLOR_RGB2GRAY), which requires a 3-channel Mat.
            val angle = if (image.channels >= 3) {
                deskewer.findAngle(image)
            } else {
                val rgb = Mat()
                Imgproc.cvtColor(gray, rgb, Imgproc.COLOR_GRAY2RGB)
                Image.wrap(rgb).use { rgbImg -> deskewer.findAngle(rgbImg) }
            }
            return if (abs(angle) >= 0.5) angle else 0.0
        } finally {
            ownedGray?.release()
        }
    }

    /**
     * Rotates [bgr] to remove small residual tilt, expanding the canvas so no ink is cropped.
     */
    public fun alignStamp(bgr: Image): AlignedStamp {
        val angle = estimateStampAngle(bgr)
        if (angle == 0.0) {
            return AlignedStamp(bgr, identity3(), 0.0, isNewImage = false)
        }
        val h = bgr.height
        val w = bgr.width
        val rot = Imgproc.getRotationMatrix2D(CvPoint((w - 1) / 2.0, (h - 1) / 2.0), angle, 1.0)
        try {
            val m00 = rot.get(0, 0)[0]
            val m01 = rot.get(0, 1)[0]
            val m02 = rot.get(0, 2)[0]
            val m10 = rot.get(1, 0)[0]
            val m11 = rot.get(1, 1)[0]
            val m12 = rot.get(1, 2)[0]

            val corners = arrayOf(
                0.0 to 0.0,
                (w - 1).toDouble() to 0.0,
                (w - 1).toDouble() to (h - 1).toDouble(),
                0.0 to (h - 1).toDouble(),
            )
            var minX = Double.POSITIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY
            for ((cx, cy) in corners) {
                val px = m00 * cx + m01 * cy + m02
                val py = m10 * cx + m11 * cy + m12
                if (px < minX) minX = px
                if (py < minY) minY = py
                if (px > maxX) maxX = px
                if (py > maxY) maxY = py
            }
            val loX = floor(minX) - 2.0
            val loY = floor(minY) - 2.0
            val hiX = ceil(maxX) + 2.0
            val hiY = ceil(maxY) + 2.0

            val adj02 = m02 - loX
            val adj12 = m12 - loY
            rot.put(0, 2, adj02)
            rot.put(1, 2, adj12)

            val outW = max(1, (hiX - loX + 1.0).toInt())
            val outH = max(1, (hiY - loY + 1.0).toInt())
            val dst = Mat()
            Imgproc.warpAffine(
                bgr.mat,
                dst,
                rot,
                Size(outW.toDouble(), outH.toDouble()),
                Imgproc.INTER_LINEAR,
                Core.BORDER_REPLICATE,
                Scalar(0.0),
            )
            val inv = invertAffine3x3(m00, m01, adj02, m10, m11, adj12)
            return AlignedStamp(Image.wrap(dst), inv, angle, isNewImage = true)
        } finally {
            rot.release()
        }
    }

    internal fun identity3(): Array<DoubleArray> = arrayOf(
        doubleArrayOf(1.0, 0.0, 0.0),
        doubleArrayOf(0.0, 1.0, 0.0),
        doubleArrayOf(0.0, 0.0, 1.0),
    )

    private fun invertAffine3x3(
        a: Double,
        b: Double,
        tx: Double,
        c: Double,
        d: Double,
        ty: Double,
    ): Array<DoubleArray> {
        val det = a * d - b * c
        if (abs(det) < 1e-12) return identity3()
        val ia = d / det
        val ib = -b / det
        val ic = -c / det
        val id = a / det
        val itx = -(ia * tx + ib * ty)
        val ity = -(ic * tx + id * ty)
        return arrayOf(
            doubleArrayOf(ia, ib, itx),
            doubleArrayOf(ic, id, ity),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
    }
}
