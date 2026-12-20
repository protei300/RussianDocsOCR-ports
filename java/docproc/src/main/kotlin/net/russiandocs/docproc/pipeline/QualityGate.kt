package net.russiandocs.docproc.pipeline

import net.russiandocs.docproc.geometry.Chain
import net.russiandocs.docproc.imaging.Geometry
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.modules.DocBox
import net.russiandocs.docproc.modules.QualityNetResult
import net.russiandocs.docproc.postprocess.Box
import net.russiandocs.docproc.tensors.PyNum
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.util.Arrays
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Calibrated thresholds for Layer B document quality evaluation.
 * Port of `document_processing/pipeline/quality_gate.py::QualityGateThresholds`.
 */
public data class QualityGateThresholds(
    // Document size in original-frame pixels (before pipeline resize)
    val docMinSideReject: Double = 250.0,
    val docMaxSideReject: Double = 350.0,
    val docMinSideWarn: Double = 380.0,
    val docMaxSideWarn: Double = 550.0,

    // Primary detector: QualityNet v2 (0.82 MB aspect-preserving ONNX)
    val qnBlurReject: Double = 0.58,
    val qnBlurWarn: Double = 0.22,
    val qnBlurP90Warn: Double = 0.32,
    val qnGlareWarn: Double = 0.72,
    val qnGlareMaxWarn: Double = 0.82,
    // Localized field-aware & specular-spot glare thresholds (calibrated on samples/ + Passports_Damir)
    val qnFieldGlareWarn: Double = 0.48,
    val fieldClip248Warn: Double = 0.25,
    val fieldClipWhitePaperMedianGuard: Double = 215.0,
    val specularSpotMinGray: Double = 235.0,
    val specularSpotMedianDelta: Double = 35.0,
    val specularSpotFracWarn: Double = 0.003,
    val specularSpotDiffWarn: Double = 45.0,
    val specularSpotQnWarn: Double = 0.45,
    val missingFieldSpotFracWarn: Double = 0.002,
    val missingFieldSpotDiffWarn: Double = 30.0,
    val missingFieldInnerQnWarn: Double = 0.45,

    // Deterministic 12-cell Reblur physics + Laplacian fallback when QualityNet is unavailable
    val reblurMedianReject: Double = 0.28,
    val reblurMedianWarn: Double = 0.37,
    val reblurWorst2Warn: Double = 0.25,
    val reblurWorst2MinSupport: Int = 4,
    val reblurDirGapReject: Double = 0.20,
    val reblurDirGapWarn: Double = 0.145,
    val reblurMinSupportReject: Int = 2,
    val blurLapReject: Double = 10.0,
    val blurLapWarn: Double = 25.0,
    val blurLapMinStd: Double = 12.0,

    // Legacy diagnostic thresholds retained for compatibility
    val blurCoefReject: Double = 0.20,
    val blurCoefWarn: Double = 0.50,

    // Photometry on inner 94% of rectified document grayscale (0..255)
    val darkMedianReject: Double = 40.0,
    val darkP95Reject: Double = 65.0,
    val darkMedianWarn: Double = 85.0,
    val darkP95Warn: Double = 110.0,

    val bright250FracReject: Double = 0.75,
    val brightDynRangeReject: Double = 40.0,
    val bright250FracWarn: Double = 0.65,
    val brightDynRangeWarn: Double = 65.0,

    val lowContrastDynReject: Double = 35.0,
    val lowContrastStdReject: Double = 12.0,
    val lowContrastDynWarn: Double = 50.0,
    val lowContrastStdWarn: Double = 16.0,

    // Document type confidence
    val docConfReject: Double = 0.35,
    val docConfWarn: Double = 0.75,

    // Glare (warn-only; localized cell clipping fallback)
    val glareCellClipWarn: Double = 0.38,
    val glareWhitePaperMedianGuard: Double = 215.0,
    val glareBrightLossWarn: Double = 0.15,
    val glareCoefWarn: Double = 0.07,

    // Perspective distortion of Borders quad (warn-only)
    val perspAngleDevWarn: Double = 15.0,
    val perspOppEdgeRatioWarn: Double = 1.35,

    // Edge clipping tolerance on original frame (info-only)
    val clippedTolPx: Double = 2.0,
)

public data class QualityGateReason(
    val code: String,
    val severity: String,
    val value: Double,
    val threshold: Double,
)

public data class QualityGateResult(
    val status: String,
    val mode: String,
    val stopped: Boolean,
    val reasons: List<QualityGateReason>,
    val metrics: Map<String, Any?>,
)

/**
 * Layer B document suitability quality gate.
 * Port of `document_processing/pipeline/quality_gate.py` + `quality_physics.py`.
 */
public object QualityGate {

    public const val DEFAULT_MODE: String = "warn"
    public val VALID_MODES: Set<String> = setOf("off", "warn", "reject")
    public val DEFAULT_THRESHOLDS: QualityGateThresholds = QualityGateThresholds()

    public fun normalizeMode(mode: String?): String {
        if (mode == null) return DEFAULT_MODE
        val norm = mode.trim().lowercase()
        require(norm in VALID_MODES) {
            "quality_gate must be one of $VALID_MODES, got '$mode'"
        }
        return norm
    }

    /**
     * Evaluates Layer B suitability signals for one rectified/cropped document.
     */
    public fun evaluate(
        docImg: Image?,
        frameShape: Pair<Int, Int>? = null,
        documentBox: DocBox? = null,
        segm: List<List<Pt>>? = null,
        preBordersGeom: Chain? = null,
        docConf: Double? = null,
        qualityScores: Map<String, Double>? = null,
        qualityNet: QualityNetResult? = null,
        mode: String = DEFAULT_MODE,
        thresholds: QualityGateThresholds = DEFAULT_THRESHOLDS,
    ): QualityGateResult {
        val normMode = normalizeMode(mode)
        val blurCoef = qualityScores?.get("Blur")
        val glareCoef = qualityScores?.get("Glare")

        val (quadsRot, quadsOrig) = extractQuads(segm, preBordersGeom)

        // 1. Effective document dimensions in original-frame pixels (before resize)
        var docW: Double? = null
        var docH: Double? = null
        when {
            documentBox != null -> {
                docW = max(0.0, documentBox.x2 - documentBox.x1)
                docH = max(0.0, documentBox.y2 - documentBox.y1)
            }
            quadsOrig.isNotEmpty() -> {
                val allPts = quadsOrig.flatten()
                docW = allPts.maxOf { it.x } - allPts.minOf { it.x }
                docH = allPts.maxOf { it.y } - allPts.minOf { it.y }
            }
            frameShape != null -> {
                docH = frameShape.first.toDouble()
                docW = frameShape.second.toDouble()
            }
            docImg != null && !docImg.isEmpty -> {
                docH = docImg.height.toDouble()
                docW = docImg.width.toDouble()
            }
        }
        val docMinSide = if (docW != null && docH != null) PyNum.roundDecimal(min(docW, docH), 1) else null
        val docMaxSide = if (docW != null && docH != null) PyNum.roundDecimal(max(docW, docH), 1) else null

        // 2. Perspective metrics from Borders quads
        val perspQuads = if (quadsOrig.isNotEmpty()) quadsOrig else quadsRot
        var perspMaxAngleDev: Double? = null
        var perspOppEdgeRatio: Double? = null
        if (perspQuads.isNotEmpty()) {
            var maxAngle = 0.0
            var maxRatio = 0.0
            for (q in perspQuads) {
                val (a, r) = quadPerspectiveMetrics(q)
                if (a > maxAngle) maxAngle = a
                if (r > maxRatio) maxRatio = r
            }
            perspMaxAngleDev = PyNum.roundDecimal(maxAngle, 2)
            perspOppEdgeRatio = PyNum.roundDecimal(maxRatio, 4)
        }

        // 3. Clipped edges on original frame (info-only)
        var clippedEdges: Int? = null
        if (quadsOrig.isNotEmpty() && frameShape != null && frameShape.first > 0 && frameShape.second > 0) {
            val fh = frameShape.first
            val fw = frameShape.second
            clippedEdges = quadsOrig.sumOf { clippedEdgesCount(it, fw, fh, thresholds.clippedTolPx) }
        }

        // 4. Photometry + QualityNet v2 (primary) or 12-cell Reblur physics (fallback)
        val photo = computeDocumentPhotometry(docImg)
        val useQn = qualityNet != null && qualityNet.valid
        val phys = if (useQn) null else computeEarlyQualityPhysics(docImg)

        val metrics = LinkedHashMap<String, Any?>()
        metrics["doc_min_side"] = docMinSide
        metrics["doc_max_side"] = docMaxSide
        metrics["doc_conf"] = docConf?.let { PyNum.roundDecimal(it, 4) }
        metrics["blur_source"] = if (useQn) "quality_net" else "physics"
        metrics["qn_blur_risk"] = if (useQn) qualityNet.blurRisk else null
        metrics["qn_blur_p90"] = if (useQn) qualityNet.blurP90 else null
        metrics["qn_glare_risk"] = if (useQn) qualityNet.glareRisk else null
        metrics["qn_glare_max"] = if (useQn) qualityNet.glareMax else null
        metrics["qn_info_cells"] = if (useQn) qualityNet.infoCells else null
        metrics["blur_coef"] = blurCoef?.let { PyNum.roundDecimal(it, 4) }
        metrics["glare_coef"] = glareCoef?.let { PyNum.roundDecimal(it, 4) }
        metrics["lap_var_norm1000"] = photo["lap_var_norm1000"]
        metrics["q_reblur_median"] = phys?.qReblurMedian
        metrics["q_reblur_worst2"] = phys?.qReblurWorst2
        metrics["q_dir_gap"] = phys?.qDirGap
        metrics["support_cells"] = phys?.supportCells
        metrics["low_energy_cells"] = phys?.lowEnergyCells
        metrics["max_cell_clip250"] = phys?.maxCellClip250
        metrics["max_cell_bright_loss"] = phys?.maxCellBrightLoss
        metrics["photo_median"] = photo["photo_median"]
        metrics["photo_p95"] = photo["photo_p95"]
        metrics["photo_std"] = photo["photo_std"]
        metrics["photo_dyn_range"] = photo["photo_dyn_range"]
        metrics["photo_bright250_frac"] = photo["photo_bright250_frac"]
        metrics["persp_max_angle_dev"] = perspMaxAngleDev
        metrics["persp_opp_edge_ratio"] = perspOppEdgeRatio
        metrics["quad_clipped_edges"] = clippedEdges

        val reasons = ArrayList<QualityGateReason>()

        // Rule 1: doc_too_small
        if (docMinSide != null && docMaxSide != null) {
            when {
                docMinSide < thresholds.docMinSideReject ->
                    reasons += reason("doc_too_small", "reject", docMinSide, thresholds.docMinSideReject)
                docMaxSide < thresholds.docMaxSideReject ->
                    reasons += reason("doc_too_small", "reject", docMaxSide, thresholds.docMaxSideReject)
                docMinSide < thresholds.docMinSideWarn ->
                    reasons += reason("doc_too_small", "warn", docMinSide, thresholds.docMinSideWarn)
                docMaxSide < thresholds.docMaxSideWarn ->
                    reasons += reason("doc_too_small", "warn", docMaxSide, thresholds.docMaxSideWarn)
            }
        }

        // Rule 2: blur (QualityNet v2 primary; 12-cell Reblur + Laplacian fallback)
        val lap = photo["lap_var_norm1000"]
        val pStd = photo["photo_std"]
        if (useQn) {
            val qnBr = qualityNet.blurRisk
            val qnBp90 = qualityNet.blurP90
            when {
                qnBr >= thresholds.qnBlurReject ->
                    reasons += reason("blur", "reject", qnBr, thresholds.qnBlurReject)
                qnBr >= thresholds.qnBlurWarn ->
                    reasons += reason("blur", "warn", qnBr, thresholds.qnBlurWarn)
                qnBp90 >= thresholds.qnBlurP90Warn ->
                    reasons += reason("blur", "warn", qnBp90, thresholds.qnBlurP90Warn)
            }
        } else if (phys != null) {
            val lapReliable = lap != null && pStd != null && pStd >= thresholds.blurLapMinStd
            val qMed = phys.qReblurMedian
            val qW2 = phys.qReblurWorst2
            val qDir = phys.qDirGap
            val sup = phys.supportCells
            when {
                qMed != null && qMed < thresholds.reblurMedianReject ->
                    reasons += reason("blur", "reject", qMed, thresholds.reblurMedianReject)
                qDir != null && qDir >= thresholds.reblurDirGapReject ->
                    reasons += reason("blur", "reject", qDir, thresholds.reblurDirGapReject)
                lapReliable && lap < thresholds.blurLapReject ->
                    reasons += reason("blur", "reject", lap, thresholds.blurLapReject)
                phys.valid && sup <= thresholds.reblurMinSupportReject ->
                    reasons += reason("blur", "reject", sup.toDouble(), thresholds.reblurMinSupportReject.toDouble())
                qMed != null && qMed < thresholds.reblurMedianWarn ->
                    reasons += reason("blur", "warn", qMed, thresholds.reblurMedianWarn)
                qW2 != null && sup >= thresholds.reblurWorst2MinSupport && qW2 < thresholds.reblurWorst2Warn ->
                    reasons += reason("blur", "warn", qW2, thresholds.reblurWorst2Warn)
                qDir != null && qDir >= thresholds.reblurDirGapWarn ->
                    reasons += reason("blur", "warn", qDir, thresholds.reblurDirGapWarn)
                lapReliable && lap < thresholds.blurLapWarn ->
                    reasons += reason("blur", "warn", lap, thresholds.blurLapWarn)
            }
        }

        // Rule 3: too_dark
        val pMed = photo["photo_median"]
        val p95 = photo["photo_p95"]
        if (pMed != null && p95 != null) {
            when {
                pMed < thresholds.darkMedianReject && p95 < thresholds.darkP95Reject ->
                    reasons += reason("too_dark", "reject", pMed, thresholds.darkMedianReject)
                pMed < thresholds.darkMedianWarn ->
                    reasons += reason("too_dark", "warn", pMed, thresholds.darkMedianWarn)
                p95 < thresholds.darkP95Warn ->
                    reasons += reason("too_dark", "warn", p95, thresholds.darkP95Warn)
            }
        }

        // Rule 4: too_bright (gated by dynamic range to protect white-paper scans)
        val b250 = photo["photo_bright250_frac"]
        val dyn = photo["photo_dyn_range"]
        if (b250 != null && dyn != null) {
            when {
                b250 > thresholds.bright250FracReject && dyn < thresholds.brightDynRangeReject ->
                    reasons += reason("too_bright", "reject", b250, thresholds.bright250FracReject)
                b250 > thresholds.bright250FracWarn && dyn < thresholds.brightDynRangeWarn ->
                    reasons += reason("too_bright", "warn", b250, thresholds.bright250FracWarn)
            }
        }

        // Rule 5: low_contrast
        if (dyn != null && pStd != null) {
            when {
                dyn < thresholds.lowContrastDynReject ->
                    reasons += reason("low_contrast", "reject", dyn, thresholds.lowContrastDynReject)
                pStd < thresholds.lowContrastStdReject ->
                    reasons += reason("low_contrast", "reject", pStd, thresholds.lowContrastStdReject)
                dyn < thresholds.lowContrastDynWarn ->
                    reasons += reason("low_contrast", "warn", dyn, thresholds.lowContrastDynWarn)
                pStd < thresholds.lowContrastStdWarn ->
                    reasons += reason("low_contrast", "warn", pStd, thresholds.lowContrastStdWarn)
            }
        }

        // Rule 6: low_doc_conf
        if (docConf != null) {
            when {
                docConf < thresholds.docConfReject ->
                    reasons += reason("low_doc_conf", "reject", docConf, thresholds.docConfReject)
                docConf < thresholds.docConfWarn ->
                    reasons += reason("low_doc_conf", "warn", docConf, thresholds.docConfWarn)
            }
        }

        // Rule 7: glare (warn-only)
        if (useQn) {
            val qnGr = qualityNet.glareRisk
            val qnGmax = qualityNet.glareMax
            when {
                qnGr >= thresholds.qnGlareWarn ->
                    reasons += reason("glare", "warn", qnGr, thresholds.qnGlareWarn)
                qnGmax >= thresholds.qnGlareMaxWarn ->
                    reasons += reason("glare", "warn", qnGmax, thresholds.qnGlareMaxWarn)
            }
        } else if (phys != null) {
            val mClip = phys.maxCellClip250
            val mBloss = phys.maxCellBrightLoss
            when {
                pMed != null && pMed < thresholds.glareWhitePaperMedianGuard &&
                    mClip != null && mClip >= thresholds.glareCellClipWarn ->
                    reasons += reason("glare", "warn", mClip, thresholds.glareCellClipWarn)
                mBloss != null && mBloss >= thresholds.glareBrightLossWarn ->
                    reasons += reason("glare", "warn", mBloss, thresholds.glareBrightLossWarn)
            }
        }

        // Rule 8: extreme_perspective (warn-only)
        if (perspMaxAngleDev != null && perspMaxAngleDev > thresholds.perspAngleDevWarn) {
            reasons += reason("extreme_perspective", "warn", perspMaxAngleDev, thresholds.perspAngleDevWarn)
        } else if (perspOppEdgeRatio != null && perspOppEdgeRatio > thresholds.perspOppEdgeRatioWarn) {
            reasons += reason("extreme_perspective", "warn", perspOppEdgeRatio, thresholds.perspOppEdgeRatioWarn)
        }

        // Rule 9: doc_clipped (info-only, never elevates status to warn/reject)
        if (clippedEdges != null && clippedEdges > 0) {
            reasons += reason("doc_clipped", "info", clippedEdges.toDouble(), 1.0)
        }

        val hasReject = reasons.any { it.severity == "reject" }
        val hasWarn = reasons.any { it.severity == "warn" }
        val status = when {
            hasReject -> "reject"
            hasWarn -> "warn"
            else -> "pass"
        }

        return QualityGateResult(
            status = status,
            mode = normMode,
            stopped = normMode == "reject" && status == "reject",
            reasons = reasons,
            metrics = metrics,
        )
    }

    private val NON_TEXT_FIELD_LABELS: Set<String> = setOf("Face", "Signature", "Stamp", "CoatOfArms")
    private val SPECULAR_EXCLUDE_LABELS: Set<String> = setOf("Face", "CoatOfArms", "Stamp")

    private val REQUIRED_FIELDS_BY_PREFIX: List<Pair<String, List<String>>> = listOf(
        "INTPASSPORT_" to listOf("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"),
        "EXTPASSPORT" to listOf("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"),
        "DL_" to listOf("Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"),
        "SNILS_" to listOf("Last_name_ru", "First_name_ru", "Licence_number"),
        "STS_" to listOf("Licence_number", "Reg_number"),
    )

    private fun requiredFieldsForDocType(docType: String?): List<String> {
        if (docType.isNullOrEmpty() || docType.startsWith("INTPASSPORTADDR")) return emptyList()
        for ((prefix, fields) in REQUIRED_FIELDS_BY_PREFIX) {
            if (docType.startsWith(prefix)) return fields
        }
        return emptyList()
    }

    private fun histMedianU8(hist: IntArray, count: Int): Double {
        if (count <= 0) return 0.0
        val halfLo = (count - 1) / 2
        val halfHi = count / 2
        var acc = 0
        var vLo = 0
        var vHi = 0
        var foundLo = false
        for (b in 0 until 256) {
            acc += hist[b]
            if (!foundLo && acc > halfLo) {
                vLo = b
                foundLo = true
            }
            if (acc > halfHi) {
                vHi = b
                break
            }
        }
        return 0.5 * (vLo + vHi)
    }

    /**
     * Projects localized glare signals onto detected text-field bounding boxes and detects
     * box-independent specular hotspots / field-erasing glare without extra model runs.
     */
    public fun applyFieldGlareCheck(
        gate: QualityGateResult,
        docImg: Image?,
        boxes: List<Box>,
        glareMap: FloatArray? = null,
        docType: String? = null,
        thresholds: QualityGateThresholds = DEFAULT_THRESHOLDS,
    ): QualityGateResult {
        if (docImg == null || docImg.isEmpty || docImg.width <= 0 || docImg.height <= 0) {
            return gate
        }
        val h = docImg.height
        val w = docImg.width
        val pMed = (gate.metrics["photo_median"] as? Number)?.toDouble()
        val allowClip = pMed != null && pMed < thresholds.fieldClipWhitePaperMedianGuard
        val gmap = if (glareMap != null && glareMap.size >= 32 * 32) glareMap else null

        val grayMat = if (allowClip) toGrayU8Mat(docImg.mat) else null
        try {
            val grayBytes = if (grayMat != null) readContinuousU8(grayMat) else null
            val scale = min(1.0, 512.0 / max(h, w).toDouble())
            var maxFieldQn = 0.0
            var maxFieldClip = 0.0
            val glaredFields = ArrayList<String>()
            val seen = HashSet<String>()
            val detectedLabels = HashSet<String>()
            val excludedRects = ArrayList<IntArray>()

            for (box in boxes) {
                val label = box.label
                if (label.isEmpty()) continue
                detectedLabels += label
                if (box.x2 <= box.x1 || box.y2 <= box.y1) continue

                if (label in SPECULAR_EXCLUDE_LABELS) {
                    val ex1 = PyNum.roundHalfEvenToInt(box.x1).coerceIn(0, w - 1)
                    val ey1 = PyNum.roundHalfEvenToInt(box.y1).coerceIn(0, h - 1)
                    val ex2 = PyNum.roundHalfEvenToInt(box.x2).coerceIn(ex1 + 1, w)
                    val ey2 = PyNum.roundHalfEvenToInt(box.y2).coerceIn(ey1 + 1, h)
                    excludedRects += intArrayOf(ex1, ey1, ex2, ey2)
                }
                if (label in NON_TEXT_FIELD_LABELS) continue

                var qnVal = 0.0
                if (gmap != null) {
                    val gx1 = floor(box.x1 * scale / 16.0).toInt().coerceIn(0, 31)
                    val gy1 = floor(box.y1 * scale / 16.0).toInt().coerceIn(0, 31)
                    val gx2 = floor(max(box.x1, box.x2 - 1e-3) * scale / 16.0).toInt().coerceIn(gx1, 31)
                    val gy2 = floor(max(box.y1, box.y2 - 1e-3) * scale / 16.0).toInt().coerceIn(gy1, 31)
                    for (gy in gy1..gy2) {
                        val rowOff = gy * 32
                        for (gx in gx1..gx2) {
                            val v = gmap[rowOff + gx].toDouble()
                            if (v > qnVal) qnVal = v
                        }
                    }
                    if (qnVal > maxFieldQn) maxFieldQn = qnVal
                }

                var clipVal = 0.0
                if (grayBytes != null) {
                    val ix1 = PyNum.roundHalfEvenToInt(box.x1).coerceIn(0, w - 1)
                    val iy1 = PyNum.roundHalfEvenToInt(box.y1).coerceIn(0, h - 1)
                    val ix2 = PyNum.roundHalfEvenToInt(box.x2).coerceIn(ix1 + 1, w)
                    val iy2 = PyNum.roundHalfEvenToInt(box.y2).coerceIn(iy1 + 1, h)
                    var clipped = 0
                    val total = (iy2 - iy1) * (ix2 - ix1)
                    if (total > 0) {
                        for (y in iy1 until iy2) {
                            val rowOff = y * w
                            for (x in ix1 until ix2) {
                                if ((grayBytes[rowOff + x].toInt() and 0xFF) >= 248) clipped++
                            }
                        }
                        clipVal = clipped.toDouble() / total.toDouble()
                        if (clipVal > maxFieldClip) maxFieldClip = clipVal
                    }
                }

                if (qnVal >= thresholds.qnFieldGlareWarn || clipVal >= thresholds.fieldClip248Warn) {
                    if (seen.add(label)) {
                        glaredFields += label
                    }
                }
            }

            // Step 2: Box-independent specular hotspot (8-connected BFS on saturated inner pixels)
            var spotFrac = 0.0
            var spotQn = 0.0
            var spotDiff = 0.0
            if (grayBytes != null && pMed != null) {
                val my = max(1, PyNum.roundHalfEvenToInt(h * 0.05))
                val mx = max(1, PyNum.roundHalfEvenToInt(w * 0.05))
                if (h > 2 * my && w > 2 * mx) {
                    val satThr = max(
                        thresholds.specularSpotMinGray,
                        pMed + thresholds.specularSpotMedianDelta,
                    )
                    val sat = ByteArray(h * w)
                    for (y in my until h - my) {
                        val rowOff = y * w
                        for (x in mx until w - mx) {
                            if ((grayBytes[rowOff + x].toInt() and 0xFF).toDouble() >= satThr) {
                                sat[rowOff + x] = 1
                            }
                        }
                    }
                    for (r in excludedRects) {
                        for (y in r[1] until r[3]) {
                            val rowOff = y * w
                            for (x in r[0] until r[2]) {
                                sat[rowOff + x] = 0
                            }
                        }
                    }

                    val visited = ByteArray(h * w)
                    val queue = IntArray(h * w)
                    var bestArea = 0
                    var bestX1 = 0
                    var bestY1 = 0
                    var bestX2 = 0
                    var bestY2 = 0
                    for (y in my until h - my) {
                        val rowOff = y * w
                        for (x in mx until w - mx) {
                            val start = rowOff + x
                            if (sat[start].toInt() == 0 || visited[start].toInt() != 0) continue
                            var head = 0
                            var tail = 0
                            queue[tail++] = start
                            visited[start] = 1
                            var minX = x
                            var maxX = x
                            var minY = y
                            var maxY = y
                            while (head < tail) {
                                val cur = queue[head++]
                                val cy = cur / w
                                val cx = cur - cy * w
                                if (cx < minX) minX = cx
                                if (cx > maxX) maxX = cx
                                if (cy < minY) minY = cy
                                if (cy > maxY) maxY = cy
                                for (dy in -1..1) {
                                    val ny = cy + dy
                                    if (ny < my || ny >= h - my) continue
                                    val nRow = ny * w
                                    for (dx in -1..1) {
                                        if (dx == 0 && dy == 0) continue
                                        val nx = cx + dx
                                        if (nx < mx || nx >= w - mx) continue
                                        val nIdx = nRow + nx
                                        if (sat[nIdx].toInt() != 0 && visited[nIdx].toInt() == 0) {
                                            visited[nIdx] = 1
                                            queue[tail++] = nIdx
                                        }
                                    }
                                }
                            }
                            if (tail > bestArea) {
                                bestArea = tail
                                bestX1 = minX
                                bestY1 = minY
                                bestX2 = maxX + 1
                                bestY2 = maxY + 1
                            }
                        }
                    }

                    if (bestArea > 0) {
                        spotFrac = bestArea.toDouble() / (h.toDouble() * w.toDouble())
                        val bw = bestX2 - bestX1
                        val bh = bestY2 - bestY1
                        if (gmap != null) {
                            val gx1 = floor(bestX1 * scale / 16.0).toInt().coerceIn(0, 31)
                            val gy1 = floor(bestY1 * scale / 16.0).toInt().coerceIn(0, 31)
                            val gx2 = floor(max(bestX1, bestX2 - 1) * scale / 16.0).toInt().coerceIn(gx1, 31)
                            val gy2 = floor(max(bestY1, bestY2 - 1) * scale / 16.0).toInt().coerceIn(gy1, 31)
                            for (gy in gy1..gy2) {
                                val rowOff = gy * 32
                                for (gx in gx1..gx2) {
                                    val v = gmap[rowOff + gx].toDouble()
                                    if (v > spotQn) spotQn = v
                                }
                            }
                        }
                        val px1 = max(0, bestX1 - bw)
                        val py1 = max(0, bestY1 - bh)
                        val px2 = min(w, bestX1 + 2 * bw)
                        val py2 = min(h, bestY1 + 2 * bh)
                        val bgHist = IntArray(256)
                        var bgCount = 0
                        for (yy in py1 until py2) {
                            val rowOff = yy * w
                            for (xx in px1 until px2) {
                                if (sat[rowOff + xx].toInt() == 0) {
                                    bgHist[grayBytes[rowOff + xx].toInt() and 0xFF]++
                                    bgCount++
                                }
                            }
                        }
                        var fgSum = 0L
                        var fgCount = 0
                        for (yy in bestY1 until bestY2) {
                            val rowOff = yy * w
                            for (xx in bestX1 until bestX2) {
                                if (sat[rowOff + xx].toInt() != 0) {
                                    fgSum += (grayBytes[rowOff + xx].toInt() and 0xFF)
                                    fgCount++
                                }
                            }
                        }
                        if (bgCount > 0 && fgCount > 0) {
                            spotDiff = (fgSum.toDouble() / fgCount.toDouble()) - histMedianU8(bgHist, bgCount)
                        }
                    }
                }
            }

            var innerQnMax = 0.0
            if (gmap != null) {
                val vh = PyNum.roundHalfEvenToInt(h * scale / 16.0).coerceIn(1, 32)
                val vw = PyNum.roundHalfEvenToInt(w * scale / 16.0).coerceIn(1, 32)
                val y0 = if (vh >= 6) 1 else 0
                val y1 = if (vh >= 6) vh - 1 else vh
                val x0 = if (vw >= 6) 1 else 0
                val x1 = if (vw >= 6) vw - 1 else vw
                for (gy in y0 until y1) {
                    val cyDoc = (gy + 0.5) * 16.0 / scale
                    val rowOff = gy * 32
                    for (gx in x0 until x1) {
                        val cxDoc = (gx + 0.5) * 16.0 / scale
                        var inExcluded = false
                        for (r in excludedRects) {
                            if (cxDoc >= r[0] && cxDoc <= r[2] && cyDoc >= r[1] && cyDoc <= r[3]) {
                                inExcluded = true
                                break
                            }
                        }
                        if (inExcluded) continue
                        val v = gmap[rowOff + gx].toDouble()
                        if (v > innerQnMax) innerQnMax = v
                    }
                }
            }

            // Step 3: Missing required fields check
            val reqFields = requiredFieldsForDocType(docType)
            val missingReq = if (reqFields.isNotEmpty()) {
                reqFields.filter { it !in detectedLabels }
            } else {
                emptyList()
            }

            val strongSpotWarn =
                spotFrac >= thresholds.specularSpotFracWarn &&
                    spotDiff >= thresholds.specularSpotDiffWarn &&
                    spotQn >= thresholds.specularSpotQnWarn
            val missingFieldGlareWarn =
                missingReq.isNotEmpty() && (
                    (spotFrac >= thresholds.missingFieldSpotFracWarn &&
                        spotDiff >= thresholds.missingFieldSpotDiffWarn) ||
                        innerQnMax >= thresholds.missingFieldInnerQnWarn
                    )
            val glareMissingFields = if (missingFieldGlareWarn) missingReq else emptyList()

            val updatedMetrics = LinkedHashMap<String, Any?>(gate.metrics)
            updatedMetrics["field_glare_max"] = if (gmap != null) PyNum.roundDecimal(maxFieldQn, 4) else null
            updatedMetrics["field_clip248_max"] = if (grayBytes != null) PyNum.roundDecimal(maxFieldClip, 4) else null
            updatedMetrics["glared_fields"] = glaredFields
            updatedMetrics["specular_spot_frac"] = if (grayBytes != null) PyNum.roundDecimal(spotFrac, 5) else null
            updatedMetrics["specular_spot_qn"] = if (grayBytes != null && gmap != null) PyNum.roundDecimal(spotQn, 4) else null
            updatedMetrics["specular_spot_diff"] = if (grayBytes != null) PyNum.roundDecimal(spotDiff, 1) else null
            updatedMetrics["inner_glare_max"] = if (gmap != null) PyNum.roundDecimal(innerQnMax, 4) else null
            updatedMetrics["glare_missing_fields"] = glareMissingFields

            val updatedReasons = ArrayList<QualityGateReason>(gate.reasons)
            var updatedStatus = gate.status
            if (glaredFields.isNotEmpty() || strongSpotWarn || missingFieldGlareWarn) {
                val hasGlare = updatedReasons.any { it.code == "glare" }
                if (!hasGlare) {
                    when {
                        glaredFields.isNotEmpty() -> {
                            if (maxFieldClip >= thresholds.fieldClip248Warn && maxFieldQn < thresholds.qnFieldGlareWarn) {
                                updatedReasons += reason("glare", "warn", maxFieldClip, thresholds.fieldClip248Warn)
                            } else {
                                updatedReasons += reason("glare", "warn", maxFieldQn, thresholds.qnFieldGlareWarn)
                            }
                        }
                        strongSpotWarn -> {
                            updatedReasons += reason("glare", "warn", spotQn, thresholds.specularSpotQnWarn)
                        }
                        innerQnMax >= thresholds.missingFieldInnerQnWarn -> {
                            updatedReasons += reason("glare", "warn", innerQnMax, thresholds.missingFieldInnerQnWarn)
                        }
                        else -> {
                            updatedReasons += reason("glare", "warn", spotFrac, thresholds.missingFieldSpotFracWarn)
                        }
                    }
                }
                if (updatedStatus == "pass") {
                    updatedStatus = "warn"
                }
            }

            return gate.copy(
                status = updatedStatus,
                reasons = updatedReasons,
                metrics = updatedMetrics,
            )
        } finally {
            grayMat?.release()
        }
    }

    /** Inner-94% grayscale 256-bin histogram photometry and normalized Laplacian sharpness. */
    public fun computeDocumentPhotometry(docImg: Image?): Map<String, Double> {
        if (docImg == null || docImg.isEmpty || docImg.width <= 0 || docImg.height <= 0) {
            return emptyMap()
        }
        val gray = toGrayU8Mat(docImg.mat) ?: return emptyMap()
        var innerSub: Mat? = null
        var g1000: Mat? = null
        var lap: Mat? = null
        var meanMat: MatOfDouble? = null
        var stdMat: MatOfDouble? = null
        try {
            val h = gray.rows()
            val w = gray.cols()
            val mh = if (h > 40 && w > 40) (h * 0.03).toInt() else 0
            val mw = if (h > 40 && w > 40) (w * 0.03).toInt() else 0
            val inner = if (mh > 0 && mw > 0 && h - 2 * mh > 0 && w - 2 * mw > 0) {
                gray.submat(Rect(mw, mh, w - 2 * mw, h - 2 * mh)).also { innerSub = it }
            } else {
                gray
            }

            val stats = u8HistStats(inner)

            val ih = inner.rows()
            val iw = inner.cols()
            val scale1000 = 1000.0 / max(max(ih, iw), 1).toDouble()
            val nw = max(2, PyNum.roundHalfEvenToInt(iw * scale1000))
            val nh = max(2, PyNum.roundHalfEvenToInt(ih * scale1000))
            val interp = if (scale1000 < 1.0) Imgproc.INTER_AREA else Imgproc.INTER_LINEAR
            val resized = Mat().also { g1000 = it }
            Imgproc.resize(inner, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, interp)

            val lapMat = Mat().also { lap = it }
            Imgproc.Laplacian(resized, lapMat, CvType.CV_64F)
            val m = MatOfDouble().also { meanMat = it }
            val s = MatOfDouble().also { stdMat = it }
            Core.meanStdDev(lapMat, m, s)
            val stdVal = s.toArray().firstOrNull() ?: 0.0
            val lapVar = stdVal * stdVal

            return linkedMapOf(
                "photo_median" to PyNum.roundDecimal(stats.p50, 2),
                "photo_p5" to PyNum.roundDecimal(stats.p5, 2),
                "photo_p95" to PyNum.roundDecimal(stats.p95, 2),
                "photo_dyn_range" to PyNum.roundDecimal(stats.p95 - stats.p5, 2),
                "photo_std" to PyNum.roundDecimal(stats.std, 2),
                "photo_bright250_frac" to PyNum.roundDecimal(stats.bright250Frac, 4),
                "lap_var_norm1000" to PyNum.roundDecimal(lapVar, 2),
            )
        } finally {
            stdMat?.release()
            meanMat?.release()
            lap?.release()
            g1000?.release()
            innerSub?.release()
            gray.release()
        }
    }

    internal data class PhysicsResult(
        val valid: Boolean,
        val supportCells: Int = 0,
        val lowEnergyCells: Int = 0,
        val qReblurMedian: Double? = null,
        val qReblurWorst2: Double? = null,
        val qDirGap: Double? = null,
        val maxCellClip250: Double? = null,
        val maxCellBrightLoss: Double? = null,
    )

    /** Deterministic 12-cell Reblur physics fallback matching `quality_physics.py`. */
    internal fun computeEarlyQualityPhysics(
        docImg: Image?,
        maxSide: Int = 1000,
        minEnergyPerPx: Double = 200.0,
    ): PhysicsResult {
        if (docImg == null || docImg.isEmpty || docImg.width < 16 || docImg.height < 16) {
            return PhysicsResult(valid = false)
        }
        val gray0 = toGrayU8Mat(docImg.mat) ?: return PhysicsResult(valid = false)
        var innerSub: Mat? = null
        var grayScaled: Mat? = null
        var kernel: Mat? = null
        var soft: Mat? = null
        var gxMat: Mat? = null
        var gyMat: Mat? = null
        var sxMat: Mat? = null
        var syMat: Mat? = null
        try {
            val h0 = gray0.rows()
            val w0 = gray0.cols()
            if (h0 < 16 || w0 < 16) return PhysicsResult(valid = false)
            val mh = if (h0 > 40 && w0 > 40) (h0 * 0.03).toInt() else 0
            val mw = if (h0 > 40 && w0 > 40) (w0 * 0.03).toInt() else 0
            val inner = if (mh > 0 && mw > 0 && h0 - 2 * mh > 0 && w0 - 2 * mw > 0) {
                gray0.submat(Rect(mw, mh, w0 - 2 * mw, h0 - 2 * mh)).also { innerSub = it }
            } else {
                gray0
            }

            val ih = inner.rows()
            val iw = inner.cols()
            val m = max(ih, iw)
            val gray = if (m > maxSide && m > 0) {
                val scale = maxSide.toDouble() / m.toDouble()
                val nw = max(2, PyNum.roundHalfEvenToInt(iw * scale))
                val nh = max(2, PyNum.roundHalfEvenToInt(ih * scale))
                Mat().also {
                    grayScaled = it
                    Imgproc.resize(inner, it, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                }
            } else {
                inner
            }

            val h = gray.rows()
            val w = gray.cols()
            val k = Mat(1, 5, CvType.CV_32F).also {
                kernel = it
                it.put(0, 0, floatArrayOf(1.0f / 16f, 4.0f / 16f, 6.0f / 16f, 4.0f / 16f, 1.0f / 16f))
            }
            val softMat = if (h < 3 || w < 3) {
                gray.clone().also { soft = it }
            } else {
                Mat().also {
                    soft = it
                    Imgproc.sepFilter2D(gray, it, CvType.CV_8U, k, k, org.opencv.core.Point(-1.0, -1.0), 0.0, Core.BORDER_REPLICATE)
                }
            }

            val gxM = Mat().also { gxMat = it }
            val gyM = Mat().also { gyMat = it }
            val sxM = Mat().also { sxMat = it }
            val syM = Mat().also { syMat = it }
            if (h < 3 || w < 3) {
                gxM.create(h, w, CvType.CV_16S); gxM.setTo(org.opencv.core.Scalar.all(0.0))
                gyM.create(h, w, CvType.CV_16S); gyM.setTo(org.opencv.core.Scalar.all(0.0))
                sxM.create(h, w, CvType.CV_16S); sxM.setTo(org.opencv.core.Scalar.all(0.0))
                syM.create(h, w, CvType.CV_16S); syM.setTo(org.opencv.core.Scalar.all(0.0))
            } else {
                Imgproc.Sobel(gray, gxM, CvType.CV_16S, 1, 0, 3, 1.0, 0.0, Core.BORDER_REPLICATE)
                Imgproc.Sobel(gray, gyM, CvType.CV_16S, 0, 1, 3, 1.0, 0.0, Core.BORDER_REPLICATE)
                Imgproc.Sobel(softMat, sxM, CvType.CV_16S, 1, 0, 3, 1.0, 0.0, Core.BORDER_REPLICATE)
                Imgproc.Sobel(softMat, syM, CvType.CV_16S, 0, 1, 3, 1.0, 0.0, Core.BORDER_REPLICATE)
            }

            val n = h * w
            val gBytes = readContinuousU8(gray)
            val gxArr = readContinuousI16(gxM)
            val gyArr = readContinuousI16(gyM)
            val sxArr = readContinuousI16(sxM)
            val syArr = readContinuousI16(syM)

            var e0Global = 0L
            for (i in 0 until n) {
                val gx = gxArr[i].toLong()
                val gy = gyArr[i].toLong()
                e0Global += gx * gx + gy * gy
            }
            val globalEpp = e0Global.toDouble() / max(1, n).toDouble()

            val cols = if (h >= w) 3 else 4
            val rows = if (h >= w) 4 else 3
            val xs = IntArray(cols + 1) { i -> (i * w) / cols }
            val ys = IntArray(rows + 1) { j -> (j * h) / rows }

            val qSupported = ArrayList<Double>(cols * rows)
            val qXSupported = ArrayList<Double>(cols * rows)
            val qYSupported = ArrayList<Double>(cols * rows)
            var lowEnergyCells = 0
            var maxCellClip250 = 0.0
            var maxCellBrightLoss = 0.0
            val hist = LongArray(256)

            for (r in 0 until rows) {
                val y1 = ys[r]
                val y2 = ys[r + 1]
                for (c in 0 until cols) {
                    val x1 = xs[c]
                    val x2 = xs[c + 1]
                    val area = max(1, (y2 - y1) * (x2 - x1))
                    var e0 = 0L
                    var e1 = 0L
                    var e0x = 0L
                    var e1x = 0L
                    var e0y = 0L
                    var e1y = 0L
                    Arrays.fill(hist, 0L)

                    for (y in y1 until y2) {
                        val rowOff = y * w
                        for (x in x1 until x2) {
                            val idx = rowOff + x
                            val gx = gxArr[idx].toLong()
                            val gy = gyArr[idx].toLong()
                            val sx = sxArr[idx].toLong()
                            val sy = syArr[idx].toLong()
                            val gxx = gx * gx
                            val gyy = gy * gy
                            val sxx = sx * sx
                            val syy = sy * sy
                            e0x += gxx
                            e0y += gyy
                            e1x += sxx
                            e1y += syy
                            e0 += gxx + gyy
                            e1 += sxx + syy
                            hist[gBytes[idx].toInt() and 0xFF]++
                        }
                    }

                    val epp = e0.toDouble() / area.toDouble()
                    var clipSum = 0L
                    for (b in 250 until 256) clipSum += hist[b]
                    var bright235Sum = clipSum
                    for (b in 235 until 250) bright235Sum += hist[b]
                    val clip250 = clipSum.toDouble() / area.toDouble()
                    val bright235 = bright235Sum.toDouble() / area.toDouble()

                    if (epp >= minEnergyPerPx && e0 > 0L) {
                        qSupported += 1.0 - e1.toDouble() / e0.toDouble()
                    } else {
                        lowEnergyCells++
                    }

                    if (e0x.toDouble() / area.toDouble() >= minEnergyPerPx * 0.4 && e0x > 0L) {
                        qXSupported += 1.0 - e1x.toDouble() / e0x.toDouble()
                    }
                    if (e0y.toDouble() / area.toDouble() >= minEnergyPerPx * 0.4 && e0y > 0L) {
                        qYSupported += 1.0 - e1y.toDouble() / e0y.toDouble()
                    }

                    if (clip250 > maxCellClip250) maxCellClip250 = clip250
                    val relE = epp / max(globalEpp, 1.0)
                    val brightLoss = bright235 * max(0.0, 1.0 - min(1.0, relE / 0.35))
                    if (brightLoss > maxCellBrightLoss) maxCellBrightLoss = brightLoss
                }
            }

            qSupported.sort()
            val support = qSupported.size
            val qMedian = if (support > 0) PyNum.roundDecimal(medianSorted(qSupported), 4) else null
            val qWorst2 = when {
                support >= 2 -> PyNum.roundDecimal((qSupported[0] + qSupported[1]) / 2.0, 4)
                support == 1 -> PyNum.roundDecimal(qSupported[0], 4)
                else -> null
            }

            var dirGap: Double? = null
            if (qXSupported.isNotEmpty() && qYSupported.isNotEmpty()) {
                qXSupported.sort()
                qYSupported.sort()
                dirGap = PyNum.roundDecimal(abs(medianSorted(qXSupported) - medianSorted(qYSupported)), 4)
            }

            return PhysicsResult(
                valid = true,
                supportCells = support,
                lowEnergyCells = lowEnergyCells,
                qReblurMedian = qMedian,
                qReblurWorst2 = qWorst2,
                qDirGap = dirGap,
                maxCellClip250 = PyNum.roundDecimal(maxCellClip250, 4),
                maxCellBrightLoss = PyNum.roundDecimal(maxCellBrightLoss, 4),
            )
        } finally {
            syMat?.release()
            sxMat?.release()
            gyMat?.release()
            gxMat?.release()
            soft?.release()
            kernel?.release()
            grayScaled?.release()
            innerSub?.release()
            gray0.release()
        }
    }

    private data class HistStats(
        val p5: Double,
        val p50: Double,
        val p95: Double,
        val std: Double,
        val bright250Frac: Double,
    )

    private fun u8HistStats(gray: Mat): HistStats {
        val h = gray.rows()
        val w = gray.cols()
        val nPx = h * w
        val hist = LongArray(256)
        if (gray.isContinuous) {
            val buf = ByteArray(nPx)
            gray.get(0, 0, buf)
            for (i in 0 until nPx) {
                hist[buf[i].toInt() and 0xFF]++
            }
        } else {
            val row = ByteArray(w)
            for (y in 0 until h) {
                gray.get(y, 0, row)
                for (x in 0 until w) {
                    hist[row[x].toInt() and 0xFF]++
                }
            }
        }

        val cdf = LongArray(256)
        var acc = 0L
        for (i in 0 until 256) {
            acc += hist[i]
            cdf[i] = acc
        }

        fun pct(q: Double): Double {
            val pos = (q / 100.0) * (nPx - 1)
            val lo = floor(pos).toInt()
            val hi = ceil(pos).toInt()
            val vLo = searchSortedLeft(cdf, lo + 1L)
            if (hi == lo) return vLo.toDouble()
            val vHi = searchSortedLeft(cdf, hi + 1L)
            return vLo + (pos - lo) * (vHi - vLo)
        }

        val p5 = pct(5.0)
        val p50 = pct(50.0)
        val p95 = pct(95.0)
        var sum = 0.0
        var sumSq = 0.0
        var brightSum = 0L
        for (b in 0 until 256) {
            val c = hist[b]
            sum += c * b
            sumSq += c * (b.toDouble() * b.toDouble())
            if (b >= 250) brightSum += c
        }
        val meanV = sum / nPx
        val varV = max(0.0, sumSq / nPx - meanV * meanV)
        val stdV = sqrt(varV)
        val bright250 = brightSum.toDouble() / nPx
        return HistStats(p5, p50, p95, stdV, bright250)
    }

    private fun searchSortedLeft(cdf: LongArray, target: Long): Int {
        var lo = 0
        var hi = cdf.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (cdf[mid] < target) lo = mid + 1 else hi = mid
        }
        return min(lo, cdf.size - 1)
    }

    private fun toGrayU8Mat(src: Mat): Mat? {
        if (src.empty() || src.rows() <= 0 || src.cols() <= 0) return null
        val ch = src.channels()
        val gray = Mat()
        when (ch) {
            1 -> src.copyTo(gray)
            4 -> Imgproc.cvtColor(src, gray, Imgproc.COLOR_RGBA2GRAY)
            else -> Imgproc.cvtColor(src, gray, Imgproc.COLOR_RGB2GRAY)
        }
        if (CvType.depth(gray.type()) != CvType.CV_8U) {
            val u8 = Mat()
            val clamped = Mat()
            try {
                Core.min(gray, org.opencv.core.Scalar.all(255.0), clamped)
                Core.max(clamped, org.opencv.core.Scalar.all(0.0), clamped)
                clamped.convertTo(u8, CvType.CV_8U)
                return u8
            } finally {
                clamped.release()
                gray.release()
            }
        }
        return gray
    }

    private fun readContinuousU8(mat: Mat): ByteArray {
        val h = mat.rows()
        val w = mat.cols()
        val out = ByteArray(h * w)
        if (mat.isContinuous) {
            mat.get(0, 0, out)
        } else {
            val row = ByteArray(w)
            for (y in 0 until h) {
                mat.get(y, 0, row)
                row.copyInto(out, y * w)
            }
        }
        return out
    }

    private fun readContinuousI16(mat: Mat): ShortArray {
        val h = mat.rows()
        val w = mat.cols()
        val out = ShortArray(h * w)
        if (mat.isContinuous) {
            mat.get(0, 0, out)
        } else {
            val row = ShortArray(w)
            for (y in 0 until h) {
                mat.get(y, 0, row)
                row.copyInto(out, y * w)
            }
        }
        return out
    }

    private fun medianSorted(sorted: List<Double>): Double {
        val n = sorted.size
        return if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }

    private fun extractQuads(
        segm: List<List<Pt>>?,
        preBordersGeom: Chain?,
    ): Pair<List<List<Pt>>, List<List<Pt>>> {
        val quadsRot = ArrayList<List<Pt>>()
        val quadsOrig = ArrayList<List<Pt>>()
        if (segm.isNullOrEmpty()) return quadsRot to quadsOrig
        for (contour in segm) {
            if (contour.size < 4) continue
            val q = Geometry.extractQuad(contour) ?: continue
            val qOrd = Geometry.orderPoints(q) ?: continue
            quadsRot += qOrd
            if (preBordersGeom != null) {
                val qO = preBordersGeom.toInput(qOrd)
                if (qO != null) {
                    Geometry.orderPoints(qO)?.let { quadsOrig += it }
                }
            }
        }
        return quadsRot to quadsOrig
    }

    internal fun quadPerspectiveMetrics(quad: List<Pt>): Pair<Double, Double> {
        val q = Geometry.orderPoints(quad) ?: return 0.0 to 1.0
        val edges = DoubleArray(4) { i ->
            val a = q[i]
            val b = q[(i + 1) % 4]
            hypot(b.x - a.x, b.y - a.y)
        }
        val eps = 1e-6
        val r02 = max(edges[0] / max(edges[2], eps), edges[2] / max(edges[0], eps))
        val r13 = max(edges[1] / max(edges[3], eps), edges[3] / max(edges[1], eps))
        val oppEdgeRatio = max(r02, r13)

        var maxAngleDev = 0.0
        for (i in 0 until 4) {
            val pPrev = q[(i + 3) % 4]
            val pCur = q[i]
            val pNext = q[(i + 1) % 4]
            val ux = pPrev.x - pCur.x
            val uy = pPrev.y - pCur.y
            val vx = pNext.x - pCur.x
            val vy = pNext.y - pCur.y
            val nu = hypot(ux, uy)
            val nv = hypot(vx, vy)
            val angle = if (nu < eps || nv < eps) {
                0.0
            } else {
                val cosA = ((ux * vx + uy * vy) / (nu * nv)).coerceIn(-1.0, 1.0)
                Math.toDegrees(acos(cosA))
            }
            maxAngleDev = max(maxAngleDev, abs(angle - 90.0))
        }
        return maxAngleDev to oppEdgeRatio
    }

    internal fun clippedEdgesCount(quad: List<Pt>, fw: Int, fh: Int, tolPx: Double): Int {
        if (quad.size != 4) return 0
        var nEdges = 0
        for (i in 0 until 4) {
            val (x1, y1) = quad[i]
            val (x2, y2) = quad[(i + 1) % 4]
            val sameBorder =
                (x1 <= tolPx && x2 <= tolPx) ||
                    (y1 <= tolPx && y2 <= tolPx) ||
                    ((fw - x1) <= tolPx && (fw - x2) <= tolPx) ||
                    ((fh - y1) <= tolPx && (fh - y2) <= tolPx)
            if (sameBorder) nEdges++
        }
        return nEdges
    }

    private fun reason(code: String, severity: String, value: Double, threshold: Double): QualityGateReason =
        QualityGateReason(
            code = code,
            severity = severity,
            value = PyNum.roundDecimal(value, 4),
            threshold = PyNum.roundDecimal(threshold, 4),
        )
}
