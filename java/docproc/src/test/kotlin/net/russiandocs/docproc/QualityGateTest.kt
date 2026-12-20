package net.russiandocs.docproc

import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.modules.DocBox
import net.russiandocs.docproc.modules.QualityNet
import net.russiandocs.docproc.modules.QualityNetResult
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.QualityGate
import net.russiandocs.docproc.tensors.NdArray
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class QualityGateTest {

    @BeforeTest
    fun loadNatives() {
        NativeLibraries.load()
    }

    private fun makeHighContrastDoc(width: Int = 800, height: Int = 600, bg: Double = 220.0): Image {
        val mat = Mat(height, width, CvType.CV_8UC3, Scalar(bg, bg, bg))
        for (y in 40 until height - 40 step 40) {
            Imgproc.putText(
                mat,
                "PASSPORT RF 1234 567890 IVANOV IVAN",
                org.opencv.core.Point(40.0, y.toDouble()),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                Scalar(15.0, 15.0, 15.0),
                2,
            )
        }
        return Image.wrap(mat)
    }

    @Test
    fun preprocessNoUpscaleAndTopLeftPad() {
        // Smaller than 512: must NOT upscale, must zero-pad bottom-right
        Image.wrap(Mat(160, 320, CvType.CV_8UC3, Scalar(255.0, 128.0, 0.0))).use { small ->
            val (tensor, valid) = QualityNet.preprocess(small)
            assertEquals(listOf(1, 3, 512, 512), tensor.shape.toList())
            val data = tensor.asFloat32()
            val plane = 512 * 512
            // Top-left pixel (0, 0) = (255, 128, 0) / 255
            assertEquals(1.0f, data[0], 1e-5f)
            assertEquals(128f / 255f, data[plane], 1e-5f)
            assertEquals(0.0f, data[2 * plane], 1e-5f)
            // Just inside (159, 319)
            val insideIdx = 159 * 512 + 319
            assertEquals(1.0f, data[insideIdx], 1e-5f)
            // Outside placed area (160, 0) and (0, 320) must be zero
            assertEquals(0.0f, data[160 * 512], 1e-5f)
            assertEquals(0.0f, data[320], 1e-5f)
            // Valid grid: vh = (160 + 8) / 16 = 10, vw = (320 + 8) / 16 = 20
            assertTrue(valid[9 * 32 + 19])
            assertFalse(valid[10 * 32 + 0])
            assertFalse(valid[0 * 32 + 20])
            assertEquals(200, valid.count { it })
        }
    }

    @Test
    fun preprocessAspectPreservingDownscale() {
        Image.wrap(Mat(512, 1024, CvType.CV_8UC3, Scalar(200.0, 200.0, 200.0))).use { large ->
            val (tensor, valid) = QualityNet.preprocess(large)
            val data = tensor.asFloat32()
            // Scaled to 256 x 512: vh = (256 + 8) / 16 = 16, vw = (512 + 8) / 16 = 32
            assertEquals(200f / 255f, data[255 * 512 + 511], 1e-4f)
            assertEquals(0.0f, data[256 * 512], 1e-5f)
            assertEquals(16 * 32, valid.count { it })
        }
    }

    @Test
    fun summarizeOutputsUsesInfoMaskAndFallback() {
        val cells = 32 * 32
        val sp = FloatArray(3 * cells)
        val valid = BooleanArray(cells)
        for (i in 0 until 10) {
            valid[i] = true
            sp[i] = if (i < 6) 0.5f else 0.05f // 6 informative cells
            sp[cells + i] = if (i < 6) (i + 1) * 0.1f else 0.99f
            sp[2 * cells + i] = if (i < 6) i * 0.1f else 0.95f
        }
        val gr = floatArrayOf(0.42f, 0.77f)
        val res = QualityNet.summarizeOutputs(
            NdArray.fromFloat32(sp, 1, 3, 32, 32),
            NdArray.fromFloat32(gr, 1, 2),
            valid,
        )
        assertTrue(res.valid)
        assertEquals(6, res.infoCells)
        assertEquals(0.42, res.blurRisk, 1e-4)
        assertEquals(0.77, res.glareRisk, 1e-4)
        assertEquals(0.35, res.blurP50, 1e-4) // median of [0.1..0.6]
        assertEquals(0.55, res.blurP90, 1e-4) // 0.1 + 0.9*5*0.1 = 0.55
        assertEquals(0.5, res.glareMax, 1e-4)
        assertEquals(0.475, res.glareP95, 1e-4) // 0.95 * 5 * 0.1 = 0.475

        // Fallback to validGrid when < 4 info cells
        val spLow = FloatArray(3 * cells)
        for (i in 0 until 5) {
            spLow[i] = 0.01f
            spLow[cells + i] = 0.3f
            spLow[2 * cells + i] = 0.2f
        }
        val valid5 = BooleanArray(cells) { it < 5 }
        val resFb = QualityNet.summarizeOutputs(
            NdArray.fromFloat32(spLow, 1, 3, 32, 32),
            NdArray.fromFloat32(floatArrayOf(0.1f, 0.2f), 1, 2),
            valid5,
        )
        assertEquals(5, resFb.infoCells)
    }

    @Test
    fun normalizeModeValidation() {
        assertEquals("warn", QualityGate.normalizeMode(null))
        assertEquals("off", QualityGate.normalizeMode(" OFF "))
        assertEquals("reject", QualityGate.normalizeMode("Reject"))
        assertFailsWith<IllegalArgumentException> { QualityGate.normalizeMode("strict") }
    }

    @Test
    fun evaluateQualityNetRulesAndStoppedFlag() {
        makeHighContrastDoc().use { doc ->
            // Clean pass
            val pass = QualityGate.evaluate(
                docImg = doc,
                frameShape = 1000 to 1200,
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.05, blurP90 = 0.10, glareRisk = 0.10, glareMax = 0.20, infoCells = 100),
                mode = "warn",
            )
            assertEquals("pass", pass.status)
            assertFalse(pass.stopped)
            assertEquals("quality_net", pass.metrics["blur_source"])

            // Blur warn via blurP90
            val blurP90Warn = QualityGate.evaluate(
                docImg = doc,
                frameShape = 1000 to 1200,
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.15, blurP90 = 0.40, glareRisk = 0.10, glareMax = 0.20, infoCells = 100),
                mode = "reject",
            )
            assertEquals("warn", blurP90Warn.status)
            assertFalse(blurP90Warn.stopped)
            assertTrue(blurP90Warn.reasons.any { it.code == "blur" && it.severity == "warn" })

            // Blur reject + glare warn
            val blurRej = QualityGate.evaluate(
                docImg = doc,
                frameShape = 1000 to 1200,
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.72, blurP90 = 0.85, glareRisk = 0.75, glareMax = 0.88, infoCells = 100),
                mode = "reject",
            )
            assertEquals("reject", blurRej.status)
            assertTrue(blurRej.stopped)
            assertTrue(blurRej.reasons.any { it.code == "blur" && it.severity == "reject" })
            assertTrue(blurRej.reasons.any { it.code == "glare" && it.severity == "warn" })

            // Same reject verdict in warn mode must NOT stop
            val warnOnly = QualityGate.evaluate(
                docImg = doc,
                frameShape = 1000 to 1200,
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.72, blurP90 = 0.85, glareRisk = 0.10, glareMax = 0.20, infoCells = 100),
                mode = "warn",
            )
            assertEquals("reject", warnOnly.status)
            assertFalse(warnOnly.stopped)
        }
    }

    @Test
    fun evaluateSizePerspectiveClippedAndPhotometryRules() {
        makeHighContrastDoc().use { doc ->
            val clippedQuad = listOf(Pt(0.0, 0.0), Pt(800.0, 0.0), Pt(800.0, 600.0), Pt(0.0, 600.0))
            // doc_clipped is info-only -> stays pass
            val clippedRes = QualityGate.evaluate(
                docImg = doc,
                frameShape = 600 to 800,
                segm = listOf(clippedQuad),
                preBordersGeom = net.russiandocs.docproc.geometry.Chain(emptyList()),
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.05, blurP90 = 0.08, glareRisk = 0.05, glareMax = 0.08, infoCells = 50),
                mode = "warn",
            )
            assertEquals("pass", clippedRes.status)
            assertTrue(clippedRes.reasons.any { it.code == "doc_clipped" && it.severity == "info" })

            // Too small box triggers doc_too_small reject
            val smallRes = QualityGate.evaluate(
                docImg = doc,
                frameShape = 1000 to 1000,
                documentBox = DocBox(10.0, 10.0, 200.0, 300.0, 0.9),
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.05, blurP90 = 0.08, glareRisk = 0.05, glareMax = 0.08, infoCells = 50),
                mode = "warn",
            )
            assertTrue(smallRes.reasons.any { it.code == "doc_too_small" && it.severity == "reject" })

            // Extreme trapezoid triggers warn
            val trap = listOf(Pt(200.0, 100.0), Pt(600.0, 100.0), Pt(790.0, 500.0), Pt(10.0, 500.0))
            val perspRes = QualityGate.evaluate(
                docImg = doc,
                frameShape = 600 to 800,
                segm = listOf(trap),
                docConf = 0.95,
                qualityNet = QualityNetResult(valid = true, blurRisk = 0.05, blurP90 = 0.08, glareRisk = 0.05, glareMax = 0.08, infoCells = 50),
                mode = "warn",
            )
            assertEquals("warn", perspRes.status)
            assertTrue(perspRes.reasons.any { it.code == "extreme_perspective" && it.severity == "warn" })
        }

        // Very dark image triggers too_dark reject
        Image.wrap(Mat(400, 600, CvType.CV_8UC3, Scalar(15.0, 15.0, 15.0))).use { dark ->
            val darkRes = QualityGate.evaluate(docImg = dark, frameShape = 600 to 800, docConf = 0.95)
            assertEquals("reject", darkRes.status)
            assertTrue(darkRes.reasons.any { it.code == "too_dark" && it.severity == "reject" })
            assertEquals("physics", darkRes.metrics["blur_source"])
        }

        // Overexposed washed-out frame triggers too_bright reject
        Image.wrap(Mat(400, 600, CvType.CV_8UC3, Scalar(254.0, 254.0, 254.0))).use { bright ->
            val brightRes = QualityGate.evaluate(docImg = bright, frameShape = 600 to 800, docConf = 0.95)
            assertEquals("reject", brightRes.status)
            assertTrue(brightRes.reasons.any { it.code == "too_bright" && it.severity == "reject" })
        }
    }

    @Test
    fun fieldAwareGlareCatchesLocalizedSurnameGlareWithNegativeControls() {
        // 1. Positive control: localized white specular spot (255) covering Last_name_ru
        makeHighContrastDoc(800, 600, bg = 175.0).use { doc ->
            val spot = doc.mat.submat(180, 230, 320, 480)
            spot.setTo(Scalar(255.0, 255.0, 255.0))
            spot.release()

            val cleanQn = QualityNetResult(
                valid = true,
                blurRisk = 0.04,
                blurP90 = 0.08,
                glareRisk = 0.05,
                glareMax = 0.30,
                infoCells = 200,
                glareMap = FloatArray(32 * 32) { 0.05f },
            )
            val surnameBox = net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 330.0; y1 = 185.0; x2 = 470.0; y2 = 225.0
                conf = 0.95; cls = 0; label = "Last_name_ru"
            }
            val faceBox = net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 320.0; y1 = 180.0; x2 = 480.0; y2 = 230.0
                conf = 0.95; cls = 1; label = "Face"
            }

            val base = QualityGate.evaluate(
                docImg = doc,
                frameShape = 600 to 800,
                docConf = 0.95,
                qualityNet = cleanQn,
                mode = "warn",
            )
            assertEquals("pass", base.status)

            val updated = QualityGate.applyFieldGlareCheck(
                gate = base,
                docImg = doc,
                boxes = listOf(surnameBox),
                glareMap = cleanQn.glareMap,
            )
            assertEquals("warn", updated.status)
            assertTrue(updated.reasons.any { it.code == "glare" && it.severity == "warn" })
            assertEquals(listOf("Last_name_ru"), updated.metrics["glared_fields"])
            assertTrue((updated.metrics["field_clip248_max"] as Double) >= 0.9)

            // 2. Negative control: same bright spot inside non-text Face box must NOT warn
            val baseFace = QualityGate.evaluate(
                docImg = doc,
                frameShape = 600 to 800,
                docConf = 0.95,
                qualityNet = cleanQn,
                mode = "warn",
            )
            val updatedFace = QualityGate.applyFieldGlareCheck(
                gate = baseFace,
                docImg = doc,
                boxes = listOf(faceBox),
                glareMap = cleanQn.glareMap,
            )
            assertEquals("pass", updatedFace.status)
            assertEquals(emptyList<String>(), updatedFace.metrics["glared_fields"])
        }

        // 3. Negative control: clean white-paper scan (photo_median >= 215) must NOT clip-warn
        makeHighContrastDoc(800, 600, bg = 238.0).use { whiteDoc ->
            val wPatch = whiteDoc.mat.submat(185, 225, 330, 470)
            wPatch.setTo(Scalar(250.0, 250.0, 250.0))
            wPatch.release()

            val surnameBox = net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 330.0; y1 = 185.0; x2 = 470.0; y2 = 225.0
                conf = 0.95; cls = 0; label = "Last_name_ru"
            }
            val cleanQn = QualityNetResult(
                valid = true,
                blurRisk = 0.04,
                blurP90 = 0.08,
                glareRisk = 0.03,
                glareMax = 0.15,
                infoCells = 200,
                glareMap = FloatArray(32 * 32) { 0.05f },
            )
            val baseWhite = QualityGate.evaluate(
                docImg = whiteDoc,
                frameShape = 600 to 800,
                docConf = 0.95,
                qualityNet = cleanQn,
                mode = "warn",
            )
            assertEquals("pass", baseWhite.status)
            val updatedWhite = QualityGate.applyFieldGlareCheck(
                gate = baseWhite,
                docImg = whiteDoc,
                boxes = listOf(surnameBox),
                glareMap = cleanQn.glareMap,
            )
            assertEquals("pass", updatedWhite.status)
            assertEquals(emptyList<String>(), updatedWhite.metrics["glared_fields"])

            // 4. Positive control: QualityNet 32x32 glareMap cell >= 0.48 inside Last_name_ru warns even on white paper
            val hotMap = FloatArray(32 * 32) { 0.05f }
            // scale = 512 / 800 = 0.64; x in [330..470]*0.64/16 = [13..18], y in [185..225]*0.64/16 = [7..8]
            hotMap[8 * 32 + 15] = 0.62f
            val baseHot = QualityGate.evaluate(
                docImg = whiteDoc,
                frameShape = 600 to 800,
                docConf = 0.95,
                qualityNet = cleanQn.copy(glareMap = hotMap),
                mode = "warn",
            )
            val updatedHot = QualityGate.applyFieldGlareCheck(
                gate = baseHot,
                docImg = whiteDoc,
                boxes = listOf(surnameBox),
                glareMap = hotMap,
            )
            assertEquals("warn", updatedHot.status)
            assertEquals(listOf("Last_name_ru"), updatedHot.metrics["glared_fields"])
            assertTrue((updatedHot.metrics["field_glare_max"] as Double) >= 0.60)
        }
    }

    @Test
    fun fieldErasingGlareCatchesMissingSurnameAndSpecularHotspot() {
        val faceBox = net.russiandocs.docproc.postprocess.Box().apply {
            x1 = 40.0; y1 = 100.0; x2 = 200.0; y2 = 320.0; conf = 0.99; cls = 0; label = "Face"
        }
        val otherFields = listOf(
            faceBox,
            net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 330.0; y1 = 260.0; x2 = 500.0; y2 = 300.0; conf = 0.96; cls = 2; label = "First_name_ru"
            },
            net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 330.0; y1 = 330.0; x2 = 490.0; y2 = 365.0; conf = 0.95; cls = 3; label = "Birth_date"
            },
            net.russiandocs.docproc.postprocess.Box().apply {
                x1 = 680.0; y1 = 120.0; x2 = 730.0; y2 = 400.0; conf = 0.97; cls = 4; label = "Licence_number"
            },
        )
        val allFields = otherFields + net.russiandocs.docproc.postprocess.Box().apply {
            x1 = 330.0; y1 = 185.0; x2 = 510.0; y2 = 225.0; conf = 0.96; cls = 1; label = "Last_name_ru"
        }
        val lowMap = FloatArray(32 * 32) { 0.15f }
        val cleanQn = QualityNetResult(
            valid = true, blurRisk = 0.01, blurP90 = 0.04,
            glareRisk = 0.02, glareMax = 0.28, infoCells = 250, glareMap = lowMap,
        )

        // Positive 1: HDR-compressed glare (240) wipes Last_name_ru so TextFieldsDetector drops the box
        makeHighContrastDoc(800, 600, bg = 175.0).use { wiped ->
            val spot = wiped.mat.submat(180, 230, 330, 500)
            spot.setTo(Scalar(240.0, 240.0, 240.0))
            spot.release()

            val base = QualityGate.evaluate(
                docImg = wiped, frameShape = 600 to 800, docConf = 0.98, qualityNet = cleanQn, mode = "warn",
            )
            assertEquals("pass", base.status)
            val updated = QualityGate.applyFieldGlareCheck(
                gate = base, docImg = wiped, boxes = otherFields, glareMap = lowMap, docType = "INTPASSPORT_2011",
            )
            assertEquals("warn", updated.status)
            assertTrue(updated.reasons.any { it.code == "glare" && it.severity == "warn" })
            assertEquals(emptyList<String>(), updated.metrics["glared_fields"])
            assertEquals(listOf("Last_name_ru"), updated.metrics["glare_missing_fields"])
            assertTrue((updated.metrics["specular_spot_frac"] as Double) >= 0.01)

            // Positive 2: Strong hotspot confirmed by QualityNet (>= 0.45) warns even when all fields exist
            val hotMap = lowMap.copyOf()
            hotMap[8 * 32 + 16] = 0.62f
            val updatedSpot = QualityGate.applyFieldGlareCheck(
                gate = base, docImg = wiped, boxes = allFields, glareMap = hotMap, docType = "INTPASSPORT_2011",
            )
            assertEquals("warn", updatedSpot.status)
            assertTrue((updatedSpot.metrics["specular_spot_qn"] as Double) >= 0.55)
        }

        // Negative 1: Missing Last_name_ru WITHOUT glare stays pass
        makeHighContrastDoc(800, 600, bg = 175.0).use { clean ->
            val base = QualityGate.evaluate(
                docImg = clean, frameShape = 600 to 800, docConf = 0.98, qualityNet = cleanQn, mode = "warn",
            )
            val updated = QualityGate.applyFieldGlareCheck(
                gate = base, docImg = clean, boxes = otherFields, glareMap = lowMap, docType = "INTPASSPORT_2011",
            )
            assertEquals("pass", updated.status)
            assertEquals(emptyList<String>(), updated.metrics["glare_missing_fields"])
        }

        // Negative 2: Bright spot + QN peak inside Face + all required fields present stays pass
        makeHighContrastDoc(800, 600, bg = 175.0).use { faceDoc ->
            val spot = faceDoc.mat.submat(130, 260, 60, 180)
            spot.setTo(Scalar(255.0, 255.0, 255.0))
            spot.release()
            val faceMap = lowMap.copyOf()
            faceMap[7 * 32 + 5] = 0.70f // inside Face (40..200, 100..320)
            val base = QualityGate.evaluate(
                docImg = faceDoc, frameShape = 600 to 800, docConf = 0.98, qualityNet = cleanQn, mode = "warn",
            )
            val updated = QualityGate.applyFieldGlareCheck(
                gate = base, docImg = faceDoc, boxes = allFields, glareMap = faceMap, docType = "INTPASSPORT_2011",
            )
            assertEquals("pass", updated.status)
            assertEquals(0.0, updated.metrics["specular_spot_frac"] as Double, 1e-6)
        }
    }

    @Test
    fun qualityNetRealOnnxCrispVsBlurredIfModelsPresent() {
        val candidates = listOfNotNull(
            System.getenv("RDOCS_MODELS_ROOT")?.let { File(it) },
            File("../reference"),
            File("../../../RussianDocs"),
        ).map { it.canonicalFile }
        val modelsRoot = candidates.firstOrNull {
            File(it, "document_processing/models/QualityNet/ONNX/model.onnx").isFile
        }
        val sample = candidates
            .map { File(it, "conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg") }
            .firstOrNull { it.isFile }
        if (modelsRoot == null || sample == null) {
            println("Skipping real QualityNet ONNX test (model or sample not found)")
            return
        }

        val paths = runCatching { ModelPaths.load(modelsRoot.path) }.getOrDefault(emptyMap())
        val qn = QualityNet.openOrNull(modelsRoot.path, paths, Device.CPU, 2)
        assertTrue(qn != null, "QualityNet.openOrNull must succeed when model.onnx exists")
        qn.use { net ->
            Io.loadRgb(sample.path).use { crisp ->
                val blurredMat = Mat()
                Imgproc.GaussianBlur(crisp.mat, blurredMat, Size(0.0, 0.0), 8.0)
                Image.wrap(blurredMat).use { blurred ->
                    val crispRes = net.predict(crisp)
                    val blurRes = net.predict(blurred)
                    println("QualityNet crisp=$crispRes blurred=$blurRes")
                    assertTrue(crispRes.valid)
                    assertTrue(blurRes.valid)
                    assertTrue(crispRes.blurRisk < 0.25, "Expected crisp blurRisk < 0.25, got ${crispRes.blurRisk}")
                    assertTrue(blurRes.blurRisk > 0.55, "Expected blurred blurRisk > 0.55, got ${blurRes.blurRisk}")
                }
            }
        }
    }
}
