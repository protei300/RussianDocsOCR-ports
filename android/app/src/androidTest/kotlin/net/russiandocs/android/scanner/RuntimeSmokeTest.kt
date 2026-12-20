package net.russiandocs.android.scanner

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import net.russiandocs.android.engine.AndroidAssetsSetup
import net.russiandocs.android.engine.AndroidRuntimeConfig
import net.russiandocs.android.engine.SessionPolicy
import net.russiandocs.android.engine.XnnpackMode
import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.modules.QualityNet
import net.russiandocs.docproc.modules.QualityNetResult
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Fast on-device/emulator runtime smoke test covering the actual Android ONNX Runtime + XNNPACK +
 * OpenCV + mmap stack. Verifies QualityNet v2 CPU-vs-XNNPACK parity and crisp-vs-blurred separation,
 * plus end-to-end Recognizer + QualityGate execution.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class RuntimeSmokeTest {

    companion object {
        private const val TAG = "RDOCS_SMOKE"
    }

    private fun decodeTestAssetRgb(assetPath: String): Image {
        val testAssets = InstrumentationRegistry.getInstrumentation().context.assets
        val bytes = testAssets.open(assetPath).use { it.readBytes() }
        return Io.decodeRgb(bytes)
    }

    private fun loadGoldenViewModel(slug: String): Pair<String, Map<String, String>> {
        val testAssets = InstrumentationRegistry.getInstrumentation().context.assets
        val text = testAssets.open("conformance/cases/$slug/viewmodel.json").bufferedReader().use { it.readText() }
        val obj = Json.parseToJsonElement(text).jsonObject
        val docType = obj["doc_type"]!!.jsonPrimitive.content
        val ocr = obj["ocr"]!!.jsonObject.mapValues { (_, v) -> v.jsonPrimitive.content }
        return docType to ocr
    }

    @Test
    fun test01_qualityNetAllXnnpackModes() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        val root = ModelPaths.root()
        val paths = ModelPaths.load(root)

        decodeTestAssetRgb("conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg").use { crisp ->
            val blurredMat = Mat()
            Imgproc.GaussianBlur(crisp.mat, blurredMat, Size(0.0, 0.0), 8.0)
            Image.wrap(blurredMat).use { blurred ->
                var baseCrisp: QualityNetResult? = null
                var baseBlurred: QualityNetResult? = null

                for (mode in listOf(XnnpackMode.OFF, XnnpackMode.DETECTORS_ONLY, XnnpackMode.ALL)) {
                    AndroidRuntimeConfig.resetMetrics()
                    AndroidRuntimeConfig.xnnpackMode = mode
                    AndroidRuntimeConfig.disableCpuMemArena = true

                    val qn = checkNotNull(QualityNet.openOrNull(root, paths, Device.CPU, 2)) {
                        "QualityNet ONNX must be bundled in APK assets"
                    }
                    val (crispRes, blurRes) = qn.use { it.predict(crisp) to it.predict(blurred) }
                    Log.i(TAG, "mode=$mode crisp=$crispRes blurred=$blurRes")

                    assertTrue("Crisp QualityNet result must be valid ($mode)", crispRes.valid)
                    assertTrue("Blurred QualityNet result must be valid ($mode)", blurRes.valid)
                    assertTrue("Crisp doc blurRisk must be < 0.25, got ${crispRes.blurRisk}", crispRes.blurRisk < 0.25)
                    assertTrue("Blurred doc blurRisk must be > 0.55, got ${blurRes.blurRisk}", blurRes.blurRisk > 0.55)

                    if (mode == XnnpackMode.OFF) {
                        baseCrisp = crispRes
                        baseBlurred = blurRes
                    } else {
                        val bc = checkNotNull(baseCrisp)
                        val bb = checkNotNull(baseBlurred)
                        assertEquals("Crisp blurRisk mismatch under $mode", bc.blurRisk, crispRes.blurRisk, 1e-3)
                        assertEquals("Crisp glareRisk mismatch under $mode", bc.glareRisk, crispRes.glareRisk, 1e-3)
                        assertEquals("Blurred blurRisk mismatch under $mode", bb.blurRisk, blurRes.blurRisk, 1e-3)
                        assertEquals("Blurred glareRisk mismatch under $mode", bb.glareRisk, blurRes.glareRisk, 1e-3)
                    }
                }
            }
        }
    }

    @Test
    fun test02_recognizerEndToEndWithXnnpackDetectorsOnly() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.DETECTORS_ONLY
        AndroidRuntimeConfig.disableCpuMemArena = true

        val cases = listOf(
            "INTPASSPORT_2011-synth_01_INTPASSPORT_2011",
            "DL_2020-synth_01_DL_2020",
        )

        Recognizer(
            device = Device.CPU,
            intraOpThreads = 2,
            ocrTier = OcrTier.ACCURATE,
            detectDocuments = true,
            sessionPolicy = SessionPolicy.STAGED,
            enablePageRegistration = true,
            sequentialQuality = true,
        ).use { rec ->
            for (slug in cases) {
                val docDir = slug.substringBefore("-")
                val stem = slug.substringAfter("-")
                val (expType, expOcr) = loadGoldenViewModel(slug)

                decodeTestAssetRgb("conformance/material/$docDir/$stem.jpg").use { img ->
                    rec.run(img, RunOptions(imgSize = 1500, docconf = 0.5, wipeImages = true)).use { res ->
                        Log.i(TAG, "$slug -> docType=${res.docType}, ocrFields=${res.ocr.size}, gate=${res.qualityGate?.status}")
                        assertNotNull("QualityGate result must be populated for $slug", res.qualityGate)
                        assertEquals("DocType mismatch for $slug", expType, res.docType)
                        for ((field, expected) in expOcr) {
                            assertEquals("OCR mismatch for $slug.$field", expected, res.ocr[field])
                        }
                    }
                }
            }
        }
    }
}
