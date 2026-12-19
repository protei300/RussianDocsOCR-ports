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
import net.russiandocs.docproc.modules.Blur
import net.russiandocs.docproc.modules.Glare
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters

/**
 * Fast on-device/emulator runtime smoke test covering the actual Android ONNX Runtime + XNNPACK +
 * OpenCV + mmap stack. Guards against EP-specific regressions (such as ORT 1.21.1 XNNPACK
 * collapsing dynamic batch=28 to (1, 1) on Glare/Blur) that JVM-only tests cannot observe.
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
    fun test01_qualityTileBatchAllXnnpackModes() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        val root = ModelPaths.root()
        val paths = ModelPaths.load(root)

        decodeTestAssetRgb("conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg").use { img ->
            var baselineGlare: Pair<String, Double>? = null
            var baselineBlur: Pair<String, Double>? = null

            for (mode in listOf(XnnpackMode.OFF, XnnpackMode.DETECTORS_ONLY, XnnpackMode.ALL)) {
                AndroidRuntimeConfig.resetMetrics()
                AndroidRuntimeConfig.xnnpackMode = mode
                AndroidRuntimeConfig.disableCpuMemArena = true

                val glareRes = Glare(root, paths, Device.CPU, 1).use { it.predict(img) }
                val blurRes = Blur(root, paths, Device.CPU, 1).use { it.predict(img) }
                Log.i(TAG, "mode=$mode glare=$glareRes blur=$blurRes")

                assertTrue("Glare label must be good/bad, got ${glareRes.first}", glareRes.first in setOf("good", "bad"))
                assertTrue("Glare score must be finite in [0,1], got ${glareRes.second}", glareRes.second in 0.0..1.0)
                assertTrue("Blur label must be good/bad, got ${blurRes.first}", blurRes.first in setOf("good", "bad"))
                assertTrue("Blur score must be finite in [0,1], got ${blurRes.second}", blurRes.second in 0.0..1.0)

                if (mode == XnnpackMode.OFF) {
                    baselineGlare = glareRes
                    baselineBlur = blurRes
                } else {
                    val baseGlare = checkNotNull(baselineGlare)
                    val baseBlur = checkNotNull(baselineBlur)
                    assertEquals("Glare verdict must match CPU baseline under $mode", baseGlare.first, glareRes.first)
                    assertEquals("Glare score must match CPU baseline under $mode", baseGlare.second, glareRes.second, 1e-6)
                    assertEquals("Blur verdict must match CPU baseline under $mode", baseBlur.first, blurRes.first)
                    assertEquals("Blur score must match CPU baseline under $mode", baseBlur.second, blurRes.second, 1e-6)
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
                        Log.i(TAG, "$slug -> docType=${res.docType}, ocrFields=${res.ocr.size}")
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
