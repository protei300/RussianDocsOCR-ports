package net.russiandocs.android.scanner

import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import net.russiandocs.android.engine.AndroidAssetsSetup
import net.russiandocs.android.engine.AndroidRuntimeConfig
import net.russiandocs.android.engine.MemorySnapshot
import net.russiandocs.android.engine.SessionPolicy
import net.russiandocs.android.engine.XnnpackMode
import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.modules.DocDetector
import net.russiandocs.docproc.config.ModelPaths
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import net.russiandocs.docproc.registration.RegistrationPageReader
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.features2d.BFMatcher
import org.opencv.features2d.SIFT
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.Locale

@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class Stage0BenchmarkTest {

    companion object {
        private const val TAG = "RDOCS_STAGE0"

        private val BASE_CASES = listOf(
            "BIRTHCERT_1998-synth_01_BIRTHCERT_1998",
            "BIRTHCERT_2018-synth_01_BIRTHCERT_2018",
            "DLBACK_ALL-synth_01_DLBACK_ALL",
            "DL_2011-synth_01_DL_2011",
            "DL_2020-synth_01_DL_2020",
            "EXTPASSPORTBIO_2007-synth_01_EXTPASSPORTBIO_2007",
            "EXTPASSPORT_2003-synth_01_EXTPASSPORT_2003",
            "INTPASSPORT_1997-synth_01_INTPASSPORT_1997",
            "INTPASSPORT_2011-synth_01_INTPASSPORT_2011",
            "SNILS_1996-synth_01_SNILS_1996",
            "SNILS_2019-synth_01_SNILS_2019",
            "STSBACK_1996-synth_01_STSBACK_1996",
            "STSBACK_2019-synth_01_STSBACK_2019",
            "STS_1996-synth_01_STS_1996",
            "STS_2019-synth_01_STS_2019",
        )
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
        val ocrObj = obj["ocr"]!!.jsonObject
        val ocr = ocrObj.mapValues { (_, v) -> v.jsonPrimitive.content }
        return docType to ocr
    }

    @Test
    fun test01_openCvSiftLsdAndBordersMmap() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        Log.i(TAG, "=== DEVICE: ${Build.MANUFACTURER} ${Build.MODEL} | ABI=${Build.SUPPORTED_ABIS.joinToString()} | SDK=${Build.VERSION.SDK_INT} ===")

        NativeLibraries.load()
        val setup = AndroidAssetsSetup.prepare(appCtx, useMmap = true, forceExtract = true)
        val extractedMb = setup.extractedBytes / (1024.0 * 1024.0)
        Log.i(TAG, String.format(Locale.US, "Assets setup (mmap): extracted=%.2f MB in %.1f ms", extractedMb, setup.durationMs))
        assertTrue("mmap setup must NOT unpack 178 MB of .onnx (got $extractedMb MB)", extractedMb < 10.0)

        // 1. Verify OpenCV SIFT + BFMatcher + LSD + warpPerspective
        val sample = Mat.zeros(400, 600, CvType.CV_8UC1)
        Imgproc.rectangle(sample, Point(50.0, 50.0), Point(550.0, 350.0), Scalar(255.0), 4)
        Imgproc.putText(sample, "PASSPORT RF 1234 567890", Point(80.0, 200.0), Imgproc.FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255.0), 2)
        val sift = SIFT.create()
        val kp = MatOfKeyPoint()
        val desc = Mat()
        sift.detectAndCompute(sample, Mat(), kp, desc)
        assertTrue("SIFT must detect keypoints on synthetic image", kp.toArray().isNotEmpty())
        val bf = BFMatcher.create()
        val matches = MatOfDMatch()
        bf.match(desc, desc, matches)
        assertTrue("BFMatcher must return matches", matches.toArray().isNotEmpty())

        val lsd = Imgproc.createLineSegmentDetector()
        val lines = Mat()
        lsd.detect(sample, lines)
        assertTrue("LSD must detect line segments", lines.rows() > 0)

        val warped = Mat()
        val m = Mat.eye(3, 3, CvType.CV_64F)
        Imgproc.warpPerspective(sample, warped, m, Size(600.0, 400.0))
        assertEquals(400, warped.rows())
        sample.release(); kp.release(); desc.release(); matches.release(); lines.release(); warped.release(); m.release()

        // 2. Verify Borders model loads via mmap ByteBuffer and runs
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.OFF
        val root = ModelPaths.root()
        val paths = ModelPaths.load(root)
        val mem0 = MemorySnapshot.capture()
        val t0 = System.nanoTime()
        DocDetector(root, paths, Device.CPU, 2).use { borders ->
            val createMs = (System.nanoTime() - t0) / 1e6
            decodeTestAssetRgb("conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg").use { img ->
                val t1 = System.nanoTime()
                val res = borders.predictTransformFull(img, 2)
                val runMs = (System.nanoTime() - t1) / 1e6
                val mem1 = MemorySnapshot.capture()
                Log.i(
                    TAG,
                    String.format(
                        Locale.US,
                        "Borders mmap OK: create=%.1f ms, run=%.1f ms, canvas=%dx%d, segments=%d, PSS=%.1f->%.1f MB",
                        createMs, runMs, res.canvas.width, res.canvas.height, res.segments?.size ?: 0,
                        mem0.totalPssMb, mem1.totalPssMb,
                    ),
                )
                assertTrue("Borders must find segments", (res.segments?.size ?: 0) > 0)
                res.canvas.close()
                res.pages.forEach { it.close() }
            }
        }
        val metric = AndroidRuntimeConfig.createMetrics.firstOrNull()
        assertEquals("mmap", metric?.source)
    }

    @Test
    fun test02_conformance15BaseCases() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.DETECTORS_ONLY
        AndroidRuntimeConfig.disableCpuMemArena = true

        val memStart = MemorySnapshot.capture()
        val tInit0 = System.nanoTime()
        var peakPss = memStart.totalPssMb
        var docTypeOk = 0
        var fieldsTotal = 0
        var fieldsExact = 0
        val mismatches = mutableListOf<String>()
        val timesMs = mutableListOf<Double>()

        Recognizer(
            device = Device.CPU,
            intraOpThreads = 2,
            ocrTier = OcrTier.ACCURATE,
            detectDocuments = true,
            sessionPolicy = SessionPolicy.STAGED,
            enablePageRegistration = true,
            sequentialQuality = true,
        ).use { rec ->
            val initMs = (System.nanoTime() - tInit0) / 1e6
            Log.i(TAG, String.format(Locale.US, "Conformance15 init (STAGED+XNNPACK+noArena): %.1f ms", initMs))

            for (slug in BASE_CASES) {
                val expectedTypeDir = slug.substringBefore("-")
                val stem = slug.substringAfter("-")
                val (expType, expOcr) = loadGoldenViewModel(slug)

                decodeTestAssetRgb("conformance/material/$expectedTypeDir/$stem.jpg").use { img ->
                    val t0 = System.nanoTime()
                    rec.run(img, RunOptions(imgSize = 1500, docconf = 0.5, wipeImages = true)).use { res ->
                        val ms = (System.nanoTime() - t0) / 1e6
                        timesMs.add(ms)
                        val mem = MemorySnapshot.capture()
                        if (mem.totalPssMb > peakPss) peakPss = mem.totalPssMb

                        if (res.docType == expType) docTypeOk++ else mismatches.add("$slug: docType=${res.docType} vs $expType")
                        var caseDiffs = 0
                        for ((k, expVal) in expOcr) {
                            fieldsTotal++
                            val gotVal = res.ocr[k]
                            if (gotVal == expVal) {
                                fieldsExact++
                            } else {
                                caseDiffs++
                                mismatches.add("$slug.$k: got='$gotVal' vs exp='$expVal'")
                            }
                        }
                        Log.i(
                            TAG,
                            String.format(
                                Locale.US,
                                "  %-48s type=%-20s ok=%s fields_diff=%d time=%.0f ms PSS=%.1f MB",
                                slug, res.docType, res.docType == expType, caseDiffs, ms, mem.totalPssMb,
                            ),
                        )
                    }
                }
            }
        }

        val sorted = timesMs.sorted()
        val p50 = sorted[sorted.size / 2]
        val p95 = sorted[((sorted.size - 1) * 0.95).toInt()]
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "CONFORMANCE_15 SUMMARY: docType=%d/15 fields=%d/%d peakPSS=%.1f MB p50=%.0f ms p95=%.0f ms sessions=%d",
                docTypeOk, fieldsExact, fieldsTotal, peakPss, p50, p95, AndroidRuntimeConfig.sessionsCreated.get(),
            ),
        )
        for (m in mismatches) {
            Log.w(TAG, "  DIFF: $m")
        }
        assertEquals("All 15 base document types must match golden", 15, docTypeOk)
    }

    private fun runSingleExperiment(
        name: String,
        useMmap: Boolean,
        xnnpack: XnnpackMode,
        policy: SessionPolicy,
        disableArena: Boolean,
        pageReg: Boolean,
        imgSize: Int,
        repeatWarm: Int = 5,
    ) {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()

        val passportSlug = "INTPASSPORT_2011-synth_01_INTPASSPORT_2011"
        val stsSlug = "STS_2019-synth_01_STS_2019"
        val (_, expPass2011) = loadGoldenViewModel(passportSlug)
        val (_, expSts2019) = loadGoldenViewModel(stsSlug)

        AndroidAssetsSetup.prepare(appCtx, useMmap = useMmap)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = xnnpack
        AndroidRuntimeConfig.disableCpuMemArena = disableArena

        val peakPssBits = java.util.concurrent.atomic.AtomicLong(
            java.lang.Double.doubleToRawLongBits(MemorySnapshot.capture().totalPssMb),
        )
        val sampling = java.util.concurrent.atomic.AtomicBoolean(true)
        val sampler = Thread {
            while (sampling.get()) {
                val cur = MemorySnapshot.capture().totalPssMb
                while (true) {
                    val prevBits = peakPssBits.get()
                    val prev = java.lang.Double.longBitsToDouble(prevBits)
                    if (cur <= prev) break
                    if (peakPssBits.compareAndSet(prevBits, java.lang.Double.doubleToRawLongBits(cur))) break
                }
                try {
                    Thread.sleep(250)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { isDaemon = true; start() }

        try {
            val tInit0 = System.nanoTime()
            Recognizer(
                device = Device.CPU,
                intraOpThreads = 2,
                ocrTier = OcrTier.ACCURATE,
                detectDocuments = true,
                sessionPolicy = policy,
                enablePageRegistration = pageReg,
                sequentialQuality = true,
            ).use { rec ->
                val initMs = (System.nanoTime() - tInit0) / 1e6

                // First (cold) run on passport 2011
                var passExact = 0
                val tFirst0 = System.nanoTime()
                decodeTestAssetRgb("conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg").use { img ->
                    rec.run(img, RunOptions(imgSize = imgSize, docconf = 0.5, wipeImages = true)).use { res ->
                        for ((k, v) in expPass2011) if (res.ocr[k] == v) passExact++
                    }
                }
                val firstMs = (System.nanoTime() - tFirst0) / 1e6

                // STS 2019 check
                var stsExact = 0
                decodeTestAssetRgb("conformance/material/STS_2019/synth_01_STS_2019.jpg").use { img ->
                    rec.run(img, RunOptions(imgSize = imgSize, docconf = 0.5, wipeImages = true)).use { res ->
                        for ((k, v) in expSts2019) if (res.ocr[k] == v) stsExact++
                    }
                }

                // Warm runs across mixed types
                val warmCases = listOf(
                    "conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg",
                    "conformance/material/INTPASSPORT_1997/synth_01_INTPASSPORT_1997.jpg",
                    "conformance/material/STS_2019/synth_01_STS_2019.jpg",
                    "conformance/material/DL_2020/synth_01_DL_2020.jpg",
                    "conformance/material/SNILS_1996/synth_01_SNILS_1996.jpg",
                )
                val warmTimes = mutableListOf<Double>()
                for (i in 0 until repeatWarm) {
                    val path = warmCases[i % warmCases.size]
                    decodeTestAssetRgb(path).use { img ->
                        val t0 = System.nanoTime()
                        rec.run(img, RunOptions(imgSize = imgSize, docconf = 0.5, wipeImages = true)).close()
                        warmTimes.add((System.nanoTime() - t0) / 1e6)
                    }
                }
                val endPss = MemorySnapshot.capture().totalPssMb
                val peakPss = maxOf(endPss, java.lang.Double.longBitsToDouble(peakPssBits.get()))
                val sorted = warmTimes.sorted()
                val p50 = sorted[sorted.size / 2]
                val p95 = sorted[((sorted.size - 1) * 0.95).toInt()]
                val line = String.format(
                    Locale.US,
                    "%s,%s,%s,%s,%s,%s,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%d,%d",
                    name, useMmap, xnnpack.name, policy.name, disableArena, pageReg, imgSize,
                    initMs, firstMs, p50, p95, peakPss, endPss, AndroidRuntimeConfig.sessionsCreated.get(),
                    passExact, expPass2011.size, stsExact, expSts2019.size,
                )
                Log.i(TAG, "ABLATION: $line")

                val outFile = File(appCtx.getExternalFilesDir(null) ?: appCtx.filesDir, "benchmark-results.csv")
                if (!outFile.exists()) {
                    outFile.writeText("experiment,use_mmap,xnnpack,policy,disable_arena,page_reg,img_size,init_ms,first_ms,warm_p50_ms,warm_p95_ms,peak_pss_mb,end_pss_mb,sessions_created,passport_exact_fields,passport_total_fields,sts_exact_fields,sts_total_fields\n")
                }
                outFile.appendText("$line\n")
            }
        } finally {
            sampling.set(false)
            sampler.interrupt()
            sampler.join(500)
            if (!useMmap) {
                File(appCtx.filesDir, "rdocs_file").deleteRecursively()
            }
        }
    }

    @Test fun test03a_eagerBaseCpu() = runSingleExperiment("eager_base_cpu", true, XnnpackMode.OFF, SessionPolicy.EAGER_BASE, false, true, 1500)
    @Test fun test03b_lazyPinnedCpu() = runSingleExperiment("lazy_pinned_cpu", true, XnnpackMode.OFF, SessionPolicy.LAZY_PINNED, false, true, 1500)
    @Test fun test03c_lazyPinnedNoArena() = runSingleExperiment("lazy_pinned_cpu_noarena", true, XnnpackMode.OFF, SessionPolicy.LAZY_PINNED, true, true, 1500)
    @Test fun test03d_stagedCpuNoArena() = runSingleExperiment("staged_cpu_noarena", true, XnnpackMode.OFF, SessionPolicy.STAGED, true, true, 1500)
    @Test fun test03e_stagedXnnpackNoArena() = runSingleExperiment("staged_xnnpack_noarena", true, XnnpackMode.DETECTORS_ONLY, SessionPolicy.STAGED, true, true, 1500)
    @Test fun test03f_lazyPinnedXnnpackNoArena() = runSingleExperiment("lazy_pinned_xnnpack_noarena", true, XnnpackMode.DETECTORS_ONLY, SessionPolicy.LAZY_PINNED, true, true, 1500)
    @Test fun test03g_stagedPageRegOff() = runSingleExperiment("staged_xnnpack_pagereg_off", true, XnnpackMode.DETECTORS_ONLY, SessionPolicy.STAGED, true, false, 1500)
    @Test fun test03h_staged2048pxNoArena() = runSingleExperiment("staged_xnnpack_2048px", true, XnnpackMode.DETECTORS_ONLY, SessionPolicy.STAGED, true, true, 2048)
    @Test fun test03i_stagedFileIoNoArena() = runSingleExperiment("staged_xnnpack_file_io", false, XnnpackMode.DETECTORS_ONLY, SessionPolicy.STAGED, true, true, 1500)

    @Test
    fun test04_stampOcrV4RegistrationParity() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true, forceExtract = true)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.DETECTORS_ONLY
        AndroidRuntimeConfig.disableCpuMemArena = true

        assertTrue("RegistrationPageReader models must be bundled", RegistrationPageReader.isAvailable(AndroidRuntimeConfig.modelsRoot))
        val t0 = System.nanoTime()
        RegistrationPageReader(
            modelsRoot = AndroidRuntimeConfig.modelsRoot,
            device = Device.CPU,
            threads = 2,
            staged = false,
        ).use { reader ->
            decodeTestAssetRgb("conformance/material/INTPASSPORTADDR_ALL/synth_01_INTPASSPORTADDR_ALL.jpg").use { img ->
                val reading = reader.readCanvas(img)
                val ms = (System.nanoTime() - t0) / 1e6
                val mem = MemorySnapshot.capture()
                Log.i(TAG, String.format(Locale.US, "STAMP_OCR_V4: stamps=%d time=%.1f ms PSS=%.1f MB", reading.stamps.size, ms, mem.totalPssMb))
                assertEquals("Expected 1 stamp on synthetic registration page", 1, reading.stamps.size)
                val st = reading.stamps[0]
                Log.i(TAG, "STAMP_OCR_V4 fields: ${st.fields} (kind=${st.kind}, conf=${st.confidence}, current=${st.current}, date=${st.canonicalDate})")
                assertEquals("registered", st.kind)
                assertTrue(st.current)
                assertEquals("16 АПРЕЛЯ 2000", st.fields["date"])
                assertEquals("999-321", st.fields["code"])
                assertEquals("ОМВД РОССИИ\nПО Г. ПРИМЕРСКУ", st.fields["issuer_line"])
                assertEquals("ОБЛ. ПРИМЕРСКАЯ\nГ. ПРИМЕРСК, Р-Н\nЗАРЕЧНЫЙ\nУЛ. ПОЛЕВАЯ, Д. 19,\nКОРП. 6, КВ. 94", st.fields["addr_line"])
            }
        }
    }

    @Test
    fun test05_profilePassportStages() {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.DETECTORS_ONLY
        AndroidRuntimeConfig.disableCpuMemArena = true

        Recognizer(
            device = Device.CPU,
            intraOpThreads = 2,
            ocrTier = OcrTier.ACCURATE,
            detectDocuments = true,
            sessionPolicy = SessionPolicy.LAZY_PINNED,
            enablePageRegistration = true,
            sequentialQuality = true,
        ).use { rec ->
            for (runIdx in 1..2) {
                decodeTestAssetRgb("conformance/material/INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg").use { img ->
                    val t0 = System.nanoTime()
                    rec.run(img, RunOptions(imgSize = 1500, docconf = 0.5, wipeImages = true)).use { res ->
                        val ms = (System.nanoTime() - t0) / 1e6
                        val mem = MemorySnapshot.capture()
                        Log.i(TAG, String.format(Locale.US, "PROFILE run#%d: total=%.0f ms docType=%s fields=%d PSS=%.1f MB", runIdx, ms, res.docType, res.ocr.size, mem.totalPssMb))
                        for ((k, v) in res.timings) {
                            Log.i(TAG, String.format(Locale.US, "  stage %-24s = %.3f s", k, v))
                        }
                    }
                }
            }
            for (m in AndroidRuntimeConfig.createMetrics) {
                Log.i(TAG, String.format(Locale.US, "  session %-22s src=%-4s xnn=%s create=%.1f ms firstRun=%.1f ms", m.modelKey, m.source, m.xnnpack, m.createMs, AndroidRuntimeConfig.firstRunMs[m.modelKey] ?: -1.0))
            }
        }
    }
}
