package net.russiandocs.android.scanner

import android.graphics.Bitmap
import android.graphics.Color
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
import net.russiandocs.docproc.inference.Session
import net.russiandocs.docproc.modules.QualityNet
import net.russiandocs.docproc.modules.QualityNetResult
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.QualityGate
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import net.russiandocs.docproc.tensors.NdArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.abs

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

    private fun prepareRuntimeAndQualityNet(): QualityNet {
        val appCtx = InstrumentationRegistry.getInstrumentation().targetContext
        NativeLibraries.load()
        AndroidAssetsSetup.prepare(appCtx, useMmap = true)
        AndroidRuntimeConfig.resetMetrics()
        AndroidRuntimeConfig.xnnpackMode = XnnpackMode.DETECTORS_ONLY
        AndroidRuntimeConfig.disableCpuMemArena = true
        val root = ModelPaths.root()
        val paths = ModelPaths.load(root)
        return checkNotNull(QualityNet.openOrNull(root, paths, Device.CPU, 2)) {
            "QualityNet ONNX must be bundled in APK assets"
        }
    }

    private fun makePatternRgbMat(height: Int, width: Int): Mat {
        val mat = Mat(height, width, CvType.CV_8UC3)
        val data = ByteArray(height * width * 3)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val idx = (y * width + x) * 3
                val checker = ((x / 4) + (y / 4)) and 1
                data[idx] = if (checker == 0) (30 + (x * 7) % 190).toByte() else (210 - (y * 5) % 80).toByte()
                data[idx + 1] = (40 + ((x + y) * 11) % 180).toByte()
                data[idx + 2] = if (checker == 0) (220 - (x * 3) % 100).toByte() else (20 + (y * 9) % 160).toByte()
            }
        }
        mat.put(0, 0, data)
        return mat
    }

    private fun rgbMatToBitmap(rgb: Mat, alpha: Int): Bitmap {
        val h = rgb.rows()
        val w = rgb.cols()
        val raw = ByteArray(h * w * 3)
        rgb.get(0, 0, raw)
        val pixels = IntArray(h * w)
        var i = 0
        var p = 0
        while (p < pixels.size) {
            val r = raw[i].toInt() and 0xFF
            val g = raw[i + 1].toInt() and 0xFF
            val b = raw[i + 2].toInt() and 0xFF
            pixels[p] = Color.argb(alpha, r, g, b)
            i += 3
            p++
        }
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun bitmapToPngBytes(bitmap: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        assertTrue("Bitmap PNG compression must succeed", bitmap.compress(Bitmap.CompressFormat.PNG, 100, out))
        return out.toByteArray()
    }

    private fun encodePng(mat: Mat): ByteArray {
        val buf = MatOfByte()
        try {
            assertTrue(
                "Imgcodecs.imencode(.png) must succeed for ${mat.cols()}x${mat.rows()} ${CvType.typeToString(mat.type())}",
                Imgcodecs.imencode(".png", mat, buf),
            )
            return buf.toArray()
        } finally {
            buf.release()
        }
    }

    private fun makeCornerMarkerBitmap(width: Int, height: Int): Bitmap {
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val halfW = width / 2
        val halfH = height / 2
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val color = when {
                    y < halfH && x < halfW -> Color.rgb(255, 0, 0)     // Top-Left: Red
                    y < halfH && x >= halfW -> Color.rgb(0, 255, 0)    // Top-Right: Green
                    y >= halfH && x < halfW -> Color.rgb(0, 0, 255)    // Bottom-Left: Blue
                    else -> Color.rgb(255, 255, 0)                     // Bottom-Right: Yellow
                }
                pixels[y * width + x] = color
            }
        }
        bmp.setPixels(pixels, 0, width, 0, 0, width, height)
        return bmp
    }

    private fun injectExifOrientation(jpeg: ByteArray, orientation: Int): ByteArray {
        require(jpeg.size >= 4 && jpeg[0] == 0xFF.toByte() && jpeg[1] == 0xD8.toByte()) {
            "Expected valid JPEG SOI header"
        }
        val app1 = byteArrayOf(
            0xFF.toByte(), 0xE1.toByte(), // APP1 marker
            0x00, 0x22,                   // Length = 34 bytes (2 + 6 + 8 + 2 + 12 + 4)
            0x45, 0x78, 0x69, 0x66, 0x00, 0x00, // "Exif\0\0"
            0x49, 0x49,                   // Little-endian TIFF header "II"
            0x2A, 0x00,                   // TIFF magic 42
            0x08, 0x00, 0x00, 0x00,       // Offset to IFD0 = 8
            0x01, 0x00,                   // IFD0 entry count = 1
            0x12, 0x01,                   // Tag 0x0112 (Orientation)
            0x03, 0x00,                   // Type 3 (SHORT)
            0x01, 0x00, 0x00, 0x00,       // Count = 1
            orientation.toByte(), 0x00, 0x00, 0x00, // Value (uint16 LE) + 2 pad bytes
            0x00, 0x00, 0x00, 0x00,       // Next IFD offset = 0
        )
        val out = ByteArray(jpeg.size + app1.size)
        out[0] = jpeg[0]
        out[1] = jpeg[1]
        System.arraycopy(app1, 0, out, 2, app1.size)
        System.arraycopy(jpeg, 2, out, 2 + app1.size, jpeg.size - 2)
        return out
    }

    private fun assertCornerColor(img: Image, x: Int, y: Int, expected: String, context: String) {
        val px = img.mat.get(y, x)
        assertNotNull("$context: pixel ($x,$y) missing", px)
        val r = px[0]
        val g = px[1]
        val b = px[2]
        val ok = when (expected) {
            "RED" -> r > 200.0 && g < 60.0 && b < 60.0
            "GREEN" -> g > 200.0 && r < 60.0 && b < 60.0
            "BLUE" -> b > 200.0 && r < 60.0 && g < 60.0
            "YELLOW" -> r > 200.0 && g > 200.0 && b < 60.0
            else -> false
        }
        assertTrue("$context: expected $expected at ($x,$y), got RGB=($r, $g, $b)", ok)
    }

    private fun assertFinitePhotometry(photo: Map<String, Double>, label: String) {
        val keys = listOf(
            "photo_median",
            "photo_p5",
            "photo_p95",
            "photo_dyn_range",
            "photo_std",
            "photo_bright250_frac",
            "lap_var_norm1000",
        )
        assertTrue("$label: photometry map must not be empty", photo.isNotEmpty())
        for (k in keys) {
            val v = photo[k]
            assertTrue("$label: photometry '$k' must be finite, got $v", v != null && v.isFinite())
        }
    }

    private fun assertValidQualityNetResult(res: QualityNetResult, label: String) {
        assertTrue("$label: QualityNet result must be valid", res.valid)
        assertTrue("$label: blurRisk must be finite, got ${res.blurRisk}", res.blurRisk.isFinite())
        assertTrue("$label: glareRisk must be finite, got ${res.glareRisk}", res.glareRisk.isFinite())
        assertTrue("$label: blurP90 must be finite, got ${res.blurP90}", res.blurP90.isFinite())
        assertTrue("$label: glareMax must be finite, got ${res.glareMax}", res.glareMax.isFinite())
        assertTrue("$label: infoCells must be > 0, got ${res.infoCells}", res.infoCells > 0)
    }

    private fun makeSyntheticDocumentRgb(width: Int = 800, height: Int = 600): Mat {
        val mat = Mat(height, width, CvType.CV_8UC3, Scalar(215.0, 215.0, 215.0))
        var y = 60
        while (y < height - 40) {
            Imgproc.putText(
                mat,
                "PASSPORT RF 1234 567890 IVANOV",
                Point(40.0, y.toDouble()),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                1.0,
                Scalar(20.0, 20.0, 20.0),
                2,
            )
            Imgproc.rectangle(
                mat,
                Point(40.0, (y + 10).toDouble()),
                Point((width - 60).toDouble(), (y + 14).toDouble()),
                Scalar(40.0, 40.0, 40.0),
                -1,
            )
            y += 48
        }
        return mat
    }

    private fun applySpecularGlare(src: Mat): Mat {
        val h = src.rows()
        val w = src.cols()
        val srcBytes = ByteArray(h * w * 3)
        src.get(0, 0, srcBytes)
        val outBytes = ByteArray(srcBytes.size)
        val cx = w * 0.5
        val cy = h * 0.5
        val rx2 = (w * 0.38) * (w * 0.38)
        val ry2 = (h * 0.38) * (h * 0.38)
        for (y in 0 until h) {
            val dy2 = (y - cy) * (y - cy) / ry2
            for (x in 0 until w) {
                val dx2 = (x - cx) * (x - cx) / rx2
                val alpha = (1.4 - (dx2 + dy2)).coerceIn(0.0, 1.0)
                val off = (y * w + x) * 3
                for (c in 0 until 3) {
                    val v = srcBytes[off + c].toInt() and 0xFF
                    val blended = (v * (1.0 - alpha) + 255.0 * alpha).toInt().coerceIn(0, 255)
                    outBytes[off + c] = blended.toByte()
                }
            }
        }
        val out = Mat(h, w, CvType.CV_8UC3)
        out.put(0, 0, outBytes)
        return out
    }

    private fun makeOcrWordCropBgr(text: String, bgLevel: Int, width: Int = 160, height: Int = 32): ByteArray {
        val mat = Mat(height, width, CvType.CV_8UC3, Scalar(bgLevel.toDouble(), bgLevel.toDouble(), bgLevel.toDouble()))
        try {
            Imgproc.putText(
                mat,
                text,
                Point(6.0, 24.0),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.7,
                Scalar(15.0, 15.0, 15.0),
                2,
            )
            val bytes = ByteArray(height * width * 3)
            mat.get(0, 0, bytes)
            return bytes
        } finally {
            mat.release()
        }
    }

    private fun packBgrBatch(crops: List<ByteArray>, height: Int, width: Int): NdArray {
        val cropLen = height * width * 3
        val data = ByteArray(crops.size * cropLen)
        for (i in crops.indices) {
            require(crops[i].size == cropLen)
            System.arraycopy(crops[i], 0, data, i * cropLen, cropLen)
        }
        return NdArray.fromUInt8(data, crops.size, height, width, 3)
    }

    private fun maxAbsDiff(a: FloatArray, aOff: Int, b: FloatArray, bOff: Int, length: Int): Float {
        var maxDiff = 0.0f
        for (i in 0 until length) {
            val d = abs(a[aOff + i] - b[bOff + i])
            if (d > maxDiff) maxDiff = d
        }
        return maxDiff
    }

    private fun assertAllFinite(values: FloatArray, label: String) {
        for (i in values.indices) {
            assertTrue("$label: non-finite output value at index $i: ${values[i]}", values[i].isFinite())
        }
    }

    @Test
    fun test03_imageFormatMatrixAndExifOrientation() {
        prepareRuntimeAndQualityNet().use { qn ->
            val baseRgb = makePatternRgbMat(64, 96)
            val baseBgr = Mat()
            val baseRgbaOpaque = Mat()
            val baseGray = Mat()
            val oddRgb = makePatternRgbMat(13, 17)
            val oddBgr = Mat()
            val tinyRgb = makePatternRgbMat(12, 12)
            val tinyBgr = Mat()
            val bmpOpaque = rgbMatToBitmap(baseRgb, 255)
            val bmpSemi = rgbMatToBitmap(baseRgb, 128)
            val markerBmp = makeCornerMarkerBitmap(240, 160)

            try {
                Imgproc.cvtColor(baseRgb, baseBgr, Imgproc.COLOR_RGB2BGR)
                Imgproc.cvtColor(baseRgb, baseRgbaOpaque, Imgproc.COLOR_RGB2RGBA)
                Imgproc.cvtColor(baseRgb, baseGray, Imgproc.COLOR_RGB2GRAY)
                Imgproc.cvtColor(oddRgb, oddBgr, Imgproc.COLOR_RGB2BGR)
                Imgproc.cvtColor(tinyRgb, tinyBgr, Imgproc.COLOR_RGB2BGR)

                val rgbPhoto = Image.wrap(baseRgb.clone()).use { img ->
                    val photo = QualityGate.computeDocumentPhotometry(img)
                    assertFinitePhotometry(photo, "base_rgb")
                    assertValidQualityNetResult(qn.predict(img), "base_rgb")
                    photo
                }

                // 4-ch RGBA PNGs from Android ARGB_8888 Bitmap (opaque + semi-transparent)
                val rgbaOpaquePng = bitmapToPngBytes(bmpOpaque)
                val rgbaSemiPng = bitmapToPngBytes(bmpSemi)
                val rgbaOpaqueDecodedPhoto = Io.decodeRgb(rgbaOpaquePng).use { img ->
                    assertEquals(3, img.channels)
                    val photo = QualityGate.computeDocumentPhotometry(img)
                    assertFinitePhotometry(photo, "rgba_opaque_png")
                    assertValidQualityNetResult(qn.predict(img), "rgba_opaque_png")
                    photo
                }
                assertEquals("Opaque RGBA PNG photometry must match RGB photometry", rgbPhoto, rgbaOpaqueDecodedPhoto)

                // Direct 4-ch Mat (CV_8UC4) and 1-ch Mat (CV_8UC1) bypass imdecode channel expansion
                val directRgbaPhoto = Image.wrap(baseRgbaOpaque.clone()).use { img ->
                    assertEquals(4, img.channels)
                    val photo = QualityGate.computeDocumentPhotometry(img)
                    assertFinitePhotometry(photo, "direct_rgba_4ch")
                    assertValidQualityNetResult(qn.predict(img), "direct_rgba_4ch")
                    photo
                }
                assertEquals("Direct 4-ch RGBA photometry must match RGB photometry", rgbPhoto, directRgbaPhoto)

                Image.wrap(baseGray.clone()).use { img ->
                    assertEquals(1, img.channels)
                    val photo = QualityGate.computeDocumentPhotometry(img)
                    assertFinitePhotometry(photo, "direct_gray_1ch")
                    assertValidQualityNetResult(qn.predict(img), "direct_gray_1ch")
                }

                val encodedFormats = listOf(
                    "rgba_semi_png" to rgbaSemiPng,
                    "gray_1ch_png" to encodePng(baseGray),
                    "odd_13x17_png" to encodePng(oddBgr),
                    "tiny_12x12_png" to encodePng(tinyBgr),
                )
                for ((label, bytes) in encodedFormats) {
                    Io.decodeRgb(bytes).use { img ->
                        val photo = QualityGate.computeDocumentPhotometry(img)
                        assertFinitePhotometry(photo, label)
                        assertValidQualityNetResult(qn.predict(img), label)
                    }
                }

                // Corrupt JPEG and empty bytes must fail cleanly
                val corruptJpeg = byteArrayOf(
                    0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(),
                    0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00,
                    0xDE.toByte(), 0xAD.toByte(), 0xBE.toByte(), 0xEF.toByte(),
                )
                assertNull("decodeSize must return null for corrupt JPEG", Io.decodeSize(corruptJpeg))
                var corruptThrew = false
                try {
                    Io.decodeRgb(corruptJpeg).close()
                } catch (_: IllegalArgumentException) {
                    corruptThrew = true
                }
                assertTrue("decodeRgb must throw IllegalArgumentException for corrupt JPEG", corruptThrew)

                assertNull("decodeSize must return null for empty bytes", Io.decodeSize(ByteArray(0)))
                var emptyThrew = false
                try {
                    Io.decodeRgb(ByteArray(0)).close()
                } catch (_: IllegalArgumentException) {
                    emptyThrew = true
                }
                assertTrue("decodeRgb must throw IllegalArgumentException for empty bytes", emptyThrew)

                // EXIF Orientation 1, 3, 6, 8 on non-square 240x160 corner-marker JPEG
                val jpegOut = ByteArrayOutputStream()
                assertTrue("Marker JPEG compression must succeed", markerBmp.compress(Bitmap.CompressFormat.JPEG, 95, jpegOut))
                val baseJpeg = jpegOut.toByteArray()

                data class ExifCase(
                    val orientation: Int,
                    val expW: Int,
                    val expH: Int,
                    val tl: String,
                    val tr: String,
                    val bl: String,
                    val br: String,
                )

                val exifCases = listOf(
                    ExifCase(1, 240, 160, "RED", "GREEN", "BLUE", "YELLOW"),
                    ExifCase(3, 240, 160, "YELLOW", "BLUE", "GREEN", "RED"),
                    ExifCase(6, 160, 240, "BLUE", "RED", "YELLOW", "GREEN"),
                    ExifCase(8, 160, 240, "GREEN", "YELLOW", "RED", "BLUE"),
                )
                val pad = 24
                for (c in exifCases) {
                    val tagged = injectExifOrientation(baseJpeg, c.orientation)
                    Io.decodeRgb(tagged).use { img ->
                        val label = "exif_${c.orientation}"
                        assertEquals("$label width mismatch", c.expW, img.width)
                        assertEquals("$label height mismatch", c.expH, img.height)
                        assertCornerColor(img, pad, pad, c.tl, "$label TL")
                        assertCornerColor(img, img.width - 1 - pad, pad, c.tr, "$label TR")
                        assertCornerColor(img, pad, img.height - 1 - pad, c.bl, "$label BL")
                        assertCornerColor(img, img.width - 1 - pad, img.height - 1 - pad, c.br, "$label BR")
                        assertFinitePhotometry(QualityGate.computeDocumentPhotometry(img), label)
                        assertValidQualityNetResult(qn.predict(img), label)
                    }
                }
            } finally {
                markerBmp.recycle()
                bmpSemi.recycle()
                bmpOpaque.recycle()
                tinyBgr.release()
                tinyRgb.release()
                oddBgr.release()
                oddRgb.release()
                baseGray.release()
                baseRgbaOpaque.release()
                baseBgr.release()
                baseRgb.release()
            }
        }
    }

    @Test
    fun test04_distinctInputAndBatchConsistency() {
        val sharpMat = makeSyntheticDocumentRgb(800, 600)
        val blurMat = Mat()
        val glareMat = applySpecularGlare(sharpMat)
        try {
            Imgproc.GaussianBlur(sharpMat, blurMat, Size(0.0, 0.0), 10.0)

            // 1. QualityNet v2 distinct & monotonic scores on sharp vs blurred vs glare
            prepareRuntimeAndQualityNet().use { qn ->
                val sharpRes = Image.wrap(sharpMat.clone()).use { qn.predict(it) }
                val blurRes = Image.wrap(blurMat.clone()).use { qn.predict(it) }
                val glareRes = Image.wrap(glareMat.clone()).use { qn.predict(it) }
                Log.i(TAG, "distinct QualityNet: sharp=$sharpRes blurred=$blurRes glare=$glareRes")

                assertValidQualityNetResult(sharpRes, "sharp")
                assertValidQualityNetResult(blurRes, "blurred")
                assertValidQualityNetResult(glareRes, "glare")

                assertTrue(
                    "Expected blurred blurRisk (${blurRes.blurRisk}) > sharp blurRisk (${sharpRes.blurRisk}) + 0.3",
                    blurRes.blurRisk > sharpRes.blurRisk + 0.3,
                )
                assertTrue(
                    "Expected glare glareRisk (${glareRes.glareRisk}) > sharp glareRisk (${sharpRes.glareRisk}) + 0.3",
                    glareRes.glareRisk > sharpRes.glareRisk + 0.3,
                )
            }

            // 2. Dynamic-batch ONNX consistency on OCR/cyrillic_accurate: batch 1 -> 2 -> 8 -> 1
            val root = ModelPaths.root()
            val paths = ModelPaths.load(root)
            val ocrModelPath = File(ModelPaths.resolve(root, paths, "OCRCyrillicAccurate"), "ONNX/model.onnx").path
            val labels = listOf("PASSPORT", "IVANOV", "SERGEI", "123456", "MOSCOW", "01021990", "RUSSIA", "770-001")
            val crops = labels.mapIndexed { idx, text -> makeOcrWordCropBgr(text, bgLevel = 220 + idx * 4) }

            Session(ocrModelPath, Device.CPU, 2).use { session ->
                val singleOutputs = ArrayList<FloatArray>(crops.size)
                var timeSteps = -1
                var numClasses = -1
                var rowLen = -1

                // Leading batch=1 per item
                for (i in crops.indices) {
                    val out = session.run(listOf(packBgrBatch(listOf(crops[i]), 32, 160)))[0]
                    assertEquals("OCR batch=1 rank mismatch", 3, out.shape.size)
                    assertEquals("OCR batch=1 dim0 mismatch", 1, out.shape[0])
                    if (timeSteps < 0) {
                        timeSteps = out.shape[1]
                        numClasses = out.shape[2]
                        rowLen = timeSteps * numClasses
                        assertTrue("OCR time steps must be > 0", timeSteps > 0)
                        assertTrue("OCR class count must be > 0", numClasses > 0)
                    } else {
                        assertEquals("OCR time steps changed for item $i", timeSteps, out.shape[1])
                        assertEquals("OCR class count changed for item $i", numClasses, out.shape[2])
                    }
                    val vals = out.asFloat32()
                    assertAllFinite(vals, "ocr_b1_item_$i")
                    singleOutputs.add(vals)
                }

                // Distinct inputs must produce distinct outputs
                for (i in 1 until singleOutputs.size) {
                    val diff = maxAbsDiff(singleOutputs[0], 0, singleOutputs[i], 0, rowLen)
                    assertTrue("OCR batch=1 outputs for '${labels[0]}' and '${labels[i]}' must differ (maxDiff=$diff)", diff > 1e-3f)
                }

                // Batch=2 matches batch=1 per item and rows differ
                val out2 = session.run(listOf(packBgrBatch(crops.subList(0, 2), 32, 160)))[0]
                assertEquals(listOf(2, timeSteps, numClasses), out2.shape.toList())
                val vals2 = out2.asFloat32()
                assertAllFinite(vals2, "ocr_b2")
                assertTrue(
                    "OCR batch=2 rows must differ",
                    maxAbsDiff(vals2, 0, vals2, rowLen, rowLen) > 1e-3f,
                )
                for (i in 0 until 2) {
                    val diff = maxAbsDiff(vals2, i * rowLen, singleOutputs[i], 0, rowLen)
                    assertTrue("OCR batch=2 row $i mismatch vs batch=1 (maxDiff=$diff)", diff <= 1e-4f)
                }

                // Batch=8 matches batch=1 per item and adjacent rows differ
                val out8 = session.run(listOf(packBgrBatch(crops, 32, 160)))[0]
                assertEquals(listOf(8, timeSteps, numClasses), out8.shape.toList())
                val vals8 = out8.asFloat32()
                assertAllFinite(vals8, "ocr_b8")
                for (i in 0 until 7) {
                    val adjDiff = maxAbsDiff(vals8, i * rowLen, vals8, (i + 1) * rowLen, rowLen)
                    assertTrue("OCR batch=8 rows $i and ${i + 1} must differ (maxDiff=$adjDiff)", adjDiff > 1e-3f)
                }
                for (i in crops.indices) {
                    val diff = maxAbsDiff(vals8, i * rowLen, singleOutputs[i], 0, rowLen)
                    assertTrue("OCR batch=8 row $i mismatch vs batch=1 (maxDiff=$diff)", diff <= 1e-4f)
                }

                // Trailing batch=1 after batch=8 matches initial batch=1
                val outTail = session.run(listOf(packBgrBatch(listOf(crops[0]), 32, 160)))[0]
                assertEquals(listOf(1, timeSteps, numClasses), outTail.shape.toList())
                val valsTail = outTail.asFloat32()
                assertAllFinite(valsTail, "ocr_b1_tail")
                val tailDiff = maxAbsDiff(valsTail, 0, singleOutputs[0], 0, rowLen)
                assertTrue("OCR trailing batch=1 mismatch vs initial batch=1 (maxDiff=$tailDiff)", tailDiff <= 1e-5f)
            }
        } finally {
            glareMat.release()
            blurMat.release()
            sharpMat.release()
        }
    }
}
