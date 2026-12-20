package net.russiandocs.docproc

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.modules.QualityNet
import net.russiandocs.docproc.pipeline.QualityGate
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDouble
import org.opencv.core.Scalar
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class SharedContractTest {

    @BeforeTest
    fun loadNatives() {
        NativeLibraries.load()
    }

    private fun findContractFile(): File {
        var dir: File? = File(".").canonicalFile
        while (dir != null) {
            val candidate = File(dir, "base/contracts/laplacian_photometry.json")
            if (candidate.isFile) {
                return candidate
            }
            dir = dir.parentFile
        }
        error("Shared contract file base/contracts/laplacian_photometry.json not found walking up from ${File(".").canonicalPath}")
    }

    private fun loadContract(): JsonObject {
        val text = findContractFile().readText(Charsets.UTF_8)
        return Json.parseToJsonElement(text).jsonObject
    }

    private fun buildRgbMat(height: Int, width: Int, flatRgb: IntArray, swapRb: Boolean = false): Mat {
        require(flatRgb.size == height * width * 3) {
            "Expected ${height * width * 3} values for ${height}x${width}x3, got ${flatRgb.size}"
        }
        val bytes = ByteArray(flatRgb.size)
        if (swapRb) {
            var i = 0
            while (i < flatRgb.size) {
                bytes[i] = flatRgb[i + 2].toByte()
                bytes[i + 1] = flatRgb[i + 1].toByte()
                bytes[i + 2] = flatRgb[i].toByte()
                i += 3
            }
        } else {
            for (i in flatRgb.indices) {
                bytes[i] = flatRgb[i].toByte()
            }
        }
        val mat = Mat(height, width, CvType.CV_8UC3)
        mat.put(0, 0, bytes)
        return mat
    }

    private fun encodePng(mat: Mat): ByteArray {
        val buf = MatOfByte()
        try {
            assertTrue(Imgcodecs.imencode(".png", mat, buf), "Imgcodecs.imencode(.png) must succeed for ${mat.cols()}x${mat.rows()} type=${CvType.typeToString(mat.type())}")
            return buf.toArray()
        } finally {
            buf.release()
        }
    }

    private fun makePatternRgb(height: Int, width: Int): Mat {
        val mat = Mat(height, width, CvType.CV_8UC3)
        val data = ByteArray(height * width * 3)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val idx = (y * width + x) * 3
                val checker = ((x / 3) + (y / 3)) and 1
                data[idx] = if (checker == 0) (30 + (x * 7) % 190).toByte() else (210 - (y * 5) % 80).toByte()
                data[idx + 1] = (40 + ((x + y) * 11) % 180).toByte()
                data[idx + 2] = if (checker == 0) (220 - (x * 3) % 100).toByte() else (20 + (y * 9) % 160).toByte()
            }
        }
        mat.put(0, 0, data)
        return mat
    }

    private fun assertFinitePhotometry(photo: Map<String, Double>, label: String) {
        val expectedKeys = listOf(
            "photo_median",
            "photo_p5",
            "photo_p95",
            "photo_dyn_range",
            "photo_std",
            "photo_bright250_frac",
            "lap_var_norm1000",
        )
        assertTrue(photo.isNotEmpty(), "$label: photometry map must not be empty")
        for (k in expectedKeys) {
            val v = photo[k]
            assertTrue(v != null && v.isFinite(), "$label: missing or non-finite photometry key '$k' ($v)")
        }
    }

    private fun assertValidQualityNetPreprocess(img: Image, label: String) {
        val (tensor, valid) = QualityNet.preprocess(img)
        assertEquals(listOf(1, 3, 512, 512), tensor.shape.toList(), "$label: tensor shape mismatch")
        val data = tensor.asFloat32()
        assertEquals(1 * 3 * 512 * 512, data.size, "$label: tensor float count mismatch")
        for (i in data.indices) {
            assertTrue(data[i].isFinite(), "$label: non-finite tensor element at index $i: ${data[i]}")
        }
        assertEquals(32 * 32, valid.size, "$label: valid mask size mismatch")
        assertTrue(valid.any { it }, "$label: valid mask must be non-empty")
    }

    @Test
    fun laplacianAndPhotometryContractAllCases() {
        val contract = loadContract()
        val tolerances = contract["tolerances"]!!.jsonObject
        val tolRawLapVar = tolerances["raw_laplacian_var_abs"]!!.jsonPrimitive.double
        val tolScalar = tolerances["photo_scalar_abs"]!!.jsonPrimitive.double
        val tolBright250 = tolerances["photo_bright250_abs"]!!.jsonPrimitive.double
        val tolLapRel = tolerances["lap_var_norm1000_rel"]!!.jsonPrimitive.double

        val cases = contract["cases"]!!.jsonArray
        assertTrue(cases.isNotEmpty(), "Contract cases list must not be empty")
        assertEquals(6, cases.size, "Expected 6 shared contract cases in laplacian_photometry.json")

        for (elem in cases) {
            val c = elem.jsonObject
            val id = c["id"]!!.jsonPrimitive.content
            val height = c["height"]!!.jsonPrimitive.int
            val width = c["width"]!!.jsonPrimitive.int
            val flatArr = c["rgb_flat"]!!.jsonArray
            val flatRgb = IntArray(flatArr.size) { flatArr[it].jsonPrimitive.int }
            val expRawLapVar = c["expected_raw_laplacian_var"]!!.jsonPrimitive.double
            val expPhoto = c["expected_photometry"]!!.jsonObject

            val rgbMat = buildRgbMat(height, width, flatRgb)
            val gray = Mat()
            val lap = Mat()
            val meanMat = MatOfDouble()
            val stdMat = MatOfDouble()
            try {
                // 1. Raw 3x3 REFLECT_101 Laplacian variance on BT.601 grayscale
                Imgproc.cvtColor(rgbMat, gray, Imgproc.COLOR_RGB2GRAY)
                Imgproc.Laplacian(gray, lap, CvType.CV_64F, 1, 1.0, 0.0, Core.BORDER_REFLECT_101)
                Core.meanStdDev(lap, meanMat, stdMat)
                val stdVal = stdMat.toArray().firstOrNull() ?: 0.0
                val rawLapVar = stdVal * stdVal
                assertTrue(
                    abs(rawLapVar - expRawLapVar) <= tolRawLapVar,
                    "Case $id: raw Laplacian variance $rawLapVar != expected $expRawLapVar (tol=$tolRawLapVar)",
                )

                // 2. Production QualityGate.computeDocumentPhotometry
                val gotPhoto = Image.wrap(rgbMat.clone()).use { img ->
                    QualityGate.computeDocumentPhotometry(img)
                }
                assertFinitePhotometry(gotPhoto, "case=$id")

                val scalarKeys = listOf("photo_median", "photo_p5", "photo_p95", "photo_dyn_range", "photo_std")
                for (key in scalarKeys) {
                    val exp = expPhoto[key]!!.jsonPrimitive.double
                    val got = gotPhoto.getValue(key)
                    assertTrue(
                        abs(got - exp) <= tolScalar,
                        "Case $id.$key: got=$got expected=$exp (tol=$tolScalar)",
                    )
                }

                val expBright = expPhoto["photo_bright250_frac"]!!.jsonPrimitive.double
                val gotBright = gotPhoto.getValue("photo_bright250_frac")
                assertTrue(
                    abs(gotBright - expBright) <= tolBright250,
                    "Case $id.photo_bright250_frac: got=$gotBright expected=$expBright (tol=$tolBright250)",
                )

                val expLapNorm = expPhoto["lap_var_norm1000"]!!.jsonPrimitive.double
                val gotLapNorm = gotPhoto.getValue("lap_var_norm1000")
                val lapNormTol = if (abs(expLapNorm) <= 1e-6) 1e-6 else max(1e-6, abs(expLapNorm) * tolLapRel)
                assertTrue(
                    abs(gotLapNorm - expLapNorm) <= lapNormTol,
                    "Case $id.lap_var_norm1000: got=$gotLapNorm expected=$expLapNorm (tol=$lapNormTol)",
                )
            } finally {
                stdMat.release()
                meanMat.release()
                lap.release()
                gray.release()
                rgbMat.release()
            }
        }
    }

    @Test
    fun asymmetricRgbContractCatchesRgbBgrSwap() {
        val contract = loadContract()
        val cases = contract["cases"]!!.jsonArray
        assertTrue(cases.isNotEmpty(), "Contract cases list must not be empty")
        val target = cases
            .map { it.jsonObject }
            .firstOrNull { it["id"]!!.jsonPrimitive.content == "asymmetric_rgb_13x17" }
            ?: error("Contract case asymmetric_rgb_13x17 not found")

        val height = target["height"]!!.jsonPrimitive.int
        val width = target["width"]!!.jsonPrimitive.int
        val flatArr = target["rgb_flat"]!!.jsonArray
        val flatRgb = IntArray(flatArr.size) { flatArr[it].jsonPrimitive.int }

        val rgbPhoto = Image.wrap(buildRgbMat(height, width, flatRgb, swapRb = false)).use { img ->
            QualityGate.computeDocumentPhotometry(img)
        }
        val bgrPhoto = Image.wrap(buildRgbMat(height, width, flatRgb, swapRb = true)).use { img ->
            QualityGate.computeDocumentPhotometry(img)
        }

        val rgbMedian = rgbPhoto.getValue("photo_median")
        val bgrMedian = bgrPhoto.getValue("photo_median")
        assertTrue(
            abs(rgbMedian - bgrMedian) > 5.0,
            "Expected RGB/BGR swap to shift photo_median by > 5.0 on asymmetric_rgb_13x17, got rgb=$rgbMedian bgr=$bgrMedian",
        )
    }

    @Test
    fun adversarialImageFormatsAndCorruptBytes() {
        val validStatuses = setOf("pass", "warn", "reject")
        val baseRgb = makePatternRgb(48, 64)
        val baseBgr = Mat()
        val baseBgraOpaque = Mat()
        val baseRgbaOpaque = Mat()
        val baseBgraSemi = Mat()
        val baseRgbaSemi = Mat()
        val baseGray = Mat()
        val oddRgb = makePatternRgb(13, 17)
        val oddBgr = Mat()
        val tinyRgb = makePatternRgb(12, 12)
        val tinyBgr = Mat()
        val alphaChannelSemi = Mat(48, 64, CvType.CV_8UC1, Scalar(128.0))
        val channels = ArrayList<Mat>()

        try {
            Imgproc.cvtColor(baseRgb, baseBgr, Imgproc.COLOR_RGB2BGR)
            Imgproc.cvtColor(baseBgr, baseBgraOpaque, Imgproc.COLOR_BGR2BGRA)
            Imgproc.cvtColor(baseRgb, baseRgbaOpaque, Imgproc.COLOR_RGB2RGBA)
            Imgproc.cvtColor(baseRgb, baseGray, Imgproc.COLOR_RGB2GRAY)
            Imgproc.cvtColor(oddRgb, oddBgr, Imgproc.COLOR_RGB2BGR)
            Imgproc.cvtColor(tinyRgb, tinyBgr, Imgproc.COLOR_RGB2BGR)

            // Build semi-transparent BGRA (for PNG encode) and RGBA (for direct Mat checks) with alpha=128
            Core.split(baseBgraOpaque, channels)
            alphaChannelSemi.copyTo(channels[3])
            Core.merge(channels, baseBgraSemi)
            channels.forEach { it.release() }
            channels.clear()

            Core.split(baseRgbaOpaque, channels)
            alphaChannelSemi.copyTo(channels[3])
            Core.merge(channels, baseRgbaSemi)
            channels.forEach { it.release() }
            channels.clear()

            val rgbPng = encodePng(baseBgr)
            val rgbaOpaquePng = encodePng(baseBgraOpaque)
            val rgbaSemiPng = encodePng(baseBgraSemi)
            val grayPng = encodePng(baseGray)
            val oddPng = encodePng(oddBgr)
            val tinyPng = encodePng(tinyBgr)

            val rgbDecodedPhoto = Io.decodeRgb(rgbPng).use { img ->
                val photo = QualityGate.computeDocumentPhotometry(img)
                assertFinitePhotometry(photo, "rgb_png")
                val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                assertTrue(gate.status in validStatuses, "rgb_png: unexpected status ${gate.status}")
                assertValidQualityNetPreprocess(img, "rgb_png")
                photo
            }

            // Encoded 4-ch opaque RGBA PNG via Io.decodeRgb
            val rgbaOpaqueDecodedPhoto = Io.decodeRgb(rgbaOpaquePng).use { img ->
                assertEquals(3, img.channels, "Io.decodeRgb must return 3-channel RGB")
                val photo = QualityGate.computeDocumentPhotometry(img)
                assertFinitePhotometry(photo, "rgba_opaque_png")
                val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                assertTrue(gate.status in validStatuses, "rgba_opaque_png: unexpected status ${gate.status}")
                assertValidQualityNetPreprocess(img, "rgba_opaque_png")
                photo
            }
            assertEquals(rgbDecodedPhoto, rgbaOpaqueDecodedPhoto, "Opaque RGBA PNG photometry must match RGB PNG photometry")

            // Direct 4-ch opaque RGBA, 4-ch semi-transparent RGBA, and 1-ch grayscale Mats
            val directRgbaOpaquePhoto = Image.wrap(baseRgbaOpaque.clone()).use { img ->
                assertEquals(4, img.channels)
                val photo = QualityGate.computeDocumentPhotometry(img)
                assertFinitePhotometry(photo, "direct_rgba_opaque")
                val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                assertTrue(gate.status in validStatuses, "direct_rgba_opaque: unexpected status ${gate.status}")
                assertValidQualityNetPreprocess(img, "direct_rgba_opaque")
                photo
            }
            assertEquals(rgbDecodedPhoto, directRgbaOpaquePhoto, "Direct opaque RGBA photometry must match RGB photometry")

            Image.wrap(baseRgbaSemi.clone()).use { img ->
                assertEquals(4, img.channels)
                val photo = QualityGate.computeDocumentPhotometry(img)
                assertFinitePhotometry(photo, "direct_rgba_semi")
                val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                assertTrue(gate.status in validStatuses, "direct_rgba_semi: unexpected status ${gate.status}")
                assertValidQualityNetPreprocess(img, "direct_rgba_semi")
            }

            Image.wrap(baseGray.clone()).use { img ->
                assertEquals(1, img.channels)
                val photo = QualityGate.computeDocumentPhotometry(img)
                assertFinitePhotometry(photo, "direct_gray_1ch")
                val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                assertTrue(gate.status in validStatuses, "direct_gray_1ch: unexpected status ${gate.status}")
                assertValidQualityNetPreprocess(img, "direct_gray_1ch")
            }

            // Remaining encoded adversarial formats through full decode -> photometry -> evaluate -> preprocess
            val encodedCases = listOf(
                "rgba_semi_png" to rgbaSemiPng,
                "gray_1ch_png" to grayPng,
                "odd_13x17_png" to oddPng,
                "tiny_12x12_png" to tinyPng,
            )
            for ((label, bytes) in encodedCases) {
                Io.decodeRgb(bytes).use { img ->
                    val photo = QualityGate.computeDocumentPhotometry(img)
                    assertFinitePhotometry(photo, label)
                    val gate = QualityGate.evaluate(docImg = img, frameShape = img.height to img.width, docConf = 0.9)
                    assertTrue(gate.status in validStatuses, "$label: unexpected status ${gate.status}")
                    assertValidQualityNetPreprocess(img, label)
                }
            }

            // Corrupt JPEG bytes and empty byte array must throw cleanly
            val corruptJpeg = byteArrayOf(
                0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(),
                0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00,
                0xDE.toByte(), 0xAD.toByte(), 0xBE.toByte(), 0xEF.toByte(),
            )
            assertNull(Io.decodeSize(corruptJpeg), "decodeSize must return null for corrupt JPEG")
            assertFailsWith<IllegalArgumentException>("decodeRgb must reject corrupt JPEG bytes") {
                Io.decodeRgb(corruptJpeg).close()
            }

            val emptyBytes = ByteArray(0)
            assertNull(Io.decodeSize(emptyBytes), "decodeSize must return null for empty bytes")
            assertFailsWith<IllegalArgumentException>("decodeRgb must reject empty byte array") {
                Io.decodeRgb(emptyBytes).close()
            }
        } finally {
            channels.forEach { it.release() }
            alphaChannelSemi.release()
            tinyBgr.release()
            tinyRgb.release()
            oddBgr.release()
            oddRgb.release()
            baseGray.release()
            baseRgbaSemi.release()
            baseBgraSemi.release()
            baseRgbaOpaque.release()
            baseBgraOpaque.release()
            baseBgr.release()
            baseRgb.release()
        }
    }
}
