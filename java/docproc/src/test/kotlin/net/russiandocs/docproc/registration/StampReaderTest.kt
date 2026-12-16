package net.russiandocs.docproc.registration

import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.imaging.Pt
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File

class StampReaderTest {

    @Test
    fun cleanDateTextStripsTrailingYearMarker() {
        assertEquals("14.03.2022", StampReader.cleanDateText("14.03.2022 г."))
        assertEquals("14.03.2022", StampReader.cleanDateText("14.03.2022 Г"))
        assertEquals("14.03.2022", StampReader.cleanDateText("  14.03.2022  "))
    }

    @Test
    fun lineOrderStartsWithTopLeftOfLongSide() {
        // Tall box (20x100) vs wide box (100x20)
        val q = listOf(Pt(10.0, 10.0), Pt(10.0, 110.0), Pt(30.0, 110.0), Pt(30.0, 10.0))
        val ordered = StampOcr.lineOrder(q, horizontal = false)
        // Long side has length 100, and ordered[1].x >= ordered[0].x
        assertTrue(ordered[1].x >= ordered[0].x)
    }

    @Test
    fun stampAlignmentFallbackHandlesNoRulingLinesWithoutChannelCrash() {
        NativeLibraries.load()
        val mat = org.opencv.core.Mat.zeros(120, 200, org.opencv.core.CvType.CV_8UC3)
        mat.setTo(org.opencv.core.Scalar(240.0, 240.0, 240.0))
        org.opencv.imgproc.Imgproc.putText(
            mat, "TEST 123", org.opencv.core.Point(20.0, 70.0),
            org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX, 1.0,
            org.opencv.core.Scalar(20.0, 20.0, 20.0), 2,
        )
        net.russiandocs.docproc.imaging.Image.wrap(mat).use { bgr ->
            val angle = StampAlignment.estimateStampAngle(bgr)
            assertTrue(angle in -10.0..10.0)
        }
    }

    @Test
    fun endToEndSyntheticRegistrationPageIfModelsPresent() {
        val modelsRoot = File("../../../RussianDocs").canonicalFile
        val sample = File("../reference/conformance/material/INTPASSPORTADDR_ALL/synth_01_INTPASSPORTADDR_ALL.jpg").canonicalFile
        if (!RegistrationPageReader.isAvailable(modelsRoot.path) || !sample.isFile) {
            println("Skipping end-to-end stamp test (models or sample not present locally)")
            return
        }

        NativeLibraries.load()
        val prev = System.getProperty("russiandocs.models.root")
        try {
            // Point ModelPaths at sibling RussianDocs if env not already set
            RegistrationPageReader(modelsRoot = modelsRoot.path, device = Device.CPU, threads = 2, staged = false).use { reader ->
                Io.loadRgb(sample.path).use { img ->
                    val pageReading = reader.readCanvas(img)
                    println("KOTLIN STAMPS FOUND: ${pageReading.stamps.size} (orderBy=${pageReading.orderBy})")
                    for (st in pageReading.stamps) {
                        println("  STAMP #${st.index} kind=${st.kind} conf=${st.confidence} current=${st.current} cancels=${st.cancels} date=${st.canonicalDate} fields=${st.fields}")
                    }
                    assertTrue(pageReading.stamps.isNotEmpty(), "Expected at least one registration stamp on synthetic page")
                }
            }
        } finally {
            if (prev != null) System.setProperty("russiandocs.models.root", prev)
        }
    }
}
