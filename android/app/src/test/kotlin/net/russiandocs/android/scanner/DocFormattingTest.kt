package net.russiandocs.android.scanner

import net.russiandocs.docproc.pipeline.QualityGateReason
import net.russiandocs.docproc.pipeline.QualityGateResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class DocFormattingTest {

    @Test
    fun buildQualityChipsNullOrPassReturnsEmpty() {
        assertTrue(DocFormatting.buildQualityChips(null as QualityGateResult?).isEmpty())
        val pass = QualityGateResult(
            status = "pass",
            mode = "warn",
            stopped = false,
            reasons = listOf(QualityGateReason("doc_clipped", "info", 1.0, 1.0)),
            metrics = emptyMap(),
        )
        assertTrue(DocFormatting.buildQualityChips(pass).isEmpty())
    }

    @Test
    fun buildQualityChipsMapsOnlyCalibratedWarnAndRejectReasons() {
        val gate = QualityGateResult(
            status = "reject",
            mode = "warn",
            stopped = false,
            reasons = listOf(
                QualityGateReason("blur", "reject", 0.72, 0.58),
                QualityGateReason("glare", "warn", 0.75, 0.72),
                QualityGateReason("doc_too_small", "warn", 320.0, 380.0),
                QualityGateReason("too_dark", "warn", 60.0, 85.0),
                QualityGateReason("too_bright", "warn", 0.70, 0.65),
                QualityGateReason("low_contrast", "warn", 40.0, 50.0),
                QualityGateReason("extreme_perspective", "warn", 20.0, 15.0),
                QualityGateReason("doc_clipped", "info", 2.0, 1.0),
                QualityGateReason("low_doc_conf", "warn", 0.60, 0.75),
                QualityGateReason("blur", "warn", 0.30, 0.22), // duplicate label
                QualityGateReason("print_spoofing", "warn", 0.50, 0.90), // must never surface
            ),
            metrics = emptyMap(),
        )

        val chips = DocFormatting.buildQualityChips(gate)
        assertEquals(
            listOf(
                QualityChipData("Размытие", ok = false),
                QualityChipData("Блик", ok = false),
                QualityChipData("Малый размер", ok = false),
                QualityChipData("Темно", ok = false),
                QualityChipData("Засвет", ok = false),
                QualityChipData("Низкий контраст", ok = false),
                QualityChipData("Сильный наклон", ok = false),
            ),
            chips,
        )
    }

    @Test
    fun legacyMapOverloadAlwaysReturnsEmpty() {
        val legacy = mapOf(
            "Blur" to "bad",
            "Glare" to "bad",
            "PrintSpoofing" to "FAKE",
            "LCDSpoofing" to "FAKE",
        )
        assertTrue(DocFormatting.buildQualityChips(legacy).isEmpty())
    }

    @Test
    fun previewLumaClassificationAndYPlaneSampler() {
        assertEquals(LivePreviewHint.TOO_DARK, classifyPreviewLuma(30.0, 20.0))
        assertEquals(LivePreviewHint.LOW_SHARPNESS, classifyPreviewLuma(120.0, 1.5))
        assertEquals(LivePreviewHint.READY, classifyPreviewLuma(120.0, 8.0))

        val w = 128
        val h = 128
        // Flat bright buffer -> LOW_SHARPNESS
        val flat = ByteBuffer.allocate(w * h)
        for (i in 0 until w * h) flat.put(150.toByte())
        flat.flip()
        assertEquals(LivePreviewHint.LOW_SHARPNESS, analyzePreviewYPlane(flat, w, h, w, 1))

        // Dark buffer -> TOO_DARK
        val dark = ByteBuffer.allocate(w * h)
        for (i in 0 until w * h) dark.put(20.toByte())
        dark.flip()
        assertEquals(LivePreviewHint.TOO_DARK, analyzePreviewYPlane(dark, w, h, w, 1))

        // Checkerboard high-contrast center -> READY
        val sharp = ByteBuffer.allocate(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val v = if ((x + y) % 2 == 0) 200 else 80
                sharp.put(v.toByte())
            }
        }
        sharp.flip()
        assertEquals(LivePreviewHint.READY, analyzePreviewYPlane(sharp, w, h, w, 1))
    }
}
