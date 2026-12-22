package net.russiandocs.docproc

import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.Field
import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldChecks.MISMATCH
import net.russiandocs.docproc.pipeline.FieldChecks.UNCHECKED
import net.russiandocs.docproc.pipeline.FieldChecks.VERIFIED
import net.russiandocs.docproc.pipeline.OcrOptions
import net.russiandocs.docproc.pipeline.SplitWords
import net.russiandocs.docproc.postprocess.Box
import net.russiandocs.docproc.viewmodel.Labels
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import java.time.LocalDate
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Tests for Russian INN certificate & 2026 EGRN extract support — parity with Python `tests/test_inn_support.py`:
 * - `OcrOptions` routing for `INN_1999`, `INN_2011`, `INN_2017`, `INN_EGRN_2026`
 * - `Labels` canonical field ordering for `INN` and `INN_EGRN`
 * - 12-digit FNS INN checksum validation (`INN-1`, `INN-2`, `INN-3`, `GEN-1`/`GEN-2`)
 * - Duplicate header/table field deduplication on `INN_EGRN*` via `SplitWords.run`
 */
class InnSupportTests {

    private val today = LocalDate.of(2026, 12, 22)

    @BeforeTest
    fun loadNatives() {
        NativeLibraries.load()
    }

    private fun solidPatch(width: Int, height: Int, value: Int): Image {
        val mat = Mat(height, width, CvType.CV_8UC3, Scalar(value.toDouble(), value.toDouble(), value.toDouble()))
        return Image.wrap(mat)
    }

    private fun box(x1: Double, y1: Double, x2: Double, y2: Double, conf: Double, label: String): Box = Box().also {
        it.x1 = x1; it.y1 = y1; it.x2 = x2; it.y2 = y2; it.conf = conf; it.label = label
    }

    @Test
    fun innOptionsAndFamilyCoverAllFourGenerations() {
        val expectedSplit = listOf(
            "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
            "Birth_date", "Birth_place_ru", "Issue_date", "Issue_organization_ru",
        )
        val expectedRu = listOf(
            "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
            "Birth_date", "Birth_place_ru", "Licence_number", "Issue_date",
            "Issue_organization_ru", "Issue_organisation_code",
        )

        for (docType in listOf("INN_1999", "INN_2011", "INN_2017", "INN_EGRN_2026")) {
            val (base, _) = OcrOptions.splitDocType(docType)
            val optsFromBase = OcrOptions.forDocType(base)
            val optsFromFull = OcrOptions.forDocType(docType)
            val optsLower = OcrOptions.forDocType(docType.lowercase())

            assertEquals(optsFromBase, optsFromFull, docType)
            assertEquals(optsFromBase, optsLower, docType)
            assertEquals(expectedSplit, optsFromBase.neededSplit, docType)
            assertEquals(emptyList(), optsFromBase.enFields, docType)
            assertEquals(expectedRu, optsFromBase.ruFields, docType)
            assertFalse(optsFromBase.needsLicenceRotation, docType)
            assertFalse(optsFromBase.hasAddress, docType)
            assertTrue("Licence_number" in optsFromBase.ruFields, docType)
            assertFalse("Licence_number" in optsFromBase.neededSplit, docType)
            assertFalse("Issue_organisation_code" in optsFromBase.neededSplit, docType)

            assertEquals("INN", FieldChecks.family(docType), docType)
        }

        // Negative control: unrelated doc types must not land in the INN branch.
        val innOpts = OcrOptions.forDocType("INN_2017")
        for (other in listOf("INTPASSPORT_2011", "SNILS_1996", "DL_2020", "STS_2019", "NONE")) {
            assertTrue(OcrOptions.forDocType(other) != innOpts, other)
        }
    }

    @Test
    fun labelsOrderInnAndInnEgrnCanonically() {
        val shuffled = listOf(
            "Issue_organisation_code", "Licence_number", "Birth_date",
            "First_name_ru", "Issue_organization_ru", "Last_name_ru",
            "Middle_name_ru", "Issue_date", "Sex_ru", "Birth_place_ru",
        )
        val expected = listOf(
            "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
            "Birth_date", "Birth_place_ru",
            "Licence_number", "Issue_date",
            "Issue_organization_ru", "Issue_organisation_code",
        )
        assertEquals(expected, Labels.orderFields("INN_2017", shuffled))
        assertEquals(expected, Labels.orderFields("INN_EGRN_2026", shuffled))
    }

    @Test
    fun inn12ChecksumValidationVerifiesValidAndCatchesErrors() {
        // Valid 12-digit synthetic test INN (region 00, valid FNS check digits: d11=8, d12=7).
        val ocr = mapOf(
            "Licence_number" to "001234567887",
            "Last_name_ru" to "ТЕСТОВ",
            "First_name_ru" to "ИВАН",
            "Birth_date" to "15.04.1990",
            "Issue_date" to "07.05.2022",
            "Issue_organisation_code" to "0012",
        )
        val res = FieldChecks.fieldChecks(ocr, "INN_2017", today)
        assertEquals(VERIFIED, res.getValue("Licence_number").status)
        val byId = res.getValue("Licence_number").checks.associateBy { it.id }
        assertEquals("ok", byId.getValue("INN-1").result)
        assertEquals("ok", byId.getValue("INN-2").result)
        assertEquals("87", byId.getValue("INN-2").reference)
        assertTrue(res.getValue("Licence_number").notes.isEmpty())
        assertTrue(res.getValue("Issue_organisation_code").notes.isEmpty())
        assertEquals(UNCHECKED, res.getValue("Birth_date").status)
        assertEquals(UNCHECKED, res.getValue("Issue_date").status)

        // Edge case where sum11 % 11 == 10 -> d11 = 0 ("0001000000" -> d11=0, d12=4).
        val mod10Res = FieldChecks.fieldChecks(ocr + ("Licence_number" to "000100000004"), "INN_2017", today)
        assertEquals(VERIFIED, mod10Res.getValue("Licence_number").status)
        assertEquals("04", mod10Res.getValue("Licence_number").checks.first { it.id == "INN-2" }.reference)

        // Single-digit corruption in check digit (87 -> 88) must be caught as MISMATCH.
        val badRes = FieldChecks.fieldChecks(ocr + ("Licence_number" to "001234567888"), "INN_2011", today)
        assertEquals(MISMATCH, badRes.getValue("Licence_number").status)
        val badById = badRes.getValue("Licence_number").checks.associateBy { it.id }
        assertEquals("ok", badById.getValue("INN-1").result)
        assertEquals(MISMATCH, badById.getValue("INN-2").result)
        assertEquals("87", badById.getValue("INN-2").reference)

        // Non-digit OCR noise in INN must fail INN-1 format.
        val noisyRes = FieldChecks.fieldChecks(ocr + ("Licence_number" to "00123456788О"), "INN_EGRN_2026", today)
        assertEquals(MISMATCH, noisyRes.getValue("Licence_number").status)
        assertEquals(MISMATCH, noisyRes.getValue("Licence_number").checks.first { it.id == "INN-1" }.result)

        // Wrong digit count fails INN-1 and skips INN-2.
        val shortRes = FieldChecks.fieldChecks(ocr + ("Licence_number" to "00123456788"), "INN_2017", today)
        assertEquals(MISMATCH, shortRes.getValue("Licence_number").status)
        assertEquals(listOf("INN-1"), shortRes.getValue("Licence_number").checks.map { it.id })

        // Spaced 12-cell OCR output with valid check digits must still verify cleanly.
        val spacedRes = FieldChecks.fieldChecks(ocr + ("Licence_number" to "0 0 1 2 3 4 5 6 7 8 8 7"), "INN_1999", today)
        assertEquals(VERIFIED, spacedRes.getValue("Licence_number").status)

        // Different tax office region produces soft note INN-3 on both fields without downgrading VERIFIED.
        val movedRes = FieldChecks.fieldChecks(ocr + ("Issue_organisation_code" to "7701"), "INN_2017", today)
        assertEquals(VERIFIED, movedRes.getValue("Licence_number").status)
        assertEquals(UNCHECKED, movedRes.getValue("Issue_organisation_code").status)
        val numNote = movedRes.getValue("Licence_number").notes.single()
        val codeNote = movedRes.getValue("Issue_organisation_code").notes.single()
        assertEquals("INN-3", numNote.id)
        assertEquals("INN region 00 differs from tax office code 7701", numNote.text)
        assertEquals(numNote, codeNote)

        // Non-4-digit code must not emit INN-3.
        val shortCodeRes = FieldChecks.fieldChecks(ocr + ("Issue_organisation_code" to "770"), "INN_2017", today)
        assertTrue(shortCodeRes.getValue("Licence_number").notes.isEmpty())

        // Impossible chronology (issue before birth) flagged by GEN-2.
        val badDatesRes = FieldChecks.fieldChecks(
            ocr + mapOf("Birth_date" to "15.04.2024", "Issue_date" to "07.05.2022"),
            "INN_2017",
            today,
        )
        assertEquals(MISMATCH, badDatesRes.getValue("Birth_date").status)
        assertEquals(MISMATCH, badDatesRes.getValue("Issue_date").status)

        // Future issue date flagged by GEN-2.
        val futureRes = FieldChecks.fieldChecks(ocr + ("Issue_date" to "01.01.2030"), "INN_2017", today)
        assertEquals(MISMATCH, futureRes.getValue("Issue_date").status)

        // Child INN (age < 14) is valid — no minimum age rule.
        val childRes = FieldChecks.fieldChecks(
            ocr + mapOf("Birth_date" to "15.04.2020", "Issue_date" to "07.05.2022"),
            "INN_2017",
            today,
        )
        assertEquals(UNCHECKED, childRes.getValue("Birth_date").status)
        assertEquals(UNCHECKED, childRes.getValue("Issue_date").status)
    }

    @Test
    fun innEgrnDeduplicatesHeaderAndTableBoxesKeepingHighestConfidence() {
        val options = OcrOptions.forDocType("INN_EGRN_2026")
        val fields = listOf(
            Field(box(100.0, 150.0, 220.0, 180.0, 0.72, "Last_name_ru"), solidPatch(120, 30, 10)),
            Field(box(300.0, 420.0, 420.0, 450.0, 0.95, "Last_name_ru"), solidPatch(120, 30, 20)),
            Field(box(100.0, 185.0, 220.0, 215.0, 0.88, "First_name_ru"), solidPatch(120, 30, 50)),
            Field(box(300.0, 455.0, 420.0, 485.0, 0.61, "First_name_ru"), solidPatch(120, 30, 60)),
            Field(box(100.0, 220.0, 220.0, 250.0, 0.70, "Middle_name_ru"), solidPatch(120, 30, 70)),
            Field(box(300.0, 490.0, 420.0, 520.0, 0.92, "Middle_name_ru"), solidPatch(120, 30, 80)),
            Field(box(100.0, 255.0, 220.0, 285.0, 0.65, "Birth_date"), solidPatch(120, 30, 90)),
            Field(box(300.0, 525.0, 420.0, 555.0, 0.96, "Birth_date"), solidPatch(120, 30, 100)),
            Field(box(100.0, 290.0, 260.0, 320.0, 0.91, "Licence_number"), solidPatch(160, 30, 30)),
            Field(box(300.0, 560.0, 460.0, 590.0, 0.80, "Licence_number"), solidPatch(160, 30, 40)),
        )
        try {
            val split = SplitWords.run(
                fields = fields,
                options = options,
                docType = "INN_EGRN",
                cyrillicSupportsSpace = false,
                latinSupportsSpace = false,
            ) { img ->
                listOf(box(0.0, 0.0, img.width.toDouble(), img.height.toDouble(), 0.99, "Word")) to
                    listOf(img.clone())
            }
            try {
                val byLabel = split.fields.associateBy { it.label }
                assertEquals(1, byLabel.getValue("Last_name_ru").patches.size)
                assertEquals(20, firstPixelValue(byLabel.getValue("Last_name_ru").patches[0]))
                assertEquals(1, byLabel.getValue("First_name_ru").patches.size)
                assertEquals(50, firstPixelValue(byLabel.getValue("First_name_ru").patches[0]))
                assertEquals(1, byLabel.getValue("Middle_name_ru").patches.size)
                assertEquals(80, firstPixelValue(byLabel.getValue("Middle_name_ru").patches[0]))
                assertEquals(1, byLabel.getValue("Birth_date").patches.size)
                assertEquals(100, firstPixelValue(byLabel.getValue("Birth_date").patches[0]))
                assertEquals(1, byLabel.getValue("Licence_number").patches.size)
                assertEquals(30, firstPixelValue(byLabel.getValue("Licence_number").patches[0]))
            } finally {
                SplitWords.closeAll(split.fields)
            }

            // Negative control: plain INN (not INN_EGRN) keeps both Last_name_ru boxes (only Licence_number is deduplicated).
            val plainSplit = SplitWords.run(
                fields = fields,
                options = options,
                docType = "INN",
                cyrillicSupportsSpace = false,
                latinSupportsSpace = false,
            ) { img ->
                listOf(box(0.0, 0.0, img.width.toDouble(), img.height.toDouble(), 0.99, "Word")) to
                    listOf(img.clone())
            }
            try {
                val byLabel = plainSplit.fields.associateBy { it.label }
                assertEquals(2, byLabel.getValue("Last_name_ru").patches.size)
                assertEquals(1, byLabel.getValue("Licence_number").patches.size)
            } finally {
                SplitWords.closeAll(plainSplit.fields)
            }
        } finally {
            fields.forEach { it.close() }
        }
    }

    private fun firstPixelValue(image: Image): Int {
        val px = ByteArray(3)
        image.mat.get(0, 0, px)
        return px[0].toInt() and 0xFF
    }
}
