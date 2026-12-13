package net.russiandocs.docproc.pipeline

import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.OcrReader
import net.russiandocs.docproc.tensors.NdArray
import org.opencv.core.CvType
import org.opencv.core.Mat
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Unit tests for dual-script OCR resolvers, STS quote/legal-form cleanup, STS split options, and
 * spread-doctype detection (`tests/test_mixed_script_ocr.py`, issue #30).
 */
class MixedScriptTests {

    @BeforeTest
    fun loadNatives() {
        NativeLibraries.load()
    }

    private class StubOcr(
        private val text: String = "",
        override val alphabet: List<String> = emptyList(),
        private val rawFn: ((Image) -> NdArray)? = null,
    ) : OcrReader {
        var calls: Int = 0
        var rawCalls: Int = 0

        override fun predict(word: Image): String {
            calls++
            return text
        }

        override fun predictRaw(word: Image): NdArray {
            rawCalls++
            val fn = rawFn ?: error("StubOcr: predictRaw called without rawFn")
            return fn(word)
        }

        override fun fixErrors(fieldType: String, text: String): String = text
    }

    private fun blankPatch(height: Int = 32, width: Int = 160): Image =
        Image.wrap(Mat.zeros(height, width, CvType.CV_8UC3))

    @Test
    fun romanTableCovers1To39() {
        assertEquals(39, MixedScript.ROMAN_1_39.size)
        assertEquals("I", MixedScript.ROMAN_1_39[0])
        assertEquals("IV", MixedScript.ROMAN_1_39[3])
        assertEquals("XIV", MixedScript.ROMAN_1_39[13])
        assertEquals("XXXIX", MixedScript.ROMAN_1_39.last())
    }

    @Test
    fun romanCtcViterbiDecodesCleanPaths() {
        val cases = listOf(
            "I" to intArrayOf(0, 1, 0, 0),
            "II" to intArrayOf(0, 1, 0, 1, 0),
            "III" to intArrayOf(1, 0, 1, 0, 1),
            "IV" to intArrayOf(0, 1, 1, 2, 2, 0),
            "XIV" to intArrayOf(0, 3, 1, 2, 0),
            "XXVIII" to intArrayOf(3, 0, 3, 2, 1, 0, 1, 0, 1),
            "XXXIX" to intArrayOf(3, 0, 3, 0, 3, 1, 3),
        )
        for ((expected, seq) in cases) {
            val probs = Array(seq.size) { t ->
                DoubleArray(4) { c -> if (c == seq[t]) 0.9997 else 1e-4 }
            }
            val lp4 = MixedScript.makeRegretLogp(probs)
            assertEquals(expected, MixedScript.romanCtcViterbi(lp4), expected)
        }
    }

    @Test
    fun cyr2CharBackwardViterbiHandlesDistinctAndRepeatedLetters() {
        val k = MixedScript.RUS_LETTERS.length
        for (expected in listOf("МЮ", "ТВ", "АА", "ВС", "ЯЯ")) {
            val i1 = MixedScript.RUS_LETTERS.indexOf(expected[0])
            val i2 = MixedScript.RUS_LETTERS.indexOf(expected[1])
            val probs = Array(6) { DoubleArray(k + 1) { 1e-4 } }
            probs[0][0] = 0.99
            probs[1][i1 + 1] = 0.99
            probs[2][0] = 0.99
            probs[3][i2 + 1] = 0.99
            probs[4][i2 + 1] = 0.99
            probs[5][0] = 0.99
            val lp = MixedScript.makeRegretLogp(probs)
            val lpB = DoubleArray(lp.size) { t -> lp[t][0] }
            val lpC = Array(lp.size) { t -> lp[t].copyOfRange(1, k + 1) }
            assertEquals(expected, MixedScript.ctcBest2CharSuffix(lpB, lpC, MixedScript.RUS_LETTERS), expected)
        }
    }

    @Test
    fun decodeBirthcertSeriesDecodesRomanAndCyrillicWithIAlias() {
        val cyrAlpha = (MixedScript.RUS_LETTERS + "-").map { it.toString() }
        val latAlpha = listOf("I", "V", "X", "1", "L", "|")
        val hyphenClass = cyrAlpha.indexOf("-") + 1
        val mClass = cyrAlpha.indexOf("М") + 1
        val yuClass = cyrAlpha.indexOf("Ю") + 1
        val cyrClasses = cyrAlpha.size + 1

        // 8 timesteps: [blank, blank, '-', blank, 'М', blank, 'Ю', blank]
        val cyrT = 8
        val cyrFlat = FloatArray(cyrT * cyrClasses) { 1e-4f }
        fun setCyr(t: Int, cls: Int, p: Float) {
            cyrFlat[t * cyrClasses + cls] = p
        }
        setCyr(0, 0, 0.99f)
        setCyr(1, 0, 0.99f)
        setCyr(2, hyphenClass, 0.95f)
        setCyr(3, 0, 0.99f)
        setCyr(4, mClass, 0.99f)
        setCyr(5, 0, 0.99f)
        setCyr(6, yuClass, 0.99f)
        setCyr(7, 0, 0.99f)
        val cyrRaw = NdArray.fromFloat32(cyrFlat, 1, cyrT, cyrClasses)

        // Latin left crop emits '1' (alias for 'I'), blank, 'L' (alias for 'I') -> "II"
        val latClasses = latAlpha.size + 1
        val oneClass = latAlpha.indexOf("1") + 1
        val lClass = latAlpha.indexOf("L") + 1
        val latT = 5
        val latFlat = FloatArray(latT * latClasses) { 1e-4f }
        fun setLat(t: Int, cls: Int, p: Float) {
            latFlat[t * latClasses + cls] = p
        }
        setLat(0, 0, 0.99f)
        setLat(1, oneClass, 0.99f)
        setLat(2, 0, 0.99f)
        setLat(3, lClass, 0.99f)
        setLat(4, 0, 0.99f)
        val latRaw = NdArray.fromFloat32(latFlat, 1, latT, latClasses)

        val cyr = StubOcr(alphabet = cyrAlpha, rawFn = { cyrRaw })
        val lat = StubOcr(alphabet = latAlpha, rawFn = { latRaw })

        blankPatch(32, 120).use { patch ->
            val (decoded, fired) = MixedScript.decodeBirthcertSeries(patch, cyr, lat, "П-МЮ")
            assertTrue(fired)
            assertEquals("II-МЮ", decoded)
            assertEquals(1, cyr.rawCalls)
            assertEquals(1, lat.rawCalls)
        }

        // Without hyphen peak >= minHyphenProb: degrades to fallback without calling Latin OCR
        val noHyphenFlat = FloatArray(cyrT * cyrClasses) { 1e-4f }
        for (t in 0 until cyrT) {
            noHyphenFlat[t * cyrClasses] = 0.99f
        }
        val cyrNoHyphen = StubOcr(alphabet = cyrAlpha, rawFn = { NdArray.fromFloat32(noHyphenFlat, 1, cyrT, cyrClasses) })
        val latUnused = StubOcr(alphabet = latAlpha, rawFn = { latRaw })
        blankPatch(32, 120).use { patch ->
            val (decoded, fired) = MixedScript.decodeBirthcertSeries(patch, cyrNoHyphen, latUnused, "FALLBACK")
            assertFalse(fired)
            assertEquals("FALLBACK", decoded)
            assertEquals(0, latUnused.rawCalls)
        }
    }

    @Test
    fun dropBirthcertNumSignRemovesSpuriousMiddleToken() {
        assertEquals(
            listOf("III-МЮ", "961147"),
            MixedScript.dropBirthcertNumSign(listOf("III-МЮ", "Х", "961147"), true),
        )
        assertEquals(
            listOf("IV-НА", "450437"),
            MixedScript.dropBirthcertNumSign(listOf("IV-НА", "9", "450437"), true),
        )
        assertEquals(
            listOf("II-МЮ", "715330"),
            MixedScript.dropBirthcertNumSign(listOf("II-МЮ", "№", "715330"), true),
        )
        assertEquals(
            listOf("II-МЮ", "715330"),
            MixedScript.dropBirthcertNumSign(listOf("II-МЮ", "", "715330"), true),
        )
        // Must not drop if series did not fire, middle is a multi-digit number, or length != 3
        assertEquals(
            listOf("0КВ", "М", "000000"),
            MixedScript.dropBirthcertNumSign(listOf("0КВ", "М", "000000"), false),
        )
        assertEquals(
            listOf("II-МЮ", "12", "715330"),
            MixedScript.dropBirthcertNumSign(listOf("II-МЮ", "12", "715330"), true),
        )
        assertEquals(
            listOf("II-МЮ", "715330"),
            MixedScript.dropBirthcertNumSign(listOf("II-МЮ", "715330"), true),
        )
    }

    @Test
    fun stsLastNameRuIsInNeededSplit() {
        val sts = OcrOptions.forDocType("STS_2019")
        assertTrue("Last_name_ru" in sts.neededSplit)
        assertFalse("Type_approval" in sts.neededSplit)
    }

    @Test
    fun stsBodyNumberFallbackSkipsValidVinsAndRecoversAbsent() {
        blankPatch(32, 160).use { patch ->
            val cyr = StubOcr(text = "ОТСУТСТВУЕТ")
            // Valid VIN -> zero Cyrillic OCR calls
            assertEquals(
                "WF0DXXGAJD1A00001",
                MixedScript.resolveStsBodyNumber("WF0DXXGAJD1A00001", listOf(patch), cyr),
            )
            assertEquals(0, cyr.calls)
            // Garbled ОТСУТСТВУЕТ read by Latin -> triggers Cyrillic & recovers
            assertEquals(
                "ОТСУТСТВУЕТ",
                MixedScript.resolveStsBodyNumber("0TCYTCTBYET", listOf(patch), cyr),
            )
            assertEquals(1, cyr.calls)
            // Triggered but Cyrillic does NOT read an absence word -> keep original Latin
            val cyrOther = StubOcr(text = "АБВГДЕЖЗ")
            assertEquals(
                "ABCDEFGH",
                MixedScript.resolveStsBodyNumber("ABCDEFGH", listOf(patch), cyrOther),
            )
            assertEquals(1, cyrOther.calls)
        }
    }

    @Test
    fun stsChassisNumberFallbackSkipsAbsentAndRecoversVin() {
        blankPatch(32, 160).use { patch ->
            val lat = StubOcr(text = "JTEBU29J005012345")
            // Normal Cyrillic ОТСУТСТВУЕТ -> zero Latin OCR calls
            assertEquals(
                "ОТСУТСТВУЕТ",
                MixedScript.resolveStsChassisNumber("ОТСУТСТВУЕТ", listOf(patch), lat),
            )
            assertEquals(0, lat.calls)
            // Garbled VIN read by Cyrillic -> triggers Latin & recovers
            assertEquals(
                "JTEBU29J005012345",
                MixedScript.resolveStsChassisNumber("ТЕВИ29005012345", listOf(patch), lat),
            )
            assertEquals(1, lat.calls)
        }
    }

    @Test
    fun stsTypeApprovalFixesTcAndEaesWithoutSplittingDots() {
        blankPatch(32, 240).use { patch ->
            val cyrNoop = StubOcr(text = "")
            // TC -> ТС with 0 extra OCR calls and dots intact
            assertEquals(
                "ТС RU E-JP.SA01.34108",
                MixedScript.resolveStsTypeApproval("TCRUE-JP.SA01.34108", listOf(patch), cyrNoop),
            )
            assertEquals(0, cyrNoop.calls)
            // Garbled ЕАЭС -> probes left 28% with OCRCyrillic
            val cyrEaes = StubOcr(text = "ЕАЭС")
            assertEquals(
                "ЕАЭС RU E-RU.MT02.00123",
                MixedScript.resolveStsTypeApproval("FACRUE-RU.MT02.00123", listOf(patch), cyrEaes),
            )
            assertEquals(1, cyrEaes.calls)
            // Fallback regex when Cyrillic crop is empty
            val cyrEmpty = StubOcr(text = "")
            assertEquals(
                "ЕАЭС RU E-RU.MT02.00123",
                MixedScript.resolveStsTypeApproval("EA3CRU E-RU.MT02.00123", listOf(patch), cyrEmpty),
            )
            assertEquals(1, cyrEmpty.calls)
            // Unrelated string untouched
            assertEquals(
                "UNKNOWN123",
                MixedScript.resolveStsTypeApproval("UNKNOWN123", listOf(patch), cyrNoop),
            )
            assertEquals(0, cyrNoop.calls)
        }
    }

    @Test
    fun absentPredicates() {
        assertTrue(MixedScript.looksLikeAbsentCyr("ОТСУТСТВУЕТ"))
        assertTrue(MixedScript.looksLikeAbsentCyr("ОТСУТСТВУЕГ"))
        assertFalse(MixedScript.looksLikeAbsentCyr("ХТА210990123456"))
        assertTrue(MixedScript.looksLikeAbsentLat("OTCYTCTBYET"))
        assertTrue(MixedScript.looksLikeAbsentLat("0TCYTCTBYET"))
        assertFalse(MixedScript.looksLikeAbsentLat("XTA210990123456"))
    }

    @Test
    fun cleanStsOcrFieldCases() {
        val cases = listOf(
            Triple("Last_name_ru", "ООО \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\""),
            Triple("Last_name_ru", "ПАО \"\"\"ЭНЕРГОСБЫТ\"\"\"\"\"\"\"", "ПАО \"ЭНЕРГОСБЫТ\""),
            Triple("Last_name_ru", "\"\"\"АО\"\"\"\"УРАЛСТРОЙ\"\"\"\"\"\"\"", "АО \"УРАЛСТРОЙ\""),
            Triple("Last_name_ru", "\"\"\"ООО\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\""),
            Triple("Last_name_ru", "О00 \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\""),
            Triple("Last_name_ru", "000 \"\"\"\"\"\"АВТОТРЕЙД\"\"\"\"\"\"\"", "ООО \"АВТОТРЕЙД\""),
            Triple("Last_name_ru", "О0О \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\""),
            Triple("Last_name_ru", "000 РОМАШКА", "ООО РОМАШКА"),
            Triple("Last_name_ru", "000 \"\"\"\"\"\"\"АЛЬФА\"\"\" \"\"\"ЛИЗИНГ\"\"\"\"\"\"\"", "ООО \"АЛЬФА ЛИЗИНГ\""),
            Triple(
                "Special_marks",
                "ЛИЗИНГОДАТЕЛЬ ООО \"\"\"\"\"\"\"ГАЗПРОМБАНК\"\"\" \"\"\"ЛИЗИНГ\"\"\"\"\"\"\" ДОГОВОР",
                "ЛИЗИНГОДАТЕЛЬ ООО \"ГАЗПРОМБАНК ЛИЗИНГ\" ДОГОВОР",
            ),
            Triple(
                "Special_marks",
                "СОБСТВЕННИК ТС 000 \"\"\"\"\"\"\"АЛЬФА-ЛИЗИНГ\"\"\"\"\"\" ЛИЗИНГОПОЛУЧАТЕЛЬ",
                "СОБСТВЕННИК ТС ООО \"АЛЬФА-ЛИЗИНГ\" ЛИЗИНГОПОЛУЧАТЕЛЬ",
            ),
            Triple("Special_marks", "ДОГОВОР 000 ОТ 01.01.2020", "ДОГОВОР 000 ОТ 01.01.2020"),
            Triple("Last_name_ru", "ГК \"А\" \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ГК \"А\" \"РОМАШКА\""),
            Triple("Issue_date", "\"\"\"28\"\"2019", "28 2019"),
            Triple("Issue_date", "05.03.2025", "05.03.2025"),
            Triple("Last_name_ru", "ИВАНОВ", "ИВАНОВ"),
            Triple("Last_name_en", "\"OOO\"\"ROMASHKA\"\"\"", "\"OOO\"ROMASHKA\""),
        )
        for ((field, src, expected) in cases) {
            assertEquals(expected, MixedScript.cleanStsOcrField(field, src), "$field: $src")
        }
    }

    @Test
    fun recognizerIsSpreadDocTypeMatchesBookletsOnly() {
        for (t in listOf(
            "INTPASSPORT_1997",
            "INTPASSPORT_2011",
            "INTPASSPORTADDR_ALL",
            "EXTPASSPORT_2003",
            "EXTPASSPORTBIO_2007",
            "intpassport_2011",
            "extpassport_2003",
        )) {
            assertTrue(Recognizer.isSpreadDocType(t), t)
        }
        for (t in listOf(
            null,
            "",
            "NONE",
            "DL_2011",
            "DLBACK_ALL",
            "STS_2019",
            "STSBACK_2019",
            "SNILS_1996",
            "BIRTHCERT_2018",
            "MIGRATIONCARD_ALL",
        )) {
            assertFalse(Recognizer.isSpreadDocType(t), t ?: "<null>")
        }
    }

    @Test
    fun ocrRunAppliesStsCleanupWithoutMutatingWords() {
        val sts = OcrOptions.forDocType("STSBACK_2019")
        val cyrWords = ArrayDeque(listOf("000", "\"\"\"РОМАШКА\"\"\""))
        val cyr = object : OcrReader {
            override val alphabet: List<String> = emptyList()
            override fun predict(word: Image): String = cyrWords.removeFirst()
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val lat = StubOcr(text = "TCRUE-JP.SA01.34108")
        val fLast = FieldWords("Last_name_ru", mutableListOf(blankPatch(), blankPatch()))
        val fTa = FieldWords("Type_approval", mutableListOf(blankPatch(32, 240)))
        try {
            val out = Ocr.run(listOf(fLast, fTa), "STSBACK", sts, cyr, lat)
            assertEquals(listOf("000", "\"\"\"РОМАШКА\"\"\""), out[0].words)
            assertEquals("ООО \"РОМАШКА\"", out[0].value)
            assertEquals(listOf("TCRUE-JP.SA01.34108"), out[1].words)
            assertEquals("ТС RU E-JP.SA01.34108", out[1].value)
        } finally {
            fLast.close()
            fTa.close()
        }
    }
}
