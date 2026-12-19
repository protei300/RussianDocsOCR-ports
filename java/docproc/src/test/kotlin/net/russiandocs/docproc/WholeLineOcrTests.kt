package net.russiandocs.docproc

import net.russiandocs.docproc.imaging.Crop
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.Field
import net.russiandocs.docproc.modules.OcrCorrections
import net.russiandocs.docproc.modules.OcrReader
import net.russiandocs.docproc.pipeline.FieldWords
import net.russiandocs.docproc.pipeline.Ocr
import net.russiandocs.docproc.pipeline.OcrOptions
import net.russiandocs.docproc.pipeline.SplitWords
import net.russiandocs.docproc.postprocess.Box
import net.russiandocs.docproc.postprocess.OcrProbs
import net.russiandocs.docproc.tensors.NdArray
import org.opencv.core.CvType
import org.opencv.core.Mat
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Tests for space-capable line-level Cyrillic OCR (models-v18, Python commit `9a7d74a9`):
 * - `OcrProbs` space emission (`allowSpace = true`) vs pre-argmax suppression (`allowSpace = false`),
 * - `SplitWords` bypassing `WordsDetector` on eligible pure-Cyrillic multi-word fields,
 * - `Ocr.run` passing `allowSpace` only for whole-line fields and collapsing whitespace on join.
 */
class WholeLineOcrTests {

    @BeforeTest
    fun loadNatives() {
        NativeLibraries.load()
    }

    private fun inkedLine(width: Int = 100, height: Int = 20): Image {
        val mat = Mat(height, width, CvType.CV_8UC3)
        val row = ByteArray(width * 3)
        for (x in 0 until width) {
            val v = if ((x / 5) % 2 == 0) 255.toByte() else 0.toByte()
            row[x * 3] = v
            row[x * 3 + 1] = v
            row[x * 3 + 2] = v
        }
        for (y in 0 until height) {
            mat.put(y, 0, row)
        }
        return Image.wrap(mat)
    }

    private fun box(x1: Double, y1: Double, x2: Double, y2: Double, conf: Double, label: String): Box = Box().also {
        it.x1 = x1; it.y1 = y1; it.x2 = x2; it.y2 = y2; it.conf = conf; it.label = label
    }

    @Test
    fun ocrProbsSpaceEmittedWhenAllowedAndSuppressedToBlankWhenOff() {
        // Alphabet: 1='А', 2='Б', 3=' '. Even though ' ' is not in allowedChars={"А", "Б"},
        // space is a separator, never a diacritic to substitute with a letter:
        //   allowSpace = true  -> "А Б"
        //   allowSpace = false -> space suppressed BEFORE argmax, so blank wins -> "АБ" (no stray letter).
        val post = OcrProbs(alphabet = "АБ ", allowedChars = setOf("А", "Б"), blankIndex = 0)
        assertTrue(post.supportsSpace)
        val probs = NdArray.fromFloat32(
            floatArrayOf(
                0.05f, 0.90f, 0.03f, 0.02f, // А
                0.30f, 0.05f, 0.05f, 0.60f, // space > blank > letters
                0.05f, 0.03f, 0.90f, 0.02f, // Б
            ),
            1, 3, 4,
        )
        assertEquals("А Б", post.decode(probs, allowSpace = true))
        assertEquals("АБ", post.decode(probs, allowSpace = false))
    }

    @Test
    fun ocrProbsDisallowedDiacriticFallbackAlsoRespectsAllowSpaceFalse() {
        // Alphabet: 1='А', 2='І' (disallowed), 3=' '.
        // Timestep 0: disallowed 'І' wins argmax; space is runner-up (0.35), 'А' is 0.10.
        // With allowSpace = false, fallback must NOT pick space — it must substitute 'А'.
        val post = OcrProbs(alphabet = "АІ ", allowedChars = setOf("А"), blankIndex = 0)
        val probs = NdArray.fromFloat32(
            floatArrayOf(
                0.05f, 0.10f, 0.50f, 0.35f,
            ),
            1, 1, 4,
        )
        assertEquals("А", post.decode(probs, allowSpace = false))
        // Without space in alphabet, supportsSpace is false and behavior is unchanged.
        val noSpace = OcrProbs(alphabet = "АІ", allowedChars = setOf("А"), blankIndex = 0)
        assertFalse(noSpace.supportsSpace)
    }

    @Test
    fun ocrProbsLatinSpaceMaskingAndDecoding() {
        // Real models-v19 Latin alphabet shape: 148 chars ending with ' ' (class index 148, 149 total classes).
        val latinAlphabet =
            "0123456789!\"#\$%&'()*+,-./:;<=>?@[\\]^_`{|}~" +
                "AÀÁÂÃĀĂÄÅǍĄBCĆČÇDĐĎEÈÉÊĒĖËĚĘFGĞĢHIıÌÍÎĪİÏǏĮJKĶLŁĹĽĻ" +
                "MNŃÑŇŅOÒÓÔÕŌÖŐǑPQRŔŘSŚŠȘŞTŤȚUÙÚÛŪÜŮŰǓŲVWXYÝZŹŻŽÆÞẞðØŒƏ "
        val allowedLatin = (('0'..'9') + ('A'..'Z') + listOf('-', '.', '/')).map { it.toString() }.toSet()
        val post = OcrProbs(alphabet = latinAlphabet, allowedChars = allowedLatin, blankIndex = 0)
        assertTrue(post.supportsSpace)
        val classes = post.alphabet.size + 1
        assertEquals(149, classes)
        val idxB = post.alphabet.indexOf("B") + 1
        val idx1 = post.alphabet.indexOf("1") + 1
        val idxM = post.alphabet.indexOf("M") + 1
        val idxSpace = post.alphabet.indexOf(" ") + 1
        assertEquals(148, idxSpace)

        // Timesteps: B, space, B, 1, space, M -> "B B1 M" with allowSpace=true, "BB1M" with allowSpace=false.
        val steps = 6
        val logits = FloatArray(steps * classes) { 0.001f }
        logits[0 * classes + idxB] = 0.90f
        logits[1 * classes + 0] = 0.30f
        logits[1 * classes + idxSpace] = 0.65f
        logits[2 * classes + idxB] = 0.90f
        logits[3 * classes + idx1] = 0.90f
        logits[4 * classes + 0] = 0.30f
        logits[4 * classes + idxSpace] = 0.65f
        logits[5 * classes + idxM] = 0.90f
        val probs = NdArray.fromFloat32(logits, 1, steps, classes)

        assertEquals("B B1 M", post.decode(probs, allowSpace = true))
        assertEquals("BB1M", post.decode(probs, allowSpace = false))
    }

    @Test
    fun checkDriverClassPreservesSpacesBetweenTokens() {
        assertEquals("B B1 M", OcrCorrections.checkDriverClass("B B1 M"))
        assertEquals("B B1 M", OcrCorrections.checkDriverClass("  B   B1\tM "))
        assertEquals("B B1 M", OcrCorrections.checkDriverClass("B! X B1 M."))
        assertEquals("B1", OcrCorrections.checkDriverClass("B1"))
        assertEquals("", OcrCorrections.checkDriverClass("   "))
        assertEquals("", OcrCorrections.checkDriverClass("XYZ"))
    }

    @Test
    fun intPassportOptionsRouteNumericFieldsToCyrillic() {
        val opts = OcrOptions.forDocType("INTPASSPORT_2011")
        assertEquals(listOf("MRZ"), opts.enFields)
        for (field in listOf("Issue_date", "Expiration_date", "Birth_date", "Issue_organisation_code", "Licence_number")) {
            assertTrue(field in opts.ruFields, "$field should be in ruFields")
            assertFalse(field in opts.enFields, "$field should not be in enFields")
        }
    }

    @Test
    fun spaceCapableCyrillicBypassesWordsDetectorOnEligibleFields() {
        data class CaseResult(val detectorCalls: Int, val patchCount: Int, val isWholeLine: Boolean, val wordBoxesNull: Boolean)

        fun runCase(
            docType: String,
            fieldName: String,
            cyrSupportsSpace: Boolean,
            latSupportsSpace: Boolean = false,
            optionsOverride: OcrOptions? = null,
            enFields: List<String> = emptyList(),
        ): CaseResult {
            var calls = 0
            val options = optionsOverride ?: OcrOptions(
                neededSplit = listOf(fieldName),
                enFields = enFields,
                ruFields = listOf(fieldName),
            )
            val line = inkedLine(width = 100, height = 20)
            val field = Field(box(0.0, 0.0, 100.0, 20.0, 0.9, fieldName), line)
            try {
                val split = SplitWords.run(
                    fields = listOf(field),
                    options = options,
                    docType = docType,
                    cyrillicSupportsSpace = cyrSupportsSpace,
                    latinSupportsSpace = latSupportsSpace,
                ) { img ->
                    calls++
                    val boxes = listOf(
                        box(0.0, 0.0, 45.0, 20.0, 0.9, "Word"),
                        box(55.0, 0.0, 100.0, 20.0, 0.8, "Word"),
                    )
                    val crops = listOf(
                        Crop.clampedCrop(img, 0, 0, 45, 20),
                        Crop.clampedCrop(img, 55, 0, 100, 20),
                    )
                    boxes to crops
                }
                try {
                    val fw = split.fields.single { it.label == fieldName }
                    return CaseResult(
                        detectorCalls = calls,
                        patchCount = fw.patches.size,
                        isWholeLine = fieldName in split.wholeLineFields,
                        wordBoxesNull = fw.wordBoxes == listOf(null),
                    )
                } finally {
                    SplitWords.closeAll(split.fields)
                }
            } finally {
                field.close()
            }
        }

        assertEquals(CaseResult(0, 1, true, true), runCase("INTPASSPORT", "Issue_organization_ru", true))
        assertEquals(CaseResult(1, 2, false, false), runCase("INTPASSPORT", "Issue_organization_ru", false))
        assertEquals(CaseResult(1, 2, false, false), runCase("INTPASSPORT", "Licence_number", true))
        // Wave 2.1: SNILS bypasses WordsDetector for all neededSplit fields when Cyrillic supports space.
        val snilsOpts = OcrOptions.forDocType("SNILS_1996")
        assertEquals(CaseResult(0, 1, true, true), runCase("SNILS", "Birth_place_ru", true, optionsOverride = snilsOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("SNILS", "Birth_date", true, optionsOverride = snilsOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("SNILS", "Licence_number", true, optionsOverride = snilsOpts))
        assertEquals(CaseResult(1, 2, false, false), runCase("SNILS", "Birth_place_ru", false, optionsOverride = snilsOpts))
        assertEquals(CaseResult(1, 2, false, false), runCase("BIRTHCERT", "Issue_date", true))
        assertEquals(CaseResult(0, 1, true, true), runCase("BIRTHCERT", "Issue_organization_ru", true))
        assertEquals(
            CaseResult(1, 2, false, false),
            runCase("STS", "Living_region_ru", true, enFields = listOf("Living_region_ru")),
        )

        // Wave 2.3: space-capable Latin bypasses WordsDetector on eligible pure-Latin multi-word fields.
        val dlOpts = OcrOptions.forDocType("DL_2020")
        assertEquals(CaseResult(0, 1, true, true), runCase("DL", "Driver_class", false, latSupportsSpace = true, optionsOverride = dlOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("DL", "Birth_place_en", false, latSupportsSpace = true, optionsOverride = dlOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("DL", "Living_region_en", false, latSupportsSpace = true, optionsOverride = dlOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("DL", "Middle_name_en", false, latSupportsSpace = true, optionsOverride = dlOpts))
        assertEquals(CaseResult(0, 1, true, true), runCase("DL", "Licence_number", false, latSupportsSpace = true, optionsOverride = dlOpts))
        assertEquals(CaseResult(1, 2, false, false), runCase("DL", "Driver_class", false, latSupportsSpace = false, optionsOverride = dlOpts))

        val extOpts = OcrOptions.forDocType("EXTPASSPORT_2003")
        assertEquals(CaseResult(0, 1, true, true), runCase("EXTPASSPORT", "Birth_place_en", false, latSupportsSpace = true, optionsOverride = extOpts))
        assertEquals(CaseResult(1, 2, false, false), runCase("EXTPASSPORT", "Licence_number", true, latSupportsSpace = true, optionsOverride = extOpts))

        val stsOpts = OcrOptions.forDocType("STS_2019")
        assertEquals(CaseResult(0, 1, true, true), runCase("STS", "Vehicle_make_en", false, latSupportsSpace = true, optionsOverride = stsOpts))
    }

    @Test
    fun ocrRunSnilsWholeLineRoutesAllFieldsToCyrillicWithAllowSpace() {
        val cyrCalls = mutableListOf<Pair<String, Boolean>>()
        var latCalls = 0
        val cyrOutputs = ArrayDeque(listOf("112-233-445 95", "31 ОКТЯБРЯ 1998", "Г. МОСКВА"))
        val cyr = object : OcrReader {
            override val alphabet: List<String> = listOf("А", " ")
            override fun predict(word: Image): String {
                cyrCalls += "single" to false
                return cyrOutputs.removeFirst()
            }
            override fun predict(word: Image, allowSpace: Boolean): String {
                cyrCalls += "whole" to allowSpace
                return cyrOutputs.removeFirst()
            }
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val lat = object : OcrReader {
            override val alphabet: List<String> = listOf("A", " ")
            override fun predict(word: Image): String { latCalls++; return "WRONG" }
            override fun predict(word: Image, allowSpace: Boolean): String { latCalls++; return "WRONG" }
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val options = OcrOptions.forDocType("SNILS_1996")
        val whole = SplitWords.wholeLineRuFields(options, "SNILS", cyrillicSupportsSpace = true)
        val fNum = FieldWords("Licence_number", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        val fDate = FieldWords("Birth_date", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        val fPlace = FieldWords("Birth_place_ru", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        try {
            val out = Ocr.run(
                fields = listOf(fNum, fDate, fPlace),
                docType = "SNILS",
                options = options,
                cyrillic = cyr,
                latin = lat,
                wholeLineFields = whole,
            )
            assertEquals(0, latCalls)
            assertEquals(listOf("whole" to true, "whole" to true, "whole" to true), cyrCalls)
            assertEquals("112-233-445 95", out[0].value)
            assertEquals("31 ОКТЯБРЯ 1998", out[1].value)
            assertEquals("Г. МОСКВА", out[2].value)
        } finally {
            fNum.close(); fDate.close(); fPlace.close()
        }
    }

    @Test
    fun ocrRunLatinWholeLinePassesAllowSpaceOnlyForWholeLineFields() {
        val latAllowSpaces = mutableListOf<Boolean>()
        val latOutputs = ArrayDeque(listOf("B  B1  M", "IVANOV", "99 12 345678"))
        val cyr = object : OcrReader {
            override val alphabet: List<String> = emptyList()
            override fun predict(word: Image): String = error("unused")
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val lat = object : OcrReader {
            override val alphabet: List<String> = listOf("A", " ")
            override fun predict(word: Image): String {
                latAllowSpaces += false
                return latOutputs.removeFirst()
            }
            override fun predict(word: Image, allowSpace: Boolean): String {
                latAllowSpaces += allowSpace
                return latOutputs.removeFirst()
            }
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String =
                if (fieldType == "Driver_class") OcrCorrections.checkDriverClass(text) else text
        }
        val options = OcrOptions.forDocType("DL_2020")
        val whole = SplitWords.wholeLineEnFields(options, "DL", latinSupportsSpace = true)
        val fClass = FieldWords("Driver_class", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        val fLast = FieldWords("Last_name_en", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        val fNum = FieldWords("Licence_number", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        try {
            val out = Ocr.run(
                fields = listOf(fClass, fLast, fNum),
                docType = "DL",
                options = options,
                cyrillic = cyr,
                latin = lat,
                wholeLineFields = whole,
            )
            assertEquals(listOf(true, false, true), latAllowSpaces)
            assertEquals("B B1 M", out[0].value)
            assertEquals("IVANOV", out[1].value)
            assertEquals("99 12 345678", out[2].value)
        } finally {
            fClass.close(); fLast.close(); fNum.close()
        }
    }

    @Test
    fun ocrRunPassesAllowSpaceOnlyForWholeLineFieldsAndCollapsesWhitespace() {
        val seenAllowSpace = mutableListOf<Boolean>()
        val outputs = ArrayDeque(listOf("УМВД   РОССИИ\t ПО  ТОМСКОЙ  ОБЛАСТИ ", "ИВАНОВ"))
        val cyr = object : OcrReader {
            override val alphabet: List<String> = listOf("А", " ")
            override fun predict(word: Image): String {
                seenAllowSpace += false
                return outputs.removeFirst()
            }
            override fun predict(word: Image, allowSpace: Boolean): String {
                seenAllowSpace += allowSpace
                return outputs.removeFirst()
            }
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val lat = object : OcrReader {
            override val alphabet: List<String> = emptyList()
            override fun predict(word: Image): String = ""
            override fun predictRaw(word: Image): NdArray = error("unused")
            override fun fixErrors(fieldType: String, text: String): String = text
        }
        val options = OcrOptions.forDocType("INTPASSPORT_2011")
        val fOrg = FieldWords("Issue_organization_ru", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        val fLast = FieldWords("Last_name_ru", mutableListOf(inkedLine()), mutableListOf(null), mutableListOf(1))
        try {
            val out = Ocr.run(
                fields = listOf(fOrg, fLast),
                docType = "INTPASSPORT",
                options = options,
                cyrillic = cyr,
                latin = lat,
                wholeLineFields = setOf("Issue_organization_ru"),
            )
            assertEquals(listOf(true, false), seenAllowSpace)
            assertEquals("УМВД РОССИИ ПО ТОМСКОЙ ОБЛАСТИ", out[0].value)
            assertEquals("ИВАНОВ", out[1].value)
            assertNull(fOrg.wordBoxes.single())
        } finally {
            fOrg.close()
            fLast.close()
        }
    }
}
