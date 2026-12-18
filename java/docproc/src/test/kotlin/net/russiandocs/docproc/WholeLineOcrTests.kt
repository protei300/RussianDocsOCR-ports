package net.russiandocs.docproc

import net.russiandocs.docproc.imaging.Crop
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.Field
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
    fun spaceCapableCyrillicBypassesWordsDetectorOnEligibleFields() {
        data class CaseResult(val detectorCalls: Int, val patchCount: Int, val isWholeLine: Boolean, val wordBoxesNull: Boolean)

        fun runCase(
            docType: String,
            fieldName: String,
            supportsSpace: Boolean,
            enFields: List<String> = emptyList(),
        ): CaseResult {
            var calls = 0
            val options = OcrOptions(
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
                    cyrillicSupportsSpace = supportsSpace,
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
        assertEquals(CaseResult(1, 2, false, false), runCase("SNILS", "Birth_place_ru", true))
        assertEquals(CaseResult(1, 2, false, false), runCase("BIRTHCERT", "Issue_date", true))
        assertEquals(CaseResult(0, 1, true, true), runCase("BIRTHCERT", "Issue_organization_ru", true))
        assertEquals(
            CaseResult(1, 2, false, false),
            runCase("STS", "Living_region_ru", true, enFields = listOf("Living_region_ru")),
        )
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
