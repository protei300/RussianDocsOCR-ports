package net.russiandocs.docproc.pipeline

import net.russiandocs.docproc.imaging.Crop
import net.russiandocs.docproc.imaging.Image
import net.russiandocs.docproc.modules.OcrReader
import net.russiandocs.docproc.tensors.Dtype
import net.russiandocs.docproc.tensors.NdArray
import net.russiandocs.docproc.tensors.PyNum
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Targeted dual-script OCR resolvers for fields that mix Latin and Cyrillic.
 *
 * Port of `document_processing/pipeline/mixed_script.py`:
 * 1. `BIRTHCERT` `Licence_number` (`<ROMAN>-<CYR2> [№] <6 digits>`): locates the hyphen peak in
 *    Cyrillic CTC probabilities, decodes the left prefix over Roman numerals I..XXXIX via Latin CTC
 *    Viterbi (with `I <- {I, 1, L, |}` aliases), and decodes the 2-letter Cyrillic suffix directly on
 *    the tail probabilities via 5-state backward CTC Viterbi.
 * 2. `STS` front and back fields: `Body_number` (Latin -> Cyrillic fallback for `ОТСУТСТВУЕТ`),
 *    `Chassis_number` (Cyrillic -> Latin fallback for alphanumeric VIN/frame numbers),
 *    `Type_approval` (fixes `ТС` and `ЕАЭС` prefixes without splitting dots), and post-join quote-run
 *    and `ООО` digit-zero cleanup (`cleanStsOcrField`).
 */
public object MixedScript {

    private fun intToRoman(n: Int): String {
        var rem = n
        val vals = arrayOf(
            100 to "C", 90 to "XC", 50 to "L", 40 to "XL",
            10 to "X", 9 to "IX", 5 to "V", 4 to "IV", 1 to "I",
        )
        val out = StringBuilder()
        for ((v, s) in vals) {
            while (rem >= v) {
                out.append(s)
                rem -= v
            }
        }
        return out.toString()
    }

    /** Statutory ZAGS birth-certificate series cover Roman numerals I..XXXIX. */
    public val ROMAN_1_39: List<String> = (1..39).map { intToRoman(it) }

    public const val RUS_LETTERS: String = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"

    private const val NEG_INF: Double = -1e30
    private const val EPS: Double = 1e-7

    private val ROMAN_EXT: Array<IntArray>
    private val ROMAN_SKIP: Array<BooleanArray>
    private val ROMAN_END1: IntArray
    private val ROMAN_END2: IntArray

    init {
        val mp = mapOf('I' to 1, 'V' to 2, 'X' to 3)
        val n = ROMAN_1_39.size
        ROMAN_EXT = Array(n) { IntArray(0) }
        ROMAN_SKIP = Array(n) { BooleanArray(0) }
        ROMAN_END1 = IntArray(n)
        ROMAN_END2 = IntArray(n)
        for (i in 0 until n) {
            val r = ROMAN_1_39[i]
            val ext = IntArray(2 * r.length + 1)
            for (k in r.indices) {
                ext[2 * k + 1] = mp.getValue(r[k])
            }
            val sk = BooleanArray(ext.size)
            for (s in 2 until ext.size) {
                if (ext[s] != 0 && ext[s] != ext[s - 2]) {
                    sk[s] = true
                }
            }
            ROMAN_EXT[i] = ext
            ROMAN_SKIP[i] = sk
            ROMAN_END1[i] = ext.size - 1
            ROMAN_END2[i] = ext.size - 2
        }
    }

    private fun argmaxDouble(values: DoubleArray): Int {
        var best = 0
        for (i in 1 until values.size) {
            if (values[i] > values[best]) {
                best = i
            }
        }
        return best
    }

    private fun toProbMatrix(arr: NdArray): Array<DoubleArray> {
        val shape = arr.shape
        val tCount: Int
        val cCount: Int
        when (shape.size) {
            3 -> {
                if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0) return emptyArray()
                tCount = shape[1]
                cCount = shape[2]
            }
            2 -> {
                if (shape[0] <= 0 || shape[1] <= 0) return emptyArray()
                tCount = shape[0]
                cCount = shape[1]
            }
            else -> return emptyArray()
        }
        return when (arr.dtype) {
            Dtype.FLOAT32 -> {
                val flat = arr.asFloat32()
                Array(tCount) { t ->
                    val base = t * cCount
                    DoubleArray(cCount) { c -> flat[base + c].toDouble() }
                }
            }
            Dtype.FLOAT64 -> {
                val flat = arr.asFloat64()
                Array(tCount) { t ->
                    val base = t * cCount
                    DoubleArray(cCount) { c -> flat[base + c] }
                }
            }
            else -> throw IllegalArgumentException("mixed_script: expected FLOAT32 or FLOAT64, got ${arr.dtype}")
        }
    }

    /**
     * Regret log-probabilities: `log(clip(probs, eps, 1.0))` minus the per-timestep maximum
     * across ALL classes (before any column slicing).
     */
    internal fun makeRegretLogp(probs: Array<DoubleArray>, eps: Double = EPS): Array<DoubleArray> {
        return Array(probs.size) { t ->
            val row = probs[t]
            val cCount = row.size
            val lp = DoubleArray(cCount)
            var rowMax = Double.NEGATIVE_INFINITY
            for (c in 0 until cCount) {
                val v = ln(row[c].coerceIn(eps, 1.0))
                lp[c] = v
                if (v > rowMax) {
                    rowMax = v
                }
            }
            for (c in 0 until cCount) {
                lp[c] -= rowMax
            }
            lp
        }
    }

    /** Best Roman numeral in I..XXXIX over `[T, 4]` regret log-probs `[blank, I, V, X]`. */
    internal fun romanCtcViterbi(logp4: Array<DoubleArray>): String {
        val tCount = logp4.size
        if (tCount == 0) {
            return ""
        }
        val n = ROMAN_1_39.size
        var bestIdx = 0
        var bestScore = Double.NEGATIVE_INFINITY
        for (i in 0 until n) {
            val ext = ROMAN_EXT[i]
            val skip = ROMAN_SKIP[i]
            val len = ext.size
            var prev = DoubleArray(len) { NEG_INF }
            var curr = DoubleArray(len)
            prev[0] = logp4[0][ext[0]]
            prev[1] = logp4[0][ext[1]]

            for (t in 1 until tCount) {
                val row = logp4[t]
                for (s in 0 until len) {
                    var b = if (s == 0) max(prev[0], NEG_INF) else max(prev[s], prev[s - 1])
                    if (s >= 2 && skip[s] && prev[s - 2] > b) {
                        b = prev[s - 2]
                    }
                    curr[s] = b + row[ext[s]]
                }
                val tmp = prev
                prev = curr
                curr = tmp
            }

            val sc = max(prev[ROMAN_END1[i]], prev[ROMAN_END2[i]])
            if (i == 0 || sc > bestScore) {
                bestScore = sc
                bestIdx = i
            }
        }
        return if (bestScore > NEG_INF / 2.0) ROMAN_1_39[bestIdx] else ""
    }

    /** Exact 5-state backward CTC Viterbi for the best 2-letter string over `[0..T)`. */
    internal fun ctcBest2CharSuffix(
        lpB: DoubleArray,
        lpC: Array<DoubleArray>,
        chars: String = RUS_LETTERS,
    ): String {
        val tCount = lpC.size
        if (tCount < 2 || lpB.size < tCount) {
            return ""
        }
        val kCount = lpC[0].size
        if (kCount == 0) {
            return ""
        }

        var b2 = NEG_INF
        var c2 = DoubleArray(kCount) { NEG_INF }
        var b1 = NEG_INF
        var b1C2 = -1
        var c1 = DoubleArray(kCount) { NEG_INF }
        var c1C2 = IntArray(kCount) { -1 }
        var b0 = NEG_INF
        var b0I1 = -1
        var b0I2 = -1

        for (t in tCount - 1 downTo 0) {
            val lb = lpB[t]
            val lc = lpC[t]
            if (t == tCount - 1) {
                b2 = lb
                c2 = lc.copyOf()
            } else {
                val nb2 = lb + b2
                val nc2 = DoubleArray(kCount) { k -> lc[k] + max(c2[k], b2) }

                val top1Idx = argmaxDouble(c2)
                val top1Val = c2[top1Idx]
                val nb1: Double
                val nb1C2: Int
                if (b1 >= top1Val) {
                    nb1 = lb + b1
                    nb1C2 = b1C2
                } else {
                    nb1 = lb + top1Val
                    nb1C2 = top1Idx
                }

                val old = c2[top1Idx]
                c2[top1Idx] = NEG_INF
                val top2Idx = argmaxDouble(c2)
                val top2Val = c2[top2Idx]
                c2[top1Idx] = old

                val nc1 = DoubleArray(kCount)
                val nc1C2 = IntArray(kCount)
                for (k in 0 until kCount) {
                    var bestV = c1[k]
                    var bestK = c1C2[k]
                    if (b1 > bestV) {
                        bestV = b1
                        bestK = b1C2
                    }
                    val altV = if (k == top1Idx) top2Val else top1Val
                    val altI = if (k == top1Idx) top2Idx else top1Idx
                    if (altV > bestV) {
                        bestV = altV
                        bestK = altI
                    }
                    nc1[k] = lc[k] + bestV
                    nc1C2[k] = bestK
                }

                val bestC1Idx = argmaxDouble(c1)
                val bestC1Val = c1[bestC1Idx]
                val nb0: Double
                val nb0I1: Int
                val nb0I2: Int
                if (b0 >= bestC1Val) {
                    nb0 = lb + b0
                    nb0I1 = b0I1
                    nb0I2 = b0I2
                } else {
                    nb0 = lb + bestC1Val
                    nb0I1 = bestC1Idx
                    nb0I2 = c1C2[bestC1Idx]
                }

                b2 = nb2
                c2 = nc2
                b1 = nb1
                b1C2 = nb1C2
                c1 = nc1
                c1C2 = nc1C2
                b0 = nb0
                b0I1 = nb0I1
                b0I2 = nb0I2
            }
        }

        val bestC1Now = argmaxDouble(c1)
        val score: Double
        val i1: Int
        val i2: Int
        if (b0 >= c1[bestC1Now]) {
            score = b0
            i1 = b0I1
            i2 = b0I2
        } else {
            score = c1[bestC1Now]
            i1 = bestC1Now
            i2 = c1C2[bestC1Now]
        }
        if (i1 >= 0 && i2 >= 0 && score > NEG_INF / 2.0) {
            return "${chars[i1]}${chars[i2]}"
        }
        return ""
    }

    /**
     * Decode a birth-certificate `<ROMAN>-<CYR2>` word patch.
     *
     * Returns `(decodedText, fired)`. When no hyphen peak >= [minHyphenProb] is present or either
     * half fails to decode, returns `(fallbackText, false)`.
     */
    public fun decodeBirthcertSeries(
        wordPatch: Image?,
        ocrCyr: OcrReader,
        ocrLat: OcrReader,
        fallbackText: String,
        pad: Double = 0.03,
        minHyphenProb: Double = 0.01,
    ): Pair<String, Boolean> {
        val cyrAlpha = ocrCyr.alphabet
        val latAlpha = ocrLat.alphabet
        val hyphenPos = cyrAlpha.indexOf("-")
        val latI = latAlpha.indexOf("I")
        val latV = latAlpha.indexOf("V")
        val latX = latAlpha.indexOf("X")
        if (hyphenPos < 0 || latI < 0 || latV < 0 || latX < 0) {
            return fallbackText to false
        }
        if (wordPatch == null || wordPatch.isEmpty || wordPatch.width < 8) {
            return fallbackText to false
        }

        val pc = toProbMatrix(ocrCyr.predictRaw(wordPatch))
        val tCount = pc.size
        if (tCount < 3) {
            return fallbackText to false
        }

        val hyphenIdx = hyphenPos + 1
        if (hyphenIdx >= pc[0].size) {
            return fallbackText to false
        }

        var maxHp = Double.NEGATIVE_INFINITY
        var tStar = 1
        for (t in 1 until tCount - 1) {
            val v = pc[t][hyphenIdx]
            if (v > maxHp) {
                maxHp = v
                tStar = t
            }
        }
        if (maxHp < minHyphenProb) {
            return fallbackText to false
        }

        val w = wordPatch.width
        val xStar = PyNum.roundHalfEvenToInt((tStar + 0.5) / tCount.toDouble() * w)
        val xL = max(2, min(w - 2, PyNum.roundHalfEvenToInt(xStar + pad * w)))
        val pl = Crop.clampedCrop(wordPatch, 0, 0, xL, wordPatch.height).use { cropL ->
            toProbMatrix(ocrLat.predictRaw(cropL))
        }
        if (pl.isEmpty()) {
            return fallbackText to false
        }

        val lpL = makeRegretLogp(pl)
        val iIndices = mutableListOf(latI + 1)
        for (alias in listOf("1", "L", "|")) {
            val pos = latAlpha.indexOf(alias)
            if (pos >= 0) {
                iIndices += pos + 1
            }
        }
        val vIdx = latV + 1
        val xIdx = latX + 1
        val lp4 = Array(lpL.size) { t ->
            val row = lpL[t]
            var maxI = row[iIndices[0]]
            for (k in 1 until iIndices.size) {
                val v = row[iIndices[k]]
                if (v > maxI) {
                    maxI = v
                }
            }
            doubleArrayOf(row[0], maxI, row[vIdx], row[xIdx])
        }
        val roman = romanCtcViterbi(lp4)
        if (roman.isEmpty()) {
            return fallbackText to false
        }

        val rusCharsBuilder = StringBuilder()
        val rusIdxList = mutableListOf<Int>()
        for (ch in RUS_LETTERS) {
            val pos = cyrAlpha.indexOf(ch.toString())
            if (pos >= 0) {
                rusCharsBuilder.append(ch)
                rusIdxList += pos + 1
            }
        }
        val rusChars = rusCharsBuilder.toString()
        val tailSlice = pc.copyOfRange(tStar + 1, tCount)
        val lpC = makeRegretLogp(tailSlice)
        val lpB = DoubleArray(lpC.size) { t -> lpC[t][0] }
        val lpRus = Array(lpC.size) { t ->
            val row = lpC[t]
            DoubleArray(rusIdxList.size) { k -> row[rusIdxList[k]] }
        }
        val cyr2 = ctcBest2CharSuffix(lpB, lpRus, rusChars)
        if (cyr2.isEmpty()) {
            return fallbackText to false
        }
        return "$roman-$cyr2" to true
    }

    private fun isAllDigits(s: String): Boolean = s.isNotEmpty() && s.all { it.isDigit() }

    /** Drop the middle `№` misread token when words are `[series, noise, 5+digits]`. */
    public fun dropBirthcertNumSign(words: List<String>, seriesFired: Boolean): List<String> {
        if (!seriesFired || words.size != 3) {
            return words
        }
        val mid = words[1].trim()
        val num = words[2].trim()
        if (isAllDigits(num) && num.length >= 5 && mid.length <= 2 && (!isAllDigits(mid) || mid.length == 1)) {
            return listOf(words[0], words[2])
        }
        return words
    }

    // ---------------------------------------------------------------------------
    // STS mixed-script helpers (Body_number, Chassis_number, Type_approval)
    // ---------------------------------------------------------------------------

    private val WHITESPACE = Regex("""\s+""")
    private val ABSENT_CYR_EXACT = setOf("НЕТ", "Б/Н", "БН", "НЕ УСТАНОВЛЕНО", "НЕ УСТАНОВЛЕН")
    private val TA_TC_RE = Regex("""^TC\s*RU\s*([CE]-.+)$""")
    private val TA_GEN_RE = Regex("""^([A-Z0-9]{2,5})\s*RU\s*([CE]-.+)$""")
    private val TA_NON_CYR = Regex("""[^А-ЯЁ]""")
    private val TA_EAES_PREFIX = Regex("""^EA[3E9B8S]C$""")

    internal fun levenshtein(a: String, b: String): Int {
        if (a == b) return 0
        if (a.isEmpty()) return b.length
        if (b.isEmpty()) return a.length
        var prev = IntArray(b.length + 1) { it }
        var cur = IntArray(b.length + 1)
        for (i in 1..a.length) {
            cur[0] = i
            val ca = a[i - 1]
            for (j in 1..b.length) {
                val cost = if (ca == b[j - 1]) 0 else 1
                cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            val tmp = prev
            prev = cur
            cur = tmp
        }
        return prev[b.length]
    }

    /** True if Cyrillic OCR reads an STS absence marker (`ОТСУТСТВУЕТ`, etc.). */
    public fun looksLikeAbsentCyr(text: String?): Boolean {
        val t = WHITESPACE.replace((text ?: "").uppercase(), " ").trim()
        if (t.isEmpty()) {
            return false
        }
        if ("ОТСУТСТВ" in t || t in ABSENT_CYR_EXACT) {
            return true
        }
        if (t.length >= 8 && levenshtein(t, "ОТСУТСТВУЕТ") <= 3) {
            return true
        }
        return false
    }

    /** Trigger on Latin-routed `Body_number` to check whether it is Cyrillic `ОТСУТСТВУЕТ`. */
    public fun looksLikeAbsentLat(text: String?): Boolean {
        val t = WHITESPACE.replace((text ?: "").uppercase(), "")
        if (t.length < 6) {
            return false
        }
        val tNo0 = t.replace('0', 'O')
        return tNo0.none { it.isDigit() }
    }

    /** Fallback to `OCRCyrillic` only when Latin `Body_number` has no digits. */
    public fun resolveStsBodyNumber(latText: String, patches: List<Image>, ocrCyr: OcrReader): String {
        if (patches.isEmpty() || !looksLikeAbsentLat(latText)) {
            return latText
        }
        val cyrText = patches
            .map { p -> ocrCyr.fixErrors("Body_number", ocrCyr.predict(p)) }
            .filter { it.isNotEmpty() }
            .joinToString(" ")
            .trim()
        return if (looksLikeAbsentCyr(cyrText)) cyrText else latText
    }

    /** Fallback to `OCRLatin` when Cyrillic `Chassis_number` is not an absence word. */
    public fun resolveStsChassisNumber(cyrText: String, patches: List<Image>, ocrLat: OcrReader): String {
        val t = cyrText.trim()
        if (patches.isEmpty() || t.isEmpty() || looksLikeAbsentCyr(t)) {
            return cyrText
        }
        val hasDigit = t.any { it.isDigit() }
        if (!hasDigit && t.length < 6) {
            return cyrText
        }
        val latText = patches
            .map { p -> ocrLat.fixErrors("Chassis_number", ocrLat.predict(p)) }
            .filter { it.isNotEmpty() }
            .joinToString(" ")
            .trim()
        return if (latText.any { it.isDigit() }) latText else cyrText
    }

    /** Fix the Cyrillic `ТС` / `ЕАЭС` prefix on unsplit Latin `Type_approval`. */
    public fun resolveStsTypeApproval(latText: String, patches: List<Image>, ocrCyr: OcrReader): String {
        val t = latText.trim()
        if (t.isEmpty()) {
            return latText
        }
        val mTc = TA_TC_RE.matchEntire(t)
        if (mTc != null) {
            return "ТС RU ${mTc.groupValues[1]}"
        }
        val mGen = TA_GEN_RE.matchEntire(t)
        if (mGen == null || patches.isEmpty()) {
            return latText
        }
        val prefixLat = mGen.groupValues[1]
        val body = mGen.groupValues[2]
        val p0 = patches[0]
        if (p0.isEmpty || p0.width < 16) {
            return latText
        }
        val leftW = max(8, PyNum.roundHalfEvenToInt(0.28 * p0.width))
        val rawCyr = Crop.clampedCrop(p0, 0, 0, leftW, p0.height).use { left ->
            ocrCyr.predict(left)
        }
        val cyrLeft = TA_NON_CYR.replace(rawCyr.uppercase(), "")
        if (cyrLeft.isNotEmpty()) {
            if ("ЕАЭС" in cyrLeft || (cyrLeft.length >= 3 && levenshtein(cyrLeft.take(4), "ЕАЭС") <= 1)) {
                return "ЕАЭС RU $body"
            }
            if (cyrLeft.startsWith("ТС")) {
                return "ТС RU $body"
            }
        }
        if (TA_EAES_PREFIX.matches(prefixLat)) {
            return "ЕАЭС RU $body"
        }
        return latText
    }

    // ---------------------------------------------------------------------------
    // STS CTC quote-run & legal-form cleanup (pure post-join string helper)
    // ---------------------------------------------------------------------------

    private val STS_DQUOTE_RUN = Regex("\"{2,}")
    private val STS_UNSPLIT_QUOTED = Regex("^\"{2,}([^\"\\s]+)\"+([^\"\\s]+)\"{2,}$")
    private val STS_END_DQUOTE_RUN = Regex("\"{2,}$")
    private val STS_START_DQUOTE_RUN = Regex("^\"{2,}")
    private val STS_OOO_TOKEN = Regex("(?<!\\S)[\u041E0]{3}(?!\\S)")
    private val STS_OOO_BEFORE_QUOTE = Regex("(?<!\\S)[\u041E0]{3}(?=\\s+\")")

    /**
     * Clean STS CTC quote-run oscillations and `ООО` digit-zero confusions.
     *
     * Scoped to STS documents only (must not run before BIRTHCERT ruler cleanup).
     */
    public fun cleanStsOcrField(fieldName: String, text: String): String {
        if (text.isEmpty()) {
            return text
        }

        if (fieldName == "Issue_date") {
            if ('"' in text) {
                return WHITESPACE.replace(text.replace('"', ' '), " ").trim()
            }
            return text
        }

        val trimmed = text.trim()
        if (trimmed.isEmpty()) {
            return text
        }
        val rawWords = trimmed.split(WHITESPACE)

        val cleaned = ArrayList<String>(rawWords.size)
        for (w in rawWords) {
            val m = STS_UNSPLIT_QUOTED.matchEntire(w)
            if (m != null) {
                cleaned += "${m.groupValues[1]} \"${m.groupValues[2]}\""
            } else {
                cleaned += STS_DQUOTE_RUN.replace(w, "\"")
            }
        }

        // Merge inner boundary when adjacent raw words BOTH carried facing quote runs
        // (multi-word quoted legal name split by WordsDetector).
        for (i in 0 until rawWords.size - 1) {
            if (STS_END_DQUOTE_RUN.containsMatchIn(rawWords[i]) &&
                STS_START_DQUOTE_RUN.containsMatchIn(rawWords[i + 1]) &&
                cleaned[i].endsWith('"') &&
                cleaned[i + 1].startsWith('"') &&
                cleaned[i].length > 1 &&
                cleaned[i + 1].length > 1
            ) {
                cleaned[i] = cleaned[i].substring(0, cleaned[i].length - 1)
                cleaned[i + 1] = cleaned[i + 1].substring(1)
            }
        }

        var out = cleaned.joinToString(" ")
        if (fieldName == "Last_name_ru") {
            out = STS_OOO_TOKEN.replace(out) { m ->
                if ('0' in m.value) "\u041E\u041E\u041E" else m.value
            }
        } else if (fieldName == "Special_marks") {
            out = STS_OOO_BEFORE_QUOTE.replace(out) { m ->
                if ('0' in m.value) "\u041E\u041E\u041E" else m.value
            }
        }
        return WHITESPACE.replace(out, " ").trim()
    }
}
