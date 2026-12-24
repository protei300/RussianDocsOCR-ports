package net.russiandocs.docproc.pipeline

import java.time.LocalDate
import java.util.Locale

/** Parsed fields carried by a Russian visa MRZ (`parse_visa_mrz`). */
public data class VisaMrzFields(
    val documentType: String? = null,
    val surname: String? = null,
    val givenNames: String? = null,
    val surnameRu: String? = null,
    val givenNamesRu: String? = null,
    val passportNumber: String? = null,
    val nationality: String? = null,
    val birthDate: String? = null,
    val sex: String? = null,
    val invitationNumber: String? = null,
    val visaId: String? = null,
)

/** Result of [VisaMrz.validateVisaMrz]. */
public data class VisaMrzValidation(
    val ok: Boolean,
    val checks: Map<String, String>,
    val lines: Int,
    val error: String? = null,
    val nameRepaired: Boolean = false,
    val fields: VisaMrzFields? = null,
)

/** Agreement between one page field and its counterpart in the visa MRZ (`page_agreement`). */
public data class VisaPageAgreement(
    val agrees: Boolean,
    val reference: String,
    /** Check-digit key covering this value (`passport_number`, `birth_date`, `visa_id`), or null for sex. */
    val part: String?,
)

/**
 * Machine-readable zone of the Russian visa sticker (VISA-1 .. VISA-6). Port of `validation/visa_mrz.py`.
 *
 * Two lines of 44 characters, NOT the ICAO MRV-A layout:
 * - line 1: `V`, then `surname<<given<names` (42 chars), then a check digit over the name area.
 *   Names are the Russian spelling encoded via FMS order No. 279 ([MrzChecks.ZONE_LETTERS]).
 * - line 2: passport number (12) + digit, nationality (3), birth date DDMMYY + digit, sex,
 *   invitation number (9) + digit, visa ID (9) + digit.
 */
public object VisaMrz {

    private class Line2Field(val name: String, val start: Int, val end: Int, val digitPos: Int)

    private val LINE2_FIELDS = listOf(
        Line2Field("passport_number", 0, 12, 12),
        Line2Field("birth_date", 16, 22, 22),
        Line2Field("invitation_number", 24, 33, 33),
        Line2Field("visa_id", 34, 43, 43),
    )

    private const val NAME_START = 1
    private const val NAME_END = 43
    private const val NAME_DIGIT = 43

    private val ZONE_CHARS = Regex("[A-Z0-9<]{44}")
    private val SHORT_DATE = Regex("""([0-9]{2}\.[0-9]{2}\.)([0-9]{2})""")
    private val TRAILING_DIGITS = Regex("""[0-9]+$""")

    /** Zone characters -> Cyrillic. Inverse of [MrzChecks.ZONE_LETTERS] (one-to-one). */
    private val CYRILLIC: Map<Char, Char> = MrzChecks.ZONE_LETTERS.entries.associate { (cyr, zone) -> zone to cyr }

    /**
     * Whether the zone is a Russian visa's rather than an ICAO one.
     *
     * ICAO visas also start with `V`. They either continue with a filler (`V<`) or, with a subtype letter,
     * still have the birth date at positions 13-18 of line 2, where this layout has the nationality.
     */
    public fun isVisaZone(mrzText: String?): Boolean {
        val lines = MrzChecks.splitLines(mrzText)
        if (lines.isEmpty() || !lines[0].startsWith("V") || (lines[0].length > 1 && lines[0][1] == MrzChecks.FILLER)) {
            return false
        }
        return !(lines.size > 1 && lines[1].length == MrzChecks.LINE_LEN && lines[1][13] in '0'..'9')
    }

    private fun digitOk(payload: String, digit: String): Boolean {
        val expected = MrzChecks.checkDigit(payload)
        return expected != null && expected.toString() == digit
    }

    /** 0 and 1 are never in the order No. 279 table, so in the name area they can only be misread O and I. */
    private fun repairName(area: String): String = buildString(area.length) {
        for (ch in area) {
            append(
                when (ch) {
                    '0' -> 'O'
                    '1' -> 'I'
                    else -> ch
                },
            )
        }
    }

    private fun toCyrillic(text: String): String = buildString(text.length) {
        for (ch in text) {
            append(CYRILLIC[ch] ?: ch)
        }
    }

    /**
     * The name area and whether it had to be repaired to pass its check digit.
     * A repair is accepted only when the check digit proves it; otherwise the reading is returned untouched.
     */
    private fun nameArea(line1: String): Pair<String, Boolean> {
        val area = line1.substring(NAME_START, NAME_END)
        val digit = line1.substring(NAME_DIGIT, NAME_DIGIT + 1)
        if (!digitOk(area, digit)) {
            val repaired = repairName(area)
            if (repaired != area && digitOk(repaired, digit)) {
                return repaired to true
            }
        }
        return area to false
    }

    private fun stripFiller(text: String): String? =
        text.replace(MrzChecks.FILLER, ' ').trim().ifEmpty { null }

    /**
     * Verify the five check digits of the Russian visa MRZ.
     *
     * `checks` are about the zone AS READ: a name area that passes only after 0/1 -> O/I is still `failed`
     * there. `nameRepaired` tells that case apart, and `fields` then carries the repaired names.
     */
    public fun validateVisaMrz(mrzText: String?, today: LocalDate = LocalDate.now()): VisaMrzValidation {
        val lines = MrzChecks.splitLines(mrzText)
        if (lines.size != 2) {
            return VisaMrzValidation(ok = false, checks = emptyMap(), lines = lines.size, error = "expected 2 lines")
        }
        for ((idx, line) in lines.withIndex()) {
            if (!ZONE_CHARS.matches(line)) {
                return VisaMrzValidation(
                    ok = false,
                    checks = emptyMap(),
                    lines = lines.size,
                    error = "line ${idx + 1} malformed (len=${line.length})",
                )
            }
        }

        val line1 = lines[0]
        val line2 = lines[1]
        val checks = LinkedHashMap<String, String>()
        checks["name"] = if (digitOk(line1.substring(NAME_START, NAME_END), line1.substring(NAME_DIGIT, NAME_DIGIT + 1))) {
            "ok"
        } else {
            "failed"
        }
        for (f in LINE2_FIELDS) {
            val payload = line2.substring(f.start, f.end)
            val digit = line2.substring(f.digitPos, f.digitPos + 1)
            checks[f.name] = if (digitOk(payload, digit)) "ok" else "failed"
        }
        val (_, repaired) = nameArea(line1)
        val ok = checks.values.all { it == "ok" }
        return VisaMrzValidation(
            ok = ok,
            checks = checks,
            lines = lines.size,
            error = null,
            nameRepaired = repaired,
            fields = parseVisaMrz(mrzText, today),
        )
    }

    /**
     * Field values carried by the zone. Missing/malformed parts come back null.
     *
     * `surname`/`givenNames` are as the zone writes them; `surnameRu`/`givenNamesRu` are the same names
     * turned back into Cyrillic.
     */
    public fun parseVisaMrz(mrzText: String?, today: LocalDate = LocalDate.now()): VisaMrzFields {
        val lines = MrzChecks.splitLines(mrzText)
        var documentType: String? = null
        var surname: String? = null
        var givenNames: String? = null
        var surnameRu: String? = null
        var givenNamesRu: String? = null
        if (lines.isNotEmpty() && lines[0].length == MrzChecks.LINE_LEN) {
            val (area, _) = nameArea(lines[0])
            val sep = area.indexOf("<<")
            val rawSurname = if (sep >= 0) area.substring(0, sep) else area
            val rawGiven = if (sep >= 0) area.substring(sep + 2) else ""
            documentType = lines[0].substring(0, 1)
            surname = stripFiller(rawSurname)
            givenNames = stripFiller(rawGiven)
            surnameRu = surname?.let(::toCyrillic)
            givenNamesRu = givenNames?.let(::toCyrillic)
        }

        var passportNumber: String? = null
        var nationality: String? = null
        var birthDate: String? = null
        var sex: String? = null
        var invitationNumber: String? = null
        var visaId: String? = null
        if (lines.size > 1 && lines[1].length == MrzChecks.LINE_LEN) {
            val line2 = lines[1]
            val birth = line2.substring(16, 22)
            passportNumber = line2.substring(0, 12).replace(MrzChecks.FILLER.toString(), "").ifEmpty { null }
            nationality = line2.substring(13, 16).replace(MrzChecks.FILLER.toString(), "").ifEmpty { null }
            // DDMMYY here, YYMMDD in every ICAO zone.
            val yymmdd = birth.substring(4, 6) + birth.substring(2, 4) + birth.substring(0, 2)
            birthDate = MrzChecks.mrzDate(yymmdd, future = false, today = today)
            sex = line2[23].toString().takeIf { it == "M" || it == "F" }
            invitationNumber = line2.substring(24, 33).replace(MrzChecks.FILLER.toString(), "").ifEmpty { null }
            visaId = line2.substring(34, 43).replace(MrzChecks.FILLER.toString(), "").ifEmpty { null }
        }
        return VisaMrzFields(
            documentType = documentType,
            surname = surname,
            givenNames = givenNames,
            surnameRu = surnameRu,
            givenNamesRu = givenNamesRu,
            passportNumber = passportNumber,
            nationality = nationality,
            birthDate = birthDate,
            sex = sex,
            invitationNumber = invitationNumber,
            visaId = visaId,
        )
    }

    /**
     * A visa's stay date with the century written out; anything else unchanged.
     *
     * The «24» series of the blank prints `24.05.25`. `canonicalDate` refuses a two-digit year because it
     * cannot know the century, but a stay period on this sticker is always 20xx. The birth date is left alone.
     */
    public fun visaDate(field: String, text: String): String {
        if (field == "Stay_from" || field == "Stay_to") {
            val m = SHORT_DATE.matchEntire(text.trim())
            if (m != null) {
                return "${m.groupValues[1]}20${m.groupValues[2]}"
            }
        }
        return text
    }

    private fun alnum(text: String): String =
        text.uppercase(Locale.ROOT).filter { it in 'A'..'Z' || it in '0'..'9' }

    /** The number after the office's letters: `Д2П000000` -> `000000`. */
    private fun lastDigits(text: String): String {
        val stripped = text.filterNot { it.isWhitespace() || it == MrzChecks.FILLER }
        return TRAILING_DIGITS.find(stripped)?.value ?: ""
    }

    /**
     * Zone against page: `{page field: VisaPageAgreement(agrees, zone value, zone part)}`.
     * Only fields present on both sides.
     */
    public fun pageAgreement(
        fields: VisaMrzFields,
        ocr: Map<String, String>?,
    ): Map<String, VisaPageAgreement> {
        val out = LinkedHashMap<String, VisaPageAgreement>()

        fun page(name: String): String? = ocr?.get(name)?.trim()?.takeIf { it.isNotEmpty() }

        val number = fields.passportNumber
        page("Licence_number")?.let { text ->
            if (!number.isNullOrEmpty()) {
                out["Licence_number"] = VisaPageAgreement(alnum(text) == number, number, "passport_number")
            }
        }
        val birthDate = fields.birthDate
        page("Birth_date")?.let { text ->
            if (!birthDate.isNullOrEmpty()) {
                out["Birth_date"] = VisaPageAgreement(
                    Dates.canonicalDate("Birth_date", text) == birthDate,
                    birthDate,
                    "birth_date",
                )
            }
        }
        val visaId = fields.visaId
        val visaDigits = if (visaId != null) lastDigits(visaId) else ""
        page("Visa_number")?.let { text ->
            if (!visaId.isNullOrEmpty() && visaDigits.isNotEmpty()) {
                out["Visa_number"] = VisaPageAgreement(lastDigits(text) == visaDigits, visaId, "visa_id")
            }
        }
        val sex = fields.sex
        if (!sex.isNullOrEmpty()) {
            for (name in listOf("Sex_en", "Sex_ru")) {
                page(name)?.let { text ->
                    out[name] = VisaPageAgreement(
                        MrzChecks.SEX_TOKENS[text.uppercase(Locale.ROOT)] == sex,
                        sex,
                        null,
                    )
                }
            }
        }
        return out
    }

    /**
     * The zone against the printed fields. Same shape as [MrzChecks.crossCheck].
     *
     * `Last_name_en`/`First_name_en` are not compared: the zone holds the Russian spelling, so a correctly
     * read Latin name never matches it.
     */
    public fun crossCheckVisa(
        mrzText: String?,
        ocr: Map<String, String>?,
        today: LocalDate = LocalDate.now(),
    ): MrzChecks.CrossCheck {
        val agreement = pageAgreement(parseVisaMrz(mrzText, today), ocr)
        val checks = LinkedHashMap<String, String>(agreement.size)
        for ((name, item) in agreement) {
            checks[name] = if (item.agrees) "ok" else "mismatch"
        }
        val ok = if (checks.isNotEmpty()) checks.values.all { it == "ok" } else null
        return MrzChecks.CrossCheck(ok, checks)
    }
}
