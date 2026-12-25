package net.russiandocs.docproc

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import net.russiandocs.docproc.pipeline.Dates
import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldChecks.MISMATCH
import net.russiandocs.docproc.pipeline.FieldChecks.UNCHECKED
import net.russiandocs.docproc.pipeline.FieldChecks.VERIFIED
import net.russiandocs.docproc.pipeline.MrzChecks
import net.russiandocs.docproc.pipeline.OcrOptions
import net.russiandocs.docproc.pipeline.VisaMrz
import net.russiandocs.docproc.pipeline.VisaMrzFields
import net.russiandocs.docproc.viewmodel.Builder
import net.russiandocs.docproc.viewmodel.Input
import net.russiandocs.docproc.viewmodel.Labels
import java.time.LocalDate
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Tests for Russian visa sticker (`VISARUS_ALL`) support and MRZ validation (`VISA-1` .. `VISA-6`),
 * matching Python `tests/test_visarus_support.py` and `tests/test_visa_mrz.py`.
 */
class VisaSupportTests {

    private val today = LocalDate.of(2026, 12, 1)

    private fun zone(
        name: String = "OBRAZEC<<IM8",
        passport: String = "E00000000",
        nationality: String = "CHN",
        birth: String = "010190",
        sex: String = "M",
        invitation: String = "",
        visaId: String = "D2P000000",
    ): String {
        val area = name.padEnd(42, '<')
        val number = passport.padEnd(12, '<')
        val invited = invitation.padEnd(9, '<')
        fun d(s: String): String = MrzChecks.checkDigit(s).toString()
        return "V$area${d(area)}\n" +
            "$number${d(number)}$nationality$birth${d(birth)}$sex$invited${d(invited)}$visaId${d(visaId)}"
    }

    private val visa = zone()

    private val page = mapOf(
        "MRZ" to visa,
        "Visa_number" to "Д2П000000",
        "Licence_number" to "E00000000",
        "Citizenship" to "КИТАЙ",
        "Last_name_en" to "OBRAZETS",
        "First_name_en" to "IMIA",
        "Birth_date" to "01.01.1990",
        "Sex_en" to "МУЖ",
        "Stay_from" to "24.05.2025",
        "Stay_to" to "24.12.2025",
    )

    @Test
    fun makeOptionsRoutesVisarusAll() {
        val opts = OcrOptions.forDocType("VISARUS_ALL")
        assertEquals(opts, OcrOptions.forDocType("visarus_all"))
        assertEquals(opts, OcrOptions.forDocType("VISARUS"))
        assertTrue("Visa_number" in opts.ruFields)
        assertFalse("Visa_number" in opts.neededSplit)
        assertTrue("Licence_number" in opts.enFields)
        assertFalse("Licence_number" in opts.neededSplit)
        assertTrue("MRZ" in opts.enFields)
        assertFalse("MRZ" in opts.neededSplit)
        assertEquals(listOf("Stay_from", "Stay_to"), opts.extraDates)
        assertTrue("Inviting_party" in opts.neededSplit)
        assertTrue("Visit_purpose" in opts.neededSplit)
        assertTrue("Citizenship" in opts.neededSplit)
        assertTrue("Invitation_number" in opts.enFields)
        assertFalse("Invitation_number" in opts.neededSplit)
        assertFalse(opts.needsLicenceRotation)
        assertFalse(opts.hasAddress)

        // Negative control: unrelated doc types must not land in VISARUS options.
        for (other in listOf("INTPASSPORT_2011", "EXTPASSPORTBIO_2007", "MIGRATIONCARD_ALL", "INN_2017", "NONE")) {
            assertTrue(OcrOptions.forDocType(other) != opts, other)
        }
    }

    @Test
    fun visarusViewmodelLabelsScriptsAndOrder() {
        assertEquals("Visa ID", Labels.fieldDisplay("Visa_number"))
        assertEquals("Entry from", Labels.fieldDisplay("Stay_from"))
        assertEquals("Stay until", Labels.fieldDisplay("Stay_to"))
        assertEquals("Citizenship", Labels.fieldDisplay("Citizenship"))
        assertEquals("Purpose of entry", Labels.fieldDisplay("Visit_purpose"))
        assertEquals("Invited by", Labels.fieldDisplay("Inviting_party"))
        assertEquals("Invitation number", Labels.fieldDisplay("Invitation_number"))

        assertEquals("num", Labels.fieldScript("Visa_number"))
        assertEquals("num", Labels.fieldScript("Stay_from"))
        assertEquals("num", Labels.fieldScript("Stay_to"))
        assertEquals("num", Labels.fieldScript("Invitation_number"))
        assertEquals("ru", Labels.fieldScript("Citizenship"))
        assertEquals("ru", Labels.fieldScript("Visit_purpose"))
        assertEquals("ru", Labels.fieldScript("Inviting_party"))

        val ordered = Labels.orderFields(
            "VISARUS_ALL",
            listOf("MRZ", "Stay_to", "Visa_number", "Last_name_ru", "Stay_from", "Licence_number"),
        )
        assertEquals(
            listOf("Last_name_ru", "Licence_number", "Visa_number", "Stay_from", "Stay_to", "MRZ"),
            ordered,
        )
    }

    @Test
    fun layoutIsPinnedByALiteralZone() {
        val literal = "VOBRAZEC<<IM8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<1\n" +
            "E00000000<<<8CHN0101907M<<<<<<<<<0D2P0000002"
        assertEquals(literal, visa)
        val result = VisaMrz.validateVisaMrz(literal, today)
        assertTrue(result.ok)
        assertEquals(
            mapOf(
                "name" to "ok",
                "passport_number" to "ok",
                "birth_date" to "ok",
                "invitation_number" to "ok",
                "visa_id" to "ok",
            ),
            result.checks,
        )
    }

    @Test
    fun parseFieldsMatchesReference() {
        val fields = VisaMrz.parseVisaMrz(zone(invitation = "2F0000001", sex = "F"), today)
        assertEquals(
            VisaMrzFields(
                documentType = "V",
                surname = "OBRAZEC",
                givenNames = "IM8",
                surnameRu = "ОБРАЗЕЦ",
                givenNamesRu = "ИМЯ",
                passportNumber = "E00000000",
                nationality = "CHN",
                birthDate = "01.01.1990",
                sex = "F",
                invitationNumber = "2F0000001",
                visaId = "D2P000000",
            ),
            fields,
        )
    }

    @Test
    fun birthDateIsDayFirst() {
        assertEquals("31.07.1985", VisaMrz.parseVisaMrz(zone(birth = "310785"), today).birthDate)
        assertNull(VisaMrz.parseVisaMrz(zone(birth = "850731"), today).birthDate)
    }

    @Test
    fun namesComeBackInCyrillic() {
        val fields = VisaMrz.parseVisaMrz(zone(name = "47KIN9<<6L9VIRA<73ENOVNA"), today)
        assertEquals("ШЮКИНЬ", fields.surnameRu)
        assertEquals("ЭЛЬВИРА ЮЧЕНОВНА", fields.givenNamesRu)
    }

    @Test
    fun oneWrongCharacterFailsItsOwnDigitOnly() {
        val cases = listOf(
            Triple(0, 2, "name"),
            Triple(1, 1, "passport_number"),
            Triple(1, 16, "birth_date"),
            Triple(1, 24, "invitation_number"),
            Triple(1, 40, "visa_id"),
        )
        for ((lineIdx, pos, part) in cases) {
            val lines = visa.split('\n').toMutableList()
            val old = lines[lineIdx][pos]
            val replacement = if (old != '7') '7' else '8'
            lines[lineIdx] = lines[lineIdx].substring(0, pos) + replacement + lines[lineIdx].substring(pos + 1)
            val result = VisaMrz.validateVisaMrz(lines.joinToString("\n"), today)
            assertFalse(result.ok, part)
            assertEquals(listOf(part), result.checks.filterValues { it == "failed" }.keys.toList(), part)
        }
    }

    @Test
    fun nameMisreadAsDigitsIsRepairedOnlyWhenCheckDigitProvesIt() {
        val misread = visa.replace("OBRAZEC<<IM8", "0BRAZEC<<1M8")
        val repaired = VisaMrz.validateVisaMrz(misread, today)
        assertEquals("failed", repaired.checks["name"])
        assertFalse(repaired.ok)
        assertTrue(repaired.nameRepaired)
        assertEquals("OBRAZEC", repaired.fields?.surname)
        assertEquals("IM8", repaired.fields?.givenNames)
        assertEquals("ОБРАЗЕЦ", repaired.fields?.surnameRu)
        assertEquals("ИМЯ", repaired.fields?.givenNamesRu)

        val hopeless = visa.replace("OBRAZEC<<IM8", "0BRAZEK<<1M8")
        val unrepaired = VisaMrz.validateVisaMrz(hopeless, today)
        assertFalse(unrepaired.nameRepaired)
        assertEquals("0BRAZEK", unrepaired.fields?.surname)
    }

    @Test
    fun malformedZoneIsAFinding() {
        val cases = listOf(
            visa.dropLast(1) to "line 2 malformed (len=43)",
            visa.drop(1) to "line 1 malformed (len=43)",
            visa.lines()[0] to "expected 2 lines",
            "" to "expected 2 lines",
        )
        for ((text, expectedError) in cases) {
            val res = VisaMrz.validateVisaMrz(text, today)
            assertFalse(res.ok, expectedError)
            assertEquals(expectedError, res.error)
        }
    }

    @Test
    fun onlyRussianLayoutIsTakenForAVisa() {
        assertTrue(VisaMrz.isVisaZone(visa))
        assertTrue(VisaMrz.isVisaZone(zone(name = "NUSA<<IM8")))
        val icao2 = "L000000000UTO9001011M3001011<<<<<<<<<<<<<<<<"
        assertFalse(VisaMrz.isVisaZone("V<UTOSPECIMEN<<ANNA".padEnd(44, '<') + "\n" + icao2))
        assertFalse(VisaMrz.isVisaZone("VNUTOSPECIMEN<<ANNA".padEnd(44, '<') + "\n" + icao2))
        assertFalse(VisaMrz.isVisaZone("P<RUSROGOVA<<IRINA".padEnd(44, '<')))
        assertFalse(VisaMrz.isVisaZone(""))
    }

    @Test
    fun crossCheckComparesWhatBothSidesCarry() {
        val okRes = VisaMrz.crossCheckVisa(visa, page, today)
        assertEquals(true, okRes.ok)
        assertEquals(
            mapOf("Licence_number" to "ok", "Birth_date" to "ok", "Visa_number" to "ok", "Sex_en" to "ok"),
            okRes.checks,
        )

        val mismatchRes = VisaMrz.crossCheckVisa(
            visa,
            (page - "Birth_date") + ("Visa_number" to "Д2П000001"),
            today,
        )
        assertEquals(false, mismatchRes.ok)
        assertEquals(
            mapOf("Licence_number" to "ok", "Visa_number" to "mismatch", "Sex_en" to "ok"),
            mismatchRes.checks,
        )

        val emptyRes = VisaMrz.crossCheckVisa(visa, mapOf("MRZ" to visa), today)
        assertNull(emptyRes.ok)
        assertEquals(emptyMap(), emptyRes.checks)
    }

    @Test
    fun officeLettersDoNotHaveToMatch() {
        val z = zone(visaId = "CAN000123")
        assertEquals(true, VisaMrz.crossCheckVisa(z, mapOf("Visa_number" to "ГНЧ 000123"), today).ok)
    }

    @Test
    fun mrzValidateDispatchesToVisaLayout() {
        val res = MrzChecks.validate(page, today)
        val visaRes = assertIs<MrzChecks.ValidateResult.Visa>(res)
        assertTrue(visaRes.mrzChecksum.ok)
        assertEquals("D2P000000", visaRes.mrzChecksum.fields?.visaId)
        assertEquals(true, visaRes.mrzVsVisual.ok)

        // Negative control: ICAO passport dispatches to Icao, not Visa.
        val extMrz = "P<RUSROGOVA<<IRINA<<<<<<<<<<<<<<<<<<<<<<<<<<\n7648201572RUS8803148F3105205<<<<<<<<<<<<<<04"
        val icaoRes = MrzChecks.validate(mapOf("MRZ" to extMrz, "Licence_number" to "76 4820157"), today)
        val icao = assertIs<MrzChecks.ValidateResult.Icao>(icaoRes)
        assertTrue(icao.mrzChecksum.ok)
        assertEquals(true, icao.mrzVsVisual.ok)
    }

    @Test
    fun fieldVerdictsAndFailedDigitExclusion() {
        assertEquals("VISARUS", FieldChecks.family("VISARUS_ALL"))
        val statuses = FieldChecks.fieldChecks(page, "VISARUS_ALL", today).mapValues { it.value.status }
        assertEquals(
            mapOf(
                "MRZ" to UNCHECKED,
                "Visa_number" to VERIFIED,
                "Licence_number" to VERIFIED,
                "Citizenship" to UNCHECKED,
                "Last_name_en" to UNCHECKED,
                "First_name_en" to UNCHECKED,
                "Birth_date" to VERIFIED,
                "Sex_en" to VERIFIED,
                "Stay_from" to UNCHECKED,
                "Stay_to" to UNCHECKED,
            ),
            statuses,
        )

        val broken = visa.replace("D2P0000002", "D2P0000012")
        val verdicts = FieldChecks.fieldChecks(page + ("MRZ" to broken), "VISARUS_ALL", today)
        assertEquals(MISMATCH, verdicts.getValue("MRZ").status)
        assertEquals(UNCHECKED, verdicts.getValue("Visa_number").status)
        assertEquals(VERIFIED, verdicts.getValue("Licence_number").status)
    }

    @Test
    fun repairedNameIsNotedNotRefutedAndDoesNotExcuseOtherErrors() {
        val misread = visa.replace("OBRAZEC<<IM8", "0BRAZEC<<1M8")
        val zone = FieldChecks.fieldChecks(page + ("MRZ" to misread), "VISARUS_ALL", today).getValue("MRZ")
        assertEquals(UNCHECKED, zone.status)
        assertEquals(1, zone.checks.size)
        assertEquals("VISA-1", zone.checks[0].id)
        assertEquals("refuting", zone.checks[0].kind)
        assertEquals("ok", zone.checks[0].result)
        assertEquals(listOf("VISA-1"), zone.notes.map { it.id })
        assertEquals(
            "name area read with 0/1 for O/I; its check digit holds after the replacement",
            zone.notes[0].text,
        )
        // Raw validation still reports the zone as failed.
        assertFalse(VisaMrz.validateVisaMrz(misread, today).ok)
        assertTrue(FieldChecks.fieldChecks(page, "VISARUS_ALL", today).getValue("MRZ").notes.isEmpty())

        for (bad in listOf(
            visa.replace("OBRAZEC<<IM8", "0BRAZEK<<1M8"),
            misread.replace("D2P0000002", "D2P0000012"),
        )) {
            val entry = FieldChecks.fieldChecks(page + ("MRZ" to bad), "VISARUS_ALL", today).getValue("MRZ")
            assertEquals(MISMATCH, entry.status)
            assertTrue(entry.notes.isEmpty())
        }
    }

    @Test
    fun twoDigitYearsOfSeries24AndCyrillicSex() {
        val ocr = mapOf(
            "MRZ" to visa,
            "Visa_number" to "Д2П000000",
            "Licence_number" to "E00000000",
            "Birth_date" to "01.01.1990",
            "Sex_ru" to "МУЖ",
            "Stay_from" to "21.08.25",
            "Stay_to" to "20.08.28",
        )
        val verdicts = FieldChecks.fieldChecks(ocr, "VISARUS_ALL", LocalDate.of(2026, 12, 23))
        assertEquals(VERIFIED, verdicts.getValue("Visa_number").status)
        assertEquals(VERIFIED, verdicts.getValue("Licence_number").status)
        assertEquals(VERIFIED, verdicts.getValue("Birth_date").status)
        assertEquals(VERIFIED, verdicts.getValue("Sex_ru").status)
        assertEquals(UNCHECKED, verdicts.getValue("Stay_from").status)
        assertEquals(UNCHECKED, verdicts.getValue("Stay_to").status)

        val badStay = FieldChecks.fieldChecks(
            ocr + mapOf("Stay_from" to "21.08.28", "Stay_to" to "20.08.25"),
            "VISARUS_ALL",
            LocalDate.of(2026, 12, 23),
        )
        assertEquals(MISMATCH, badStay.getValue("Stay_from").status)
        assertEquals(MISMATCH, badStay.getValue("Stay_to").status)
        assertEquals("VISA-6", badStay.getValue("Stay_to").checks.last().id)

        // Negative control: MIGRATIONCARD keeps refusing a two-digit year.
        val card = FieldChecks.fieldChecks(mapOf("Stay_from" to "24.05.25"), "MIGRATIONCARD_ALL", today)
        assertEquals(MISMATCH, card.getValue("Stay_from").status)
    }

    @Test
    fun synth01VisarusConformanceChecksAndViewModelParity() {
        // Synthetic VISARUS_ALL-synth_01_VISARUS_ALL join stage values (no PII, synthetic specimen).
        val ocr = linkedMapOf(
            "Issue_date" to "28.04.25",
            "Stay_from" to "12.05.25",
            "Stay_to" to "11.06.25",
            "Citizenship" to "ИРАН",
            "Visa_number" to "3З0203200",
            "Last_name_ru" to "МОХАММАДИ",
            "First_name_ru" to "ЗАХРА",
            "Last_name_en" to "MOHAMMADI",
            "First_name_en" to "ZAHRA",
            "Licence_number" to "S73896516",
            "Birth_date" to "31.03.1997",
            "Sex_ru" to "Ж",
            "Invitation_number" to "772469247",
            "Visit_purpose" to "ДЕЛОВАЯ,-",
            "Inviting_party" to "\"\"ООО \"РОСЭКСПОРТ\"\"",
            "MRZ" to "VMOHAMMADI<<ZAHRA<<<<<<<<<<<<<<<<<<<<<<<<<<1\nS73896516<<<3UT03103979F7724692470ZZ02032001",
        )
        val checks = FieldChecks.fieldChecks(ocr, "VISARUS_ALL", LocalDate.of(2026, 12, 24))
        assertEquals(VERIFIED, checks.getValue("Visa_number").status)
        assertEquals("ZZ0203200", checks.getValue("Visa_number").checks.single().reference)
        assertEquals("VISA-4", checks.getValue("Visa_number").checks.single().id)
        assertEquals(VERIFIED, checks.getValue("Licence_number").status)
        assertEquals("S73896516", checks.getValue("Licence_number").checks.single().reference)
        assertEquals("VISA-2", checks.getValue("Licence_number").checks.single().id)
        assertEquals(VERIFIED, checks.getValue("Birth_date").status)
        assertEquals(listOf("GEN-1", "GEN-2", "GEN-2", "VISA-3"), checks.getValue("Birth_date").checks.map { it.id })
        assertEquals("31.03.1997", checks.getValue("Birth_date").checks.last().reference)
        assertEquals(VERIFIED, checks.getValue("Sex_ru").status)
        assertEquals("F", checks.getValue("Sex_ru").checks.single().reference)
        assertEquals("VISA-5", checks.getValue("Sex_ru").checks.single().id)
        assertEquals(UNCHECKED, checks.getValue("Stay_from").status)
        assertEquals(listOf("GEN-1", "GEN-2", "VISA-6"), checks.getValue("Stay_from").checks.map { it.id })
        assertEquals(UNCHECKED, checks.getValue("Stay_to").status)
        assertEquals(listOf("GEN-1", "VISA-6"), checks.getValue("Stay_to").checks.map { it.id })
        assertEquals(UNCHECKED, checks.getValue("MRZ").status)
        assertEquals(listOf("VISA-1"), checks.getValue("MRZ").checks.map { it.id })
        assertEquals(UNCHECKED, checks.getValue("Issue_date").status)
        assertTrue(checks.getValue("Issue_date").checks.isEmpty())

        // Date normalization matches pipeline: 2-digit Stay_from/Stay_to/Issue_date stay unnormalized; Birth_date normalizes.
        val opts = OcrOptions.forDocType("VISARUS_ALL")
        val normalized = LinkedHashMap<String, String>()
        for ((name, value) in ocr) {
            if (!name.lowercase().contains("date") && name !in opts.extraDates) continue
            Dates.canonicalDate(name, value)?.let { normalized[name] = it }
        }
        assertEquals(mapOf("Birth_date" to "31.03.1997"), normalized)

        // ViewModel builder produces exact reference order, display labels and scripts.
        val vm = Builder.build(
            Input(docType = "VISARUS_ALL", canvasW = 982, canvasH = 559, ocr = ocr, normalized = normalized),
            includeDebug = false,
        )
        assertEquals("VISARUS", vm.docTypeBase)
        assertEquals("ALL", vm.docTypeEra)
        assertEquals(
            listOf(
                "Last_name_ru", "First_name_ru", "Last_name_en", "First_name_en",
                "Citizenship", "Birth_date", "Sex_ru",
                "Licence_number", "Visa_number", "Invitation_number",
                "Issue_date", "Stay_from", "Stay_to",
                "Visit_purpose", "Inviting_party", "MRZ",
            ),
            vm.fields.map { it.name },
        )
        val byName = vm.fields.associateBy { it.name }
        assertEquals("Visa ID", byName.getValue("Visa_number").display)
        assertEquals("num", byName.getValue("Visa_number").script)
        assertEquals("Entry from", byName.getValue("Stay_from").display)
        assertEquals("num", byName.getValue("Stay_from").script)
        assertEquals("Stay until", byName.getValue("Stay_to").display)
        assertEquals("num", byName.getValue("Stay_to").script)
        assertEquals("Invitation number", byName.getValue("Invitation_number").display)
        assertEquals("num", byName.getValue("Invitation_number").script)
        assertEquals("31.03.1997", byName.getValue("Birth_date").normalized)
        assertNull(byName.getValue("Stay_from").normalized)
        assertEquals(16, FieldChecks.toJson(checks).jsonObject.size)
        assertEquals(16, Json.parseToJsonElement(FieldChecks.toJson(checks).toString()).jsonObject.size)
    }
}
