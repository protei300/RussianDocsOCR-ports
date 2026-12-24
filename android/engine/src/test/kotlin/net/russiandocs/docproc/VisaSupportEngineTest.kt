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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate

/**
 * JVM unit tests executing the synced `java/docproc` Russian visa (`VISARUS_ALL`) implementation
 * inside Android `:engine` (options, VisaMrz, MrzChecks.validate dispatch, FieldChecks VISA-1..VISA-6,
 * Labels ordering/scripts, and synth_01_VISARUS_ALL conformance parity).
 */
class VisaSupportEngineTest {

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

        for (other in listOf("INTPASSPORT_2011", "EXTPASSPORTBIO_2007", "MIGRATIONCARD_ALL", "INN_2017", "NONE")) {
            assertTrue(other, OcrOptions.forDocType(other) != opts)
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
    fun parseFieldsAndDayFirstBirthDateAndCyrillicNames() {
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
        assertEquals("31.07.1985", VisaMrz.parseVisaMrz(zone(birth = "310785"), today).birthDate)
        assertNull(VisaMrz.parseVisaMrz(zone(birth = "850731"), today).birthDate)

        val cyr = VisaMrz.parseVisaMrz(zone(name = "47KIN9<<6L9VIRA<73ENOVNA"), today)
        assertEquals("ШЮКИНЬ", cyr.surnameRu)
        assertEquals("ЭЛЬВИРА ЮЧЕНОВНА", cyr.givenNamesRu)
    }

    @Test
    fun checkDigitIsolationRepairAndMalformedHandling() {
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
            assertFalse(part, result.ok)
            assertEquals(part, listOf(part), result.checks.filterValues { it == "failed" }.keys.toList())
        }

        val misread = visa.replace("OBRAZEC<<IM8", "0BRAZEC<<1M8")
        val repaired = VisaMrz.validateVisaMrz(misread, today)
        assertEquals("failed", repaired.checks["name"])
        assertFalse(repaired.ok)
        assertTrue(repaired.nameRepaired)
        assertEquals("OBRAZEC", repaired.fields?.surname)
        assertEquals("IM8", repaired.fields?.givenNames)

        val hopeless = visa.replace("OBRAZEC<<IM8", "0BRAZEK<<1M8")
        val unrepaired = VisaMrz.validateVisaMrz(hopeless, today)
        assertFalse(unrepaired.nameRepaired)
        assertEquals("0BRAZEK", unrepaired.fields?.surname)

        for ((text, expectedError) in listOf(
            visa.dropLast(1) to "line 2 malformed (len=43)",
            visa.drop(1) to "line 1 malformed (len=43)",
            visa.lines()[0] to "expected 2 lines",
            "" to "expected 2 lines",
        )) {
            val res = VisaMrz.validateVisaMrz(text, today)
            assertFalse(expectedError, res.ok)
            assertEquals(expectedError, res.error)
        }
    }

    @Test
    fun isVisaZoneCrossCheckAndMrzValidateDispatch() {
        assertTrue(VisaMrz.isVisaZone(visa))
        assertTrue(VisaMrz.isVisaZone(zone(name = "NUSA<<IM8")))
        val icao2 = "L000000000UTO9001011M3001011<<<<<<<<<<<<<<<<"
        assertFalse(VisaMrz.isVisaZone("V<UTOSPECIMEN<<ANNA".padEnd(44, '<') + "\n" + icao2))
        assertFalse(VisaMrz.isVisaZone("VNUTOSPECIMEN<<ANNA".padEnd(44, '<') + "\n" + icao2))
        assertFalse(VisaMrz.isVisaZone("P<RUSROGOVA<<IRINA".padEnd(44, '<')))
        assertFalse(VisaMrz.isVisaZone(""))

        val okRes = VisaMrz.crossCheckVisa(visa, page, today)
        assertEquals(true, okRes.ok)
        assertEquals(
            mapOf("Licence_number" to "ok", "Birth_date" to "ok", "Visa_number" to "ok", "Sex_en" to "ok"),
            okRes.checks,
        )
        assertEquals(true, VisaMrz.crossCheckVisa(zone(visaId = "CAN000123"), mapOf("Visa_number" to "ГНЧ 000123"), today).ok)
        assertNull(VisaMrz.crossCheckVisa(visa, mapOf("MRZ" to visa), today).ok)

        val vRes = MrzChecks.validate(page, today)
        assertTrue(vRes is MrzChecks.ValidateResult.Visa)
        vRes as MrzChecks.ValidateResult.Visa
        assertTrue(vRes.mrzChecksum.ok)
        assertEquals("D2P000000", vRes.mrzChecksum.fields?.visaId)
        assertEquals(true, vRes.mrzVsVisual.ok)

        val extMrz = "P<RUSROGOVA<<IRINA<<<<<<<<<<<<<<<<<<<<<<<<<<\n7648201572RUS8803148F3105205<<<<<<<<<<<<<<04"
        val iRes = MrzChecks.validate(mapOf("MRZ" to extMrz, "Licence_number" to "76 4820157"), today)
        assertTrue(iRes is MrzChecks.ValidateResult.Icao)
        iRes as MrzChecks.ValidateResult.Icao
        assertTrue(iRes.mrzChecksum.ok)
        assertEquals(true, iRes.mrzVsVisual.ok)
    }

    @Test
    fun fieldChecksVerdictsSeries24AndSynth01Parity() {
        assertEquals("VISARUS", FieldChecks.family("VISARUS_ALL"))
        val statuses = FieldChecks.fieldChecks(page, "VISARUS_ALL", today).mapValues { it.value.status }
        assertEquals(VERIFIED, statuses["Visa_number"])
        assertEquals(VERIFIED, statuses["Licence_number"])
        assertEquals(VERIFIED, statuses["Birth_date"])
        assertEquals(VERIFIED, statuses["Sex_en"])
        assertEquals(UNCHECKED, statuses["MRZ"])
        assertEquals(UNCHECKED, statuses["Stay_from"])
        assertEquals(UNCHECKED, statuses["Stay_to"])

        val broken = visa.replace("D2P0000002", "D2P0000012")
        val brokenVerdicts = FieldChecks.fieldChecks(page + ("MRZ" to broken), "VISARUS_ALL", today)
        assertEquals(MISMATCH, brokenVerdicts.getValue("MRZ").status)
        assertEquals(UNCHECKED, brokenVerdicts.getValue("Visa_number").status)
        assertEquals(VERIFIED, brokenVerdicts.getValue("Licence_number").status)

        val badStay = FieldChecks.fieldChecks(
            page + mapOf("Stay_from" to "21.08.28", "Stay_to" to "20.08.25"),
            "VISARUS_ALL",
            LocalDate.of(2026, 12, 23),
        )
        assertEquals(MISMATCH, badStay.getValue("Stay_from").status)
        assertEquals(MISMATCH, badStay.getValue("Stay_to").status)
        assertEquals("VISA-6", badStay.getValue("Stay_to").checks.last().id)

        val card = FieldChecks.fieldChecks(mapOf("Stay_from" to "24.05.25"), "MIGRATIONCARD_ALL", today)
        assertEquals(MISMATCH, card.getValue("Stay_from").status)

        // Exact synthetic VISARUS_ALL-synth_01_VISARUS_ALL checks + viewmodel parity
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
        assertEquals(VERIFIED, checks.getValue("Licence_number").status)
        assertEquals("S73896516", checks.getValue("Licence_number").checks.single().reference)
        assertEquals(VERIFIED, checks.getValue("Birth_date").status)
        assertEquals(listOf("GEN-1", "GEN-2", "GEN-2", "VISA-3"), checks.getValue("Birth_date").checks.map { it.id })
        assertEquals(VERIFIED, checks.getValue("Sex_ru").status)
        assertEquals("F", checks.getValue("Sex_ru").checks.single().reference)
        assertEquals(UNCHECKED, checks.getValue("Stay_from").status)
        assertEquals(listOf("GEN-1", "GEN-2", "VISA-6"), checks.getValue("Stay_from").checks.map { it.id })
        assertEquals(UNCHECKED, checks.getValue("Stay_to").status)
        assertEquals(listOf("GEN-1", "VISA-6"), checks.getValue("Stay_to").checks.map { it.id })
        assertEquals(UNCHECKED, checks.getValue("MRZ").status)
        assertEquals(listOf("VISA-1"), checks.getValue("MRZ").checks.map { it.id })

        val opts = OcrOptions.forDocType("VISARUS_ALL")
        val normalized = LinkedHashMap<String, String>()
        for ((name, value) in ocr) {
            if (!name.lowercase().contains("date") && name !in opts.extraDates) continue
            Dates.canonicalDate(name, value)?.let { normalized[name] = it }
        }
        assertEquals(mapOf("Birth_date" to "31.03.1997"), normalized)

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
        assertEquals(16, Json.parseToJsonElement(FieldChecks.toJson(checks).toString()).jsonObject.size)
    }
}
