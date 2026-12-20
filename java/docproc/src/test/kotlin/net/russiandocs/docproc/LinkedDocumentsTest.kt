package net.russiandocs.docproc

import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldVerdict
import net.russiandocs.docproc.pipeline.LinkedDocuments
import net.russiandocs.docproc.pipeline.Results
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class LinkedDocumentsTest {

    @Test
    fun familiesCompanionsAndCanLink() {
        assertEquals("INTPASSPORT", LinkedDocuments.docSideFamily("INTPASSPORT_2011"))
        assertEquals("INTPASSPORT", LinkedDocuments.docSideFamily("INTPASSPORT_1997"))
        assertEquals("INTPASSPORTADDR", LinkedDocuments.docSideFamily("INTPASSPORTADDR_ALL"))
        assertEquals("DL", LinkedDocuments.docSideFamily("DL_2020"))
        assertEquals("DLBACK", LinkedDocuments.docSideFamily("DLBACK_ALL"))
        assertEquals("STS", LinkedDocuments.docSideFamily("STS_2019"))
        assertEquals("STSBACK", LinkedDocuments.docSideFamily("STSBACK_2019"))
        assertEquals("", LinkedDocuments.docSideFamily("SNILS_1996"))
        assertEquals("", LinkedDocuments.docSideFamily("EXTPASSPORTBIO_2007"))
        assertEquals("", LinkedDocuments.docSideFamily("NONE"))

        assertEquals("INTPASSPORTADDR", LinkedDocuments.companionFamily("INTPASSPORT_2011"))
        assertEquals("INTPASSPORT", LinkedDocuments.companionFamily("INTPASSPORTADDR_ALL"))
        assertEquals("DLBACK", LinkedDocuments.companionFamily("DL_2020"))
        assertEquals("DL", LinkedDocuments.companionFamily("DLBACK_ALL"))
        assertEquals("STSBACK", LinkedDocuments.companionFamily("STS_2019"))
        assertEquals("STS", LinkedDocuments.companionFamily("STSBACK_1996"))
        assertEquals("", LinkedDocuments.companionFamily("SNILS_2019"))

        assertTrue(LinkedDocuments.canLink("INTPASSPORT_2011", "INTPASSPORTADDR_ALL"))
        assertTrue(LinkedDocuments.canLink("INTPASSPORTADDR_ALL", "INTPASSPORT_1997"))
        assertTrue(LinkedDocuments.canLink("DL_2020", "DLBACK_ALL"))
        assertTrue(LinkedDocuments.canLink("DLBACK_ALL", "DL_2011"))
        assertTrue(LinkedDocuments.canLink("STS_2019", "STSBACK_2019"))
        assertTrue(LinkedDocuments.canLink("STSBACK_1996", "STS_2019"))

        assertFalse(LinkedDocuments.canLink("INTPASSPORT_2011", "INTPASSPORT_1997"))
        assertFalse(LinkedDocuments.canLink("INTPASSPORT_2011", "STSBACK_2019"))
        assertFalse(LinkedDocuments.canLink("DL_2020", "STSBACK_2019"))
        assertFalse(LinkedDocuments.canLink("SNILS_1996", "SNILS_2019"))
        assertFalse(LinkedDocuments.canLink("NONE", "INTPASSPORT_2011"))

        assertTrue(LinkedDocuments.isPrimarySide("INTPASSPORT_2011"))
        assertTrue(LinkedDocuments.isPrimarySide("DL_2020"))
        assertTrue(LinkedDocuments.isPrimarySide("STS_2019"))
        assertFalse(LinkedDocuments.isPrimarySide("INTPASSPORTADDR_ALL"))
        assertFalse(LinkedDocuments.isPrimarySide("DLBACK_ALL"))
        assertFalse(LinkedDocuments.isPrimarySide("STSBACK_2019"))
        assertFalse(LinkedDocuments.isPrimarySide("SNILS_1996"))
    }

    @Test
    fun normalizeDocNumberStripsPunctuationAndFoldsHomoglyphs() {
        assertEquals("9901123456", LinkedDocuments.normalizeDocNumber("99 01-123.456/"))
        assertEquals("ABEKMHOPCTYX12", LinkedDocuments.normalizeDocNumber("ав ек-мн.ор/ст ух 12"))
        assertEquals("", LinkedDocuments.normalizeDocNumber("   "))
    }

    @Test
    fun passportAndRegistrationPreservesIssuerAndHandlesReverseOrder() {
        val passportFields = mapOf(
            "Last_name_ru" to "ИВАНОВ",
            "Licence_number" to "4511 123456",
            "Issue_organization_ru" to "ГУ МВД РОССИИ ПО Г. МОСКВЕ",
            "Issue_organisation_code" to "770-001",
            "Birth_date" to "01.02.1990",
        )
        val regFields = mapOf(
            "Address" to "г. Москва, ул. Тверская",
            "House_number" to "10",
            "Korp_number" to "2",
            "Apartment_number" to "15",
            "Reg_date" to "15.05.2021",
            "Issue_organization_ru" to "ОВМ ОМВД РОССИИ ПО ТВЕРСКОМУ РАЙОНУ",
            "Issue_organisation_code" to "770-099",
            "Last_name_ru" to "ДОЛЖЕН_БЫТЬ_ИГНОРИРОВАН",
        )
        val regCheck = FieldVerdict(status = FieldChecks.VERIFIED, checks = emptyList(), notes = emptyList())

        val forward = LinkedDocuments.mergeMaps(
            primaryDocType = "INTPASSPORT_2011",
            primaryFields = passportFields,
            primaryNormalized = mapOf("Birth_date" to "01.02.1990"),
            secondaryDocType = "INTPASSPORTADDR_ALL",
            secondaryFields = regFields,
            secondaryNormalized = mapOf("Reg_date" to "15.05.2021"),
            secondaryChecks = mapOf("Issue_organisation_code" to regCheck),
        )
        val reverse = LinkedDocuments.mergeMaps(
            primaryDocType = "INTPASSPORTADDR_ALL",
            primaryFields = regFields,
            primaryNormalized = mapOf("Reg_date" to "15.05.2021"),
            primaryChecks = mapOf("Issue_organisation_code" to regCheck),
            secondaryDocType = "INTPASSPORT_2011",
            secondaryFields = passportFields,
            secondaryNormalized = mapOf("Birth_date" to "01.02.1990"),
        )

        for (m in listOf(forward, reverse)) {
            assertEquals("INTPASSPORT_2011", m.primaryDocType)
            assertEquals("INTPASSPORTADDR_ALL", m.secondaryDocType)
            assertEquals("ИВАНОВ", m.fields["Last_name_ru"])
            assertEquals("ГУ МВД РОССИИ ПО Г. МОСКВЕ", m.fields["Issue_organization_ru"])
            assertEquals("770-001", m.fields["Issue_organisation_code"])
            assertEquals("ОВМ ОМВД РОССИИ ПО ТВЕРСКОМУ РАЙОНУ", m.fields["Reg_organization_ru"])
            assertEquals("770-099", m.fields["Reg_organisation_code"])
            assertEquals("г. Москва, ул. Тверская", m.fields["Address"])
            assertEquals("10", m.fields["House_number"])
            assertEquals("2", m.fields["Korp_number"])
            assertEquals("15", m.fields["Apartment_number"])
            assertEquals("15.05.2021", m.fields["Reg_date"])
            assertEquals("01.02.1990", m.normalized["Birth_date"])
            assertEquals("15.05.2021", m.normalized["Reg_date"])
            assertEquals(regCheck, m.fieldChecks["Reg_organisation_code"])
            assertEquals(LinkedDocuments.MATCH_NOT_APPLICABLE, m.licenceNumberMatch)
        }
    }

    @Test
    fun passportMissingIssuerStillMapsRegistrationIssuerToRegKeys() {
        val merge = LinkedDocuments.mergeMaps(
            primaryDocType = "INTPASSPORT_2011",
            primaryFields = mapOf("Last_name_ru" to "ПЕТРОВ"),
            secondaryDocType = "INTPASSPORTADDR_ALL",
            secondaryFields = mapOf(
                "Issue_organization_ru" to "ОТДЕЛ УФМС",
                "Issue_organisation_code" to "500-012",
            ),
        )
        assertNull(merge.fields["Issue_organization_ru"])
        assertNull(merge.fields["Issue_organisation_code"])
        assertEquals("ОТДЕЛ УФМС", merge.fields["Reg_organization_ru"])
        assertEquals("500-012", merge.fields["Reg_organisation_code"])
    }

    @Test
    fun dlAndStsLicenceMatchMismatchAndLeasingMerge() {
        val dlMatched = LinkedDocuments.mergeMaps(
            primaryDocType = "DL_2020",
            primaryFields = mapOf("Licence_number" to "99 11 123456", "Last_name_ru" to "СИДОРОВ"),
            secondaryDocType = "DLBACK_ALL",
            secondaryFields = mapOf("Licence_number" to "9911-123456", "Driver_class" to "B, B1"),
        )
        assertEquals(LinkedDocuments.MATCH_MATCHED, dlMatched.licenceNumberMatch)
        assertEquals("B, B1", dlMatched.fields["Driver_class"])

        val dlMismatch = LinkedDocuments.mergeMaps(
            primaryDocType = "DLBACK_ALL",
            primaryFields = mapOf("Licence_number" to "99 11 000000"),
            secondaryDocType = "DL_2020",
            secondaryFields = mapOf("Licence_number" to "99 11 123456"),
        )
        assertEquals("DL_2020", dlMismatch.primaryDocType)
        assertEquals(LinkedDocuments.MATCH_MISMATCH, dlMismatch.licenceNumberMatch)

        val dlNoBackNum = LinkedDocuments.mergeMaps(
            primaryDocType = "DL_2020",
            primaryFields = mapOf("Licence_number" to "99 11 123456"),
            secondaryDocType = "DLBACK_ALL",
            secondaryFields = mapOf("Driver_class" to "B"),
        )
        assertEquals(LinkedDocuments.MATCH_NOT_APPLICABLE, dlNoBackNum.licenceNumberMatch)

        val stsMatchedWithLeasing = LinkedDocuments.mergeMaps(
            primaryDocType = "STS_2019",
            primaryFields = mapOf("Licence_number" to "99 АА 123456", "VIN" to "XTA123", "Special_marks" to ""),
            primaryLeasing = null,
            secondaryDocType = "STSBACK_2019",
            secondaryFields = mapOf("Licence_number" to "99AA-123456", "Special_marks" to "ЛИЗИНГ"),
            secondaryLeasing = mapOf("leasing" to true),
        )
        assertEquals(LinkedDocuments.MATCH_MATCHED, stsMatchedWithLeasing.licenceNumberMatch)
        assertEquals("ЛИЗИНГ", stsMatchedWithLeasing.fields["Special_marks"])
        assertEquals(true, stsMatchedWithLeasing.leasing?.get("leasing"))

        val stsMismatch = LinkedDocuments.mergeMaps(
            primaryDocType = "STS_2019",
            primaryFields = mapOf("Licence_number" to "99 АА 123456"),
            secondaryDocType = "STSBACK_2019",
            secondaryFields = mapOf("Licence_number" to "99 АВ 123456"),
        )
        assertEquals(LinkedDocuments.MATCH_MISMATCH, stsMismatch.licenceNumberMatch)
    }

    @Test
    fun invalidPairsThrow() {
        assertFailsWith<IllegalArgumentException> {
            LinkedDocuments.mergeMaps(
                primaryDocType = "INTPASSPORT_2011",
                primaryFields = emptyMap(),
                secondaryDocType = "STSBACK_2019",
                secondaryFields = emptyMap(),
            )
        }
        assertFailsWith<IllegalArgumentException> {
            LinkedDocuments.mergeMaps(
                primaryDocType = "SNILS_1996",
                primaryFields = emptyMap(),
                secondaryDocType = "DLBACK_ALL",
                secondaryFields = emptyMap(),
            )
        }
    }

    @Test
    fun mergeResultsConvenienceWorks() {
        Results().use { a ->
            Results().use { b ->
                a.docType = "STSBACK_2019"
                a.ocr["Licence_number"] = "77 АВ 654321"
                a.leasing = mapOf("leasing" to true)

                b.docType = "STS_2019"
                b.ocr["Licence_number"] = "77 AB 654321"
                b.ocr["Reg_number"] = "А123ВС77"

                val merged = LinkedDocuments.mergeResults(a, b)
                assertEquals("STS_2019", merged.primaryDocType)
                assertEquals("STSBACK_2019", merged.secondaryDocType)
                assertEquals("77 AB 654321", merged.fields["Licence_number"])
                assertEquals("А123ВС77", merged.fields["Reg_number"])
                assertEquals(true, merged.leasing?.get("leasing"))
                assertEquals(LinkedDocuments.MATCH_MATCHED, merged.licenceNumberMatch)
            }
        }
    }
}
