package net.russiandocs.android.scanner

import net.russiandocs.docproc.pipeline.FieldCheck
import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldVerdict
import net.russiandocs.docproc.pipeline.LinkedDocuments
import net.russiandocs.docproc.pipeline.QualityGateReason
import net.russiandocs.docproc.pipeline.QualityGateResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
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
    fun buildQualityChipsShowsGlaredFieldNamesAndFormatsDiagnostics() {
        val singleFieldGate = QualityGateResult(
            status = "warn",
            mode = "warn",
            stopped = false,
            reasons = listOf(QualityGateReason("glare", "warn", 0.49, 0.25)),
            metrics = mapOf(
                "qn_blur_risk" to 0.01,
                "qn_glare_risk" to 0.03,
                "qn_glare_max" to 0.73,
                "field_glare_max" to 0.45,
                "field_clip248_max" to 0.49,
                "glared_fields" to listOf("Last_name_ru"),
            ),
        )
        assertEquals(
            listOf(QualityChipData("Блик: Фамилия", ok = false)),
            DocFormatting.buildQualityChips(singleFieldGate),
        )
        assertEquals(
            "QualityGate=warn · blur=0.01 · glare=0.03(max 0.73) · fGlare=0.45 · fClip=0.49",
            DocFormatting.formatQualityDiagnostics(singleFieldGate),
        )
        assertNull(DocFormatting.formatQualityDiagnostics(null))

        val multiFieldGate = QualityGateResult(
            status = "warn",
            mode = "warn",
            stopped = false,
            reasons = listOf(QualityGateReason("glare", "warn", 0.62, 0.48)),
            metrics = mapOf(
                "glared_fields" to listOf("Last_name_ru", "First_name_ru", "Birth_date"),
            ),
        )
        assertEquals(
            listOf(QualityChipData("Блик: Фамилия, Имя +1", ok = false)),
            DocFormatting.buildQualityChips(multiFieldGate),
        )

        val missingFieldGate = QualityGateResult(
            status = "warn",
            mode = "warn",
            stopped = false,
            reasons = listOf(QualityGateReason("glare", "warn", 0.014, 0.002)),
            metrics = mapOf(
                "qn_blur_risk" to 0.00,
                "qn_glare_risk" to 0.02,
                "qn_glare_max" to 0.31,
                "field_glare_max" to 0.28,
                "field_clip248_max" to 0.00,
                "specular_spot_frac" to 0.014,
                "specular_spot_diff" to 62.0,
                "photo_median" to 176.0,
                "glared_fields" to emptyList<String>(),
                "glare_missing_fields" to listOf("Last_name_ru"),
            ),
        )
        assertEquals(
            listOf(QualityChipData("Блик: Фамилия", ok = false)),
            DocFormatting.buildQualityChips(missingFieldGate),
        )
        assertEquals(
            "QualityGate=warn · blur=0.00 · glare=0.02(max 0.31) · fGlare=0.28 · fClip=0.00 · spot=1.40%/d62 · med=176 · miss=Фамилия",
            DocFormatting.formatQualityDiagnostics(missingFieldGate),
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

    @Test
    fun linkedDocTitlesLabelsAndTabNames() {
        assertEquals("Паспорт РФ (2011)", DocFormatting.linkedDocTitle("INTPASSPORT_2011", null))
        assertEquals("Паспорт РФ (2011) + прописка", DocFormatting.linkedDocTitle("INTPASSPORT_2011", "INTPASSPORTADDR_ALL"))
        assertEquals("Паспорт РФ (2011) + прописка", DocFormatting.linkedDocTitle("INTPASSPORTADDR_ALL", "INTPASSPORT_2011"))
        assertEquals("Водительское (2020) · обе стороны", DocFormatting.linkedDocTitle("DL_2020", "DLBACK_ALL"))
        assertEquals("СТС (2019) · обе стороны", DocFormatting.linkedDocTitle("STS_2019", "STSBACK_2019"))

        assertEquals("+ Добавить прописку", DocFormatting.addCompanionButtonLabel("INTPASSPORT_2011"))
        assertEquals("+ Добавить разворот паспорта", DocFormatting.addCompanionButtonLabel("INTPASSPORTADDR_ALL"))
        assertEquals("+ Добавить оборот ВУ", DocFormatting.addCompanionButtonLabel("DL_2020"))
        assertEquals("+ Добавить оборот СТС", DocFormatting.addCompanionButtonLabel("STS_2019"))
        assertNull(DocFormatting.addCompanionButtonLabel("SNILS_1996"))

        assertEquals("прописка", DocFormatting.expectedCompanionLabel("INTPASSPORT_2011"))
        assertEquals("оборот ВУ", DocFormatting.expectedCompanionLabel("DL_2020"))
        assertEquals("оборот СТС", DocFormatting.expectedCompanionLabel("STS_2019"))
        assertNull(DocFormatting.expectedCompanionLabel("SNILS_1996"))

        assertEquals("Разворот", DocFormatting.sideTabLabel("INTPASSPORT_2011"))
        assertEquals("Прописка", DocFormatting.sideTabLabel("INTPASSPORTADDR_ALL"))
        assertEquals("Лицевая", DocFormatting.sideTabLabel("DL_2020"))
        assertEquals("Оборот", DocFormatting.sideTabLabel("DLBACK_ALL"))
        assertEquals("Лицевая", DocFormatting.sideTabLabel("STS_2019"))
        assertEquals("Оборот", DocFormatting.sideTabLabel("STSBACK_2019"))
    }

    @Test
    fun buildQualityChipsDedupsAcrossBothSides() {
        val gateA = QualityGateResult(
            status = "warn",
            mode = "warn",
            stopped = false,
            reasons = listOf(
                QualityGateReason("blur", "warn", 0.35, 0.22),
                QualityGateReason("glare", "warn", 0.78, 0.72),
            ),
            metrics = emptyMap(),
        )
        val gateB = QualityGateResult(
            status = "reject",
            mode = "warn",
            stopped = false,
            reasons = listOf(
                QualityGateReason("glare", "reject", 0.90, 0.72),
                QualityGateReason("too_dark", "warn", 55.0, 85.0),
                QualityGateReason("print_spoofing", "warn", 0.50, 0.90),
            ),
            metrics = emptyMap(),
        )
        assertEquals(
            listOf(
                QualityChipData("Размытие", ok = false),
                QualityChipData("Блик", ok = false),
                QualityChipData("Темно", ok = false),
            ),
            DocFormatting.buildQualityChips(gateA, gateB),
        )
    }

    @Test
    fun linkedDocumentsMergeAndPassportRegistrationExport() {
        assertTrue(LinkedDocuments.canLink("INTPASSPORT_2011", "INTPASSPORTADDR_ALL"))
        assertFalse(LinkedDocuments.canLink("INTPASSPORT_2011", "STSBACK_2019"))

        val merged = LinkedDocuments.mergeMaps(
            primaryDocType = "INTPASSPORTADDR_ALL",
            primaryFields = mapOf(
                "Address" to "г. Санкт-Петербург, Невский пр.",
                "House_number" to "28",
                "Reg_date" to "03.04.2022",
                "Issue_organization_ru" to "ОВМ УМВД ПО ЦЕНТРАЛЬНОМУ РАЙОНУ",
                "Issue_organisation_code" to "780-010",
            ),
            secondaryDocType = "INTPASSPORT_2011",
            secondaryFields = mapOf(
                "Last_name_ru" to "СОКОЛОВА",
                "First_name_ru" to "АННА",
                "Licence_number" to "4011 654321",
                "Issue_organization_ru" to "ГУ МВД ПО Г. САНКТ-ПЕТЕРБУРГУ",
                "Issue_organisation_code" to "780-001",
            ),
        )

        assertEquals("INTPASSPORT_2011", merged.primaryDocType)
        assertEquals("INTPASSPORTADDR_ALL", merged.secondaryDocType)
        assertEquals("ГУ МВД ПО Г. САНКТ-ПЕТЕРБУРГУ", merged.fields["Issue_organization_ru"])
        assertEquals("780-001", merged.fields["Issue_organisation_code"])
        assertEquals("ОВМ УМВД ПО ЦЕНТРАЛЬНОМУ РАЙОНУ", merged.fields["Reg_organization_ru"])
        assertEquals("780-010", merged.fields["Reg_organisation_code"])

        val formatted = DocFormatting.buildFormattedText(
            docType = merged.primaryDocType,
            fields = merged.fields,
            linkedDocType = merged.secondaryDocType,
        )
        assertTrue(formatted.startsWith("Паспорт РФ (2011) + прописка"))
        assertTrue(formatted.contains("Орган регистрации: ОВМ УМВД ПО ЦЕНТРАЛЬНОМУ РАЙОНУ"))
        assertTrue(formatted.contains("Код органа регистрации: 780-010"))

        val json = DocFormatting.buildJsonExport(
            docType = merged.primaryDocType,
            fields = merged.fields,
            linkedDocType = merged.secondaryDocType,
            licenceNumberMatch = merged.licenceNumberMatch,
        )
        assertTrue(json.contains("\"linked_doc_type\": \"INTPASSPORTADDR_ALL\""))
        assertTrue(json.contains("\"licence_number_match\": \"not_applicable\""))

        val presets = DocFormatting.buildCopyPresets(
            docType = merged.primaryDocType,
            fields = merged.fields,
            normalizedDates = merged.normalized,
            linkedDocType = merged.secondaryDocType,
            licenceNumberMatch = merged.licenceNumberMatch,
        )
        val addrPreset = presets.firstOrNull { it.id == "full_addr" }
        assertEquals("г. Санкт-Петербург, Невский пр., д. 28", addrPreset?.text)
        val regCodePreset = presets.firstOrNull { it.id == "reg_code" }
        assertEquals("780-010", regCodePreset?.text)
        val jsonPreset = presets.firstOrNull { it.id == "json" }
        assertTrue(jsonPreset?.text?.contains("\"linked_doc_type\": \"INTPASSPORTADDR_ALL\"") == true)
    }

    @Test
    fun stsLinkedLicenceMatchAndLeasingInExport() {
        val merged = LinkedDocuments.mergeMaps(
            primaryDocType = "STS_2019",
            primaryFields = mapOf("Licence_number" to "99 АК 111222"),
            secondaryDocType = "STSBACK_2019",
            secondaryFields = mapOf("Licence_number" to "99AK-111222"),
            secondaryLeasing = mapOf("leasing" to true),
        )
        assertEquals(LinkedDocuments.MATCH_MATCHED, merged.licenceNumberMatch)
        assertEquals(true, merged.leasing?.get("leasing"))
        val json = DocFormatting.buildJsonExport(
            docType = merged.primaryDocType,
            fields = merged.fields,
            linkedDocType = merged.secondaryDocType,
            licenceNumberMatch = merged.licenceNumberMatch,
        )
        assertTrue(json.contains("\"licence_number_match\": \"matched\""))
    }

    @Test
    fun innTitlesFieldLabelsAndCopyPresets() {
        assertEquals("Свидетельство ИНН (1999)", DocFormatting.docTitle("INN_1999"))
        assertEquals("Свидетельство ИНН (2011)", DocFormatting.docTitle("INN_2011"))
        assertEquals("Свидетельство ИНН (2017)", DocFormatting.docTitle("INN_2017"))
        assertEquals("Выписка ЕГРН (ИНН 2026)", DocFormatting.docTitle("INN_EGRN_2026"))
        assertEquals("Свидетельство ИНН", DocFormatting.docTitle("INN"))
        assertEquals("Свидетельство ИНН", DocFormatting.docTitle("INN_UNKNOWN"))

        for (docType in listOf("INN_1999", "INN_2011", "INN_2017", "INN_EGRN_2026", "INN")) {
            assertEquals("ИНН", DocFormatting.fieldLabel("Licence_number", docType))
        }
        // Negative controls: existing document labels remain unchanged.
        assertEquals("Номер СНИЛС", DocFormatting.fieldLabel("Licence_number", "SNILS_1996"))
        assertEquals("Серия и номер", DocFormatting.fieldLabel("Licence_number", "INTPASSPORT_2011"))
        assertEquals("Номер ВУ", DocFormatting.fieldLabel("Licence_number", "DL_2020"))
        assertEquals("Серия и номер СТС", DocFormatting.fieldLabel("Licence_number", "STS_2019"))

        val presets = DocFormatting.buildCopyPresets(
            docType = "INN_EGRN_2026",
            fields = mapOf(
                "Last_name_ru" to "ТЕСТОВ",
                "First_name_ru" to "ИВАН",
                "Licence_number" to "001234567887",
            ),
            normalizedDates = emptyMap(),
        )
        val numPreset = presets.firstOrNull { it.id == "num" }
        assertEquals("ИНН", numPreset?.label)
        assertEquals("001234567887", numPreset?.text)

        val formatted = DocFormatting.buildFormattedText(
            docType = "INN_EGRN_2026",
            fields = mapOf("Licence_number" to "001234567887"),
        )
        assertEquals("Выписка ЕГРН (ИНН 2026)\nИНН: 001234567887", formatted)

        val innMismatch = FieldVerdict(
            status = FieldChecks.MISMATCH,
            checks = listOf(FieldCheck("INN-2", FieldChecks.CONFIRMING, FieldChecks.MISMATCH, "87")),
            notes = emptyList(),
        )
        assertEquals("Проверьте" to "Ошибка контрольных цифр ИНН", DocFormatting.verdictSummary(innMismatch, "Licence_number"))
    }

    @Test
    fun visarusTitlesFieldLabelsOrderingMonospaceVerdictsAndPresets() {
        assertEquals("Виза РФ", DocFormatting.docTitle("VISARUS_ALL"))
        assertEquals("Виза РФ", DocFormatting.docTitle("VISARUS"))
        assertEquals("Виза РФ", DocFormatting.docTitle("VISARUS_2025"))

        assertEquals("Срок пребывания с", DocFormatting.fieldLabel("Stay_from", "VISARUS_ALL"))
        assertEquals("Срок пребывания по", DocFormatting.fieldLabel("Stay_to", "VISARUS_ALL"))
        assertEquals("Гражданство", DocFormatting.fieldLabel("Citizenship", "VISARUS_ALL"))
        assertEquals("Номер визы", DocFormatting.fieldLabel("Visa_number", "VISARUS_ALL"))
        assertEquals("Цель визита", DocFormatting.fieldLabel("Visit_purpose", "VISARUS_ALL"))
        assertEquals("Приглашающая сторона", DocFormatting.fieldLabel("Inviting_party", "VISARUS_ALL"))
        assertEquals("Номер приглашения", DocFormatting.fieldLabel("Invitation_number", "VISARUS_ALL"))
        assertEquals("Номер паспорта", DocFormatting.fieldLabel("Licence_number", "VISARUS_ALL"))

        // Monospace checks (positive and negative controls)
        assertTrue(DocFormatting.isMonospaceField("Visa_number"))
        assertTrue(DocFormatting.isMonospaceField("Invitation_number"))
        assertTrue(DocFormatting.isMonospaceField("Stay_from"))
        assertTrue(DocFormatting.isMonospaceField("Stay_to"))
        assertTrue(DocFormatting.isMonospaceField("MRZ"))
        assertFalse(DocFormatting.isMonospaceField("Citizenship"))
        assertFalse(DocFormatting.isMonospaceField("Visit_purpose"))
        assertFalse(DocFormatting.isMonospaceField("Inviting_party"))

        // Ordering places visa fields cleanly before MRZ
        val ordered = DocFormatting.sortFieldKeys(
            listOf(
                "MRZ", "Inviting_party", "Visit_purpose", "Stay_to", "Stay_from",
                "Invitation_number", "Visa_number", "Licence_number", "Citizenship", "Last_name_ru",
            ),
        )
        assertEquals(
            listOf(
                "Last_name_ru", "Citizenship", "Licence_number", "Visa_number", "Invitation_number",
                "Stay_from", "Stay_to", "Visit_purpose", "Inviting_party", "MRZ",
            ),
            ordered,
        )

        // Verdict summaries for VISA-1, VISA-4, VISA-6
        val visa1 = FieldVerdict(
            status = FieldChecks.MISMATCH,
            checks = listOf(FieldCheck("VISA-1", FieldChecks.REFUTING, FieldChecks.MISMATCH)),
            notes = emptyList(),
        )
        assertEquals("Проверьте" to "Ошибка контрольной цифры MRZ визы", DocFormatting.verdictSummary(visa1, "MRZ"))

        val visa4 = FieldVerdict(
            status = FieldChecks.MISMATCH,
            checks = listOf(FieldCheck("VISA-4", FieldChecks.CONFIRMING, FieldChecks.MISMATCH, "ZZ0203200")),
            notes = emptyList(),
        )
        assertEquals("Проверьте" to "Не совпало с MRZ (ZZ0203200)", DocFormatting.verdictSummary(visa4, "Visa_number"))

        val visa6 = FieldVerdict(
            status = FieldChecks.MISMATCH,
            checks = listOf(FieldCheck("VISA-6", FieldChecks.REFUTING, FieldChecks.MISMATCH)),
            notes = emptyList(),
        )
        assertEquals("Проверьте" to "Дата въезда позже даты выезда", DocFormatting.verdictSummary(visa6, "Stay_to"))

        val presets = DocFormatting.buildCopyPresets(
            docType = "VISARUS_ALL",
            fields = mapOf(
                "Last_name_ru" to "МОХАММАДИ",
                "First_name_ru" to "ЗАХРА",
                "Licence_number" to "S73896516",
                "Visa_number" to "3З0203200",
            ),
            normalizedDates = emptyMap(),
        )
        assertEquals("Номер паспорта" to "S73896516", presets.first { it.id == "num" }.let { it.label to it.text })
        assertEquals("Номер визы" to "3З0203200", presets.first { it.id == "visa_num" }.let { it.label to it.text })
    }
}
