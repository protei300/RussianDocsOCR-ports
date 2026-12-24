package net.russiandocs.android.scanner

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldVerdict
import net.russiandocs.docproc.pipeline.LinkedDocuments
import net.russiandocs.docproc.pipeline.QualityGateResult

data class CopyPreset(
    val id: String,
    val label: String,
    val text: String,
)

data class QualityChipData(
    val label: String,
    val ok: Boolean,
)

data class DemoDocument(
    val assetPath: String,
    val title: String,
    val subtitle: String,
)

object DocFormatting {

    val DEMO_DOCUMENTS: List<DemoDocument> = listOf(
        DemoDocument(
            assetPath = "demo/synth_01_INTPASSPORT_2011.jpg",
            title = "Паспорт РФ (2011)",
            subtitle = "Разворот 2–3 стр., MRZ + проверка полей",
        ),
        DemoDocument(
            assetPath = "demo/synth_01_INTPASSPORTADDR_ALL.jpg",
            title = "Паспорт · прописка (штамп)",
            subtitle = "Штампы регистрации (StampOCR v4: печать и рукопись)",
        ),
        DemoDocument(
            assetPath = "demo/synth_01_STS_2019.jpg",
            title = "СТС · лицевая (2019)",
            subtitle = "Госномер, VIN, марка, серия и номер",
        ),
        DemoDocument(
            assetPath = "demo/synth_01_DL_2020.jpg",
            title = "Водительское (2020)",
            subtitle = "ФИО, даты действия, номер и категории",
        ),
        DemoDocument(
            assetPath = "demo/synth_01_SNILS_1996.jpg",
            title = "СНИЛС (1996)",
            subtitle = "Номер СНИЛС с проверкой контрольного числа",
        ),
    )

    private val DOC_TITLES: Map<String, String> = mapOf(
        "INTPASSPORT_2011" to "Паспорт РФ (2011)",
        "INTPASSPORT_1997" to "Паспорт РФ (1997)",
        "INTPASSPORTADDR_ALL" to "Паспорт РФ · прописка",
        "EXTPASSPORTBIO_2007" to "Загранпаспорт биометрический",
        "EXTPASSPORT_2003" to "Загранпаспорт (старого образца)",
        "DL_2020" to "Водительское удостоверение (2020)",
        "DL_2011" to "Водительское удостоверение (2011)",
        "DLBACK_ALL" to "Водительское · обратная сторона",
        "STS_2019" to "СТС · лицевая сторона (2019)",
        "STS_1996" to "СТС · лицевая сторона (1996)",
        "STSBACK_2019" to "СТС · обратная сторона (2019)",
        "STSBACK_1996" to "СТС · обратная сторона (1996)",
        "SNILS_2019" to "СНИЛС (2019)",
        "SNILS_1996" to "СНИЛС (1996)",
        "INN_1999" to "Свидетельство ИНН (1999)",
        "INN_2011" to "Свидетельство ИНН (2011)",
        "INN_2017" to "Свидетельство ИНН (2017)",
        "INN_EGRN_2026" to "Выписка ЕГРН (ИНН 2026)",
        "INN" to "Свидетельство ИНН",
        "BIRTHCERT_2018" to "Свидетельство о рождении (2018)",
        "BIRTHCERT_1998" to "Свидетельство о рождении (1998)",
        "MIGRATIONCARD_ALL" to "Миграционная карта",
        "VISARUS_ALL" to "Виза РФ",
        "VISARUS" to "Виза РФ",
        "NONE" to "Документ не распознан",
    )

    private val FIELD_LABELS: Map<String, String> = mapOf(
        "Last_name_ru" to "Фамилия",
        "First_name_ru" to "Имя",
        "Middle_name_ru" to "Отчество",
        "Last_name_en" to "Фамилия (лат.)",
        "First_name_en" to "Имя (лат.)",
        "Middle_name_en" to "Отчество (лат.)",
        "Sex_ru" to "Пол",
        "Sex_en" to "Пол (лат.)",
        "Birth_date" to "Дата рождения",
        "Birth_place_ru" to "Место рождения",
        "Birth_place_en" to "Место рождения (лат.)",
        "Citizenship" to "Гражданство",
        "Licence_number" to "Серия и номер",
        "Issue_date" to "Дата выдачи",
        "Expiration_date" to "Действителен до",
        "Issue_organisation_code" to "Код подразделения",
        "Issue_organization_ru" to "Кем выдан",
        "Issue_organization_en" to "Кем выдан (лат.)",
        "Issue_place_ru" to "Место выдачи",
        "Living_region_ru" to "Регион проживания",
        "Living_region_en" to "Регион (лат.)",
        "Driver_class" to "Категории",
        "Reg_number" to "Госномер",
        "VIN" to "VIN",
        "Vehicle_make_ru" to "Марка, модель",
        "Vehicle_make_en" to "Марка, модель (лат.)",
        "Vehicle_type" to "Тип ТС",
        "Vehicle_category" to "Категория ТС",
        "Vehicle_year" to "Год выпуска",
        "Vehicle_color" to "Цвет",
        "Chassis_number" to "Шасси (рама)",
        "Body_number" to "Кузов (кабина)",
        "Engine_power" to "Мощность двигателя",
        "Eco_class" to "Экологический класс",
        "Max_mass" to "Разрешённая макс. масса",
        "Curb_mass" to "Масса без нагрузки",
        "PTS_number" to "ПТС",
        "Type_approval" to "ОТТС",
        "Special_marks" to "Особые отметки",
        "MRZ" to "Машиночитаемая зона (MRZ)",
        "Address" to "Адрес регистрации",
        "Address_has_handwritten" to "Рукописный текст",
        "Reg_date" to "Дата регистрации",
        "House_number" to "Дом",
        "Korp_number" to "Корпус / строение",
        "Apartment_number" to "Квартира",
        "Reg_organization_ru" to "Орган регистрации",
        "Reg_organisation_code" to "Код органа регистрации",
        "Stamp_date" to "Дата штампа",
        "Stamp_addr_line" to "Адрес",
        "Stamp_house" to "Дом",
        "Stamp_korp" to "Корпус",
        "Stamp_flat" to "Квартира",
        "Stamp_code" to "Код подразделения",
        "Stamp_issuer_line" to "Орган регистрации",
        "Act_number" to "Номер актовой записи",
        "Act_date" to "Дата составления акта",
        "Father_last_name_ru" to "Отец · фамилия",
        "Father_first_middle_ru" to "Отец · имя, отчество",
        "Father_birth_date" to "Отец · дата рождения",
        "Mother_last_name_ru" to "Мать · фамилия",
        "Mother_first_middle_ru" to "Мать · имя, отчество",
        "Mother_birth_date" to "Мать · дата рождения",
        "Card_series" to "Серия карты",
        "Card_number" to "Номер карты",
        "Visa_number" to "Номер визы",
        "Invitation_number" to "Номер приглашения",
        "Visit_purpose" to "Цель визита",
        "Inviting_party" to "Приглашающая сторона",
        "Stay_from" to "Срок пребывания с",
        "Stay_to" to "Срок пребывания по",
    )

    private val FIELD_ORDER: List<String> = listOf(
        "Last_name_ru", "First_name_ru", "Middle_name_ru",
        "Last_name_en", "First_name_en", "Middle_name_en",
        "Citizenship",
        "Licence_number", "Visa_number", "Invitation_number", "Reg_number", "VIN",
        "Birth_date", "Sex_ru", "Sex_en", "Birth_place_ru", "Birth_place_en",
        "Issue_date", "Stay_from", "Stay_to", "Expiration_date", "Issue_organisation_code",
        "Issue_organization_ru", "Issue_organization_en", "Issue_place_ru",
        "Visit_purpose", "Inviting_party",
        "Driver_class", "Living_region_ru", "Living_region_en",
        "Vehicle_make_ru", "Vehicle_make_en", "Vehicle_type", "Vehicle_category",
        "Vehicle_year", "Vehicle_color", "Body_number", "Chassis_number",
        "Engine_power", "Eco_class", "Max_mass", "Curb_mass", "PTS_number",
        "Type_approval", "Special_marks",
        "Address", "Reg_date", "House_number", "Korp_number", "Apartment_number",
        "Reg_organization_ru", "Reg_organisation_code",
        "Act_number", "Act_date",
        "Father_last_name_ru", "Father_first_middle_ru", "Father_birth_date",
        "Mother_last_name_ru", "Mother_first_middle_ru", "Mother_birth_date",
        "Card_series", "Card_number",
        "MRZ",
    )

    private val MONOSPACE_FIELDS: Set<String> = setOf(
        "MRZ", "VIN", "Licence_number", "Issue_organisation_code", "Reg_organisation_code",
        "Visa_number", "Invitation_number", "Stay_from", "Stay_to",
    )

    private val prettyJson = Json { prettyPrint = true }

    fun docTitle(docType: String): String = DOC_TITLES[docType] ?: when {
        docType.startsWith("INN", ignoreCase = true) -> "Свидетельство ИНН"
        docType.startsWith("VISARUS", ignoreCase = true) -> "Виза РФ"
        else -> docType
    }

    fun isMonospaceField(key: String): Boolean = key in MONOSPACE_FIELDS

    private fun extractDocYear(docType: String): String? {
        val suffix = docType.substringAfterLast('_', missingDelimiterValue = "")
        return suffix.takeIf { it.length == 4 && it.all(Char::isDigit) }
    }

    fun linkedDocTitle(primaryDocType: String, secondaryDocType: String? = null): String {
        if (secondaryDocType.isNullOrBlank()) return docTitle(primaryDocType)
        val swap = !LinkedDocuments.isPrimarySide(primaryDocType) && LinkedDocuments.isPrimarySide(secondaryDocType)
        val pDoc = if (swap) secondaryDocType else primaryDocType
        val sDoc = if (swap) primaryDocType else secondaryDocType
        val pFamily = LinkedDocuments.docSideFamily(pDoc)
        val sFamily = LinkedDocuments.docSideFamily(sDoc)
        val yearSuffix = extractDocYear(pDoc)?.let { " ($it)" }.orEmpty()
        return when {
            pFamily == "INTPASSPORT" && sFamily == "INTPASSPORTADDR" -> "${docTitle(pDoc)} + прописка"
            pFamily == "DL" && sFamily == "DLBACK" -> "Водительское$yearSuffix · обе стороны"
            pFamily == "STS" && sFamily == "STSBACK" -> "СТС$yearSuffix · обе стороны"
            else -> "${docTitle(pDoc)} + ${docTitle(sDoc)}"
        }
    }

    fun expectedCompanionLabel(docType: String): String? = when (LinkedDocuments.docSideFamily(docType)) {
        "INTPASSPORT" -> "прописка"
        "INTPASSPORTADDR" -> "разворот паспорта"
        "DL" -> "оборот ВУ"
        "DLBACK" -> "лицевая ВУ"
        "STS" -> "оборот СТС"
        "STSBACK" -> "лицевая СТС"
        else -> null
    }

    fun addCompanionButtonLabel(docType: String): String? = when (LinkedDocuments.docSideFamily(docType)) {
        "INTPASSPORT" -> "+ Добавить прописку"
        "INTPASSPORTADDR" -> "+ Добавить разворот паспорта"
        "DL" -> "+ Добавить оборот ВУ"
        "DLBACK" -> "+ Добавить лицевую ВУ"
        "STS" -> "+ Добавить оборот СТС"
        "STSBACK" -> "+ Добавить лицевую СТС"
        else -> null
    }

    fun sideTabLabel(docType: String): String = when (LinkedDocuments.docSideFamily(docType)) {
        "INTPASSPORT" -> "Разворот"
        "INTPASSPORTADDR" -> "Прописка"
        "DL", "STS" -> "Лицевая"
        "DLBACK", "STSBACK" -> "Оборот"
        else -> docTitle(docType)
    }

    fun fieldLabel(key: String, docType: String = ""): String {
        if (key == "Licence_number") {
            return when {
                docType.startsWith("SNILS") -> "Номер СНИЛС"
                docType.startsWith("INN", ignoreCase = true) -> "ИНН"
                docType.startsWith("VISARUS", ignoreCase = true) -> "Номер паспорта"
                docType.startsWith("EXTPASSPORT") -> "Номер загранпаспорта"
                docType.startsWith("DL") -> "Номер ВУ"
                docType.startsWith("STS") -> "Серия и номер СТС"
                docType.startsWith("BIRTHCERT") -> "Серия и номер"
                else -> "Серия и номер"
            }
        }
        return FIELD_LABELS[key] ?: key.replace('_', ' ')
    }

    fun sortFieldKeys(keys: Collection<String>): List<String> {
        val rank = FIELD_ORDER.withIndex().associate { it.value to it.index }
        return keys.sortedWith(compareBy({ rank[it] ?: Int.MAX_VALUE }, { it }))
    }

    /**
     * Maps calibrated Layer B [QualityGateResult] `warn`/`reject` reasons to concise Russian pills.
     * Merges and deduplicates chips across both primary and optional linked secondary side.
     * Ignores info-only reasons (e.g. `doc_clipped`) and never emits legacy Print/LCD spoofing pills.
     */
    fun buildQualityChips(
        qualityGate: QualityGateResult?,
        secondaryGate: QualityGateResult? = null,
    ): List<QualityChipData> {
        val seen = LinkedHashSet<String>()
        val chips = ArrayList<QualityChipData>()
        for (gate in listOfNotNull(qualityGate, secondaryGate)) {
            if (gate.status == "pass") continue
            val glaredFields = (gate.metrics["glared_fields"] as? List<*>)
                ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
                ?: emptyList()
            val missingGlareFields = (gate.metrics["glare_missing_fields"] as? List<*>)
                ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
                ?: emptyList()
            val affectedGlareFields = if (glaredFields.isNotEmpty()) glaredFields else missingGlareFields
            for (reason in gate.reasons) {
                if (reason.severity != "warn" && reason.severity != "reject") continue
                val label = when (reason.code) {
                    "blur" -> "Размытие"
                    "glare" -> if (affectedGlareFields.isNotEmpty()) {
                        val names = affectedGlareFields.take(2).map { fieldLabel(it) }
                        val suffix = if (affectedGlareFields.size > 2) " +${affectedGlareFields.size - 2}" else ""
                        "Блик: ${names.joinToString(", ")}$suffix"
                    } else {
                        "Блик"
                    }
                    "doc_too_small" -> "Малый размер"
                    "too_dark" -> "Темно"
                    "too_bright" -> "Засвет"
                    "low_contrast" -> "Низкий контраст"
                    "extreme_perspective" -> "Сильный наклон"
                    else -> null
                } ?: continue
                if (seen.add(label)) {
                    chips += QualityChipData(label = label, ok = false)
                }
            }
        }
        return chips
    }

    /** Compact QualityNet v2 / QualityGate readout for Admin mode diagnostics. */
    fun formatQualityDiagnostics(gate: QualityGateResult?): String? {
        if (gate == null) return null
        val m = gate.metrics
        val blur = (m["qn_blur_risk"] as? Number)?.toDouble()
        val glare = (m["qn_glare_risk"] as? Number)?.toDouble()
        val gMax = (m["qn_glare_max"] as? Number)?.toDouble()
        val fGlare = (m["field_glare_max"] as? Number)?.toDouble()
        val fClip = (m["field_clip248_max"] as? Number)?.toDouble()
        val spot = (m["specular_spot_frac"] as? Number)?.toDouble()
        val spotDiff = (m["specular_spot_diff"] as? Number)?.toDouble()
        val pMed = (m["photo_median"] as? Number)?.toDouble()
        val missing = (m["glare_missing_fields"] as? List<*>)
            ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
            ?: emptyList()
        val parts = ArrayList<String>()
        parts += "QualityGate=${gate.status}"
        if (blur != null) parts += String.format(java.util.Locale.US, "blur=%.2f", blur)
        if (glare != null && gMax != null) {
            parts += String.format(java.util.Locale.US, "glare=%.2f(max %.2f)", glare, gMax)
        }
        if (fGlare != null) parts += String.format(java.util.Locale.US, "fGlare=%.2f", fGlare)
        if (fClip != null) parts += String.format(java.util.Locale.US, "fClip=%.2f", fClip)
        if (spot != null && spot > 0.0) {
            val diffTxt = if (spotDiff != null) String.format(java.util.Locale.US, "/d%.0f", spotDiff) else ""
            parts += String.format(java.util.Locale.US, "spot=%.2f%%%s", spot * 100.0, diffTxt)
        }
        if (pMed != null) parts += String.format(java.util.Locale.US, "med=%.0f", pMed)
        if (missing.isNotEmpty()) parts += "miss=${missing.joinToString(",") { fieldLabel(it) }}"
        return parts.joinToString(" · ")
    }

    /** Legacy map overload retained for backward compatibility; never surfaces uncalibrated models-v4 flags. */
    fun buildQualityChips(quality: Map<String, String>): List<QualityChipData> = emptyList()

    fun verdictSummary(verdict: FieldVerdict?, fieldKey: String = ""): Pair<String, String?>? {
        if (verdict == null) return null
        return when (verdict.status) {
            FieldChecks.VERIFIED -> "Проверено" to null
            FieldChecks.MISMATCH -> {
                val failed = verdict.checks.firstOrNull { it.result != "ok" }
                val hint = when {
                    failed == null -> "Проверьте значение"
                    failed.id == "MRZ-1" -> "Ошибка контрольной цифры MRZ"
                    failed.id == "MRZ-9" -> "Нарушен формат или длина строки MRZ"
                    failed.id.startsWith("MRZ") ->
                        if (fieldKey == "MRZ") "Проверьте чтение строки MRZ"
                        else failed.reference?.let { "Не совпало с MRZ ($it)" } ?: "Не совпало с MRZ"
                    failed.id.startsWith("SNILS") -> "Ошибка контрольного числа"
                    failed.id == "INN-2" -> "Ошибка контрольных цифр ИНН"
                    failed.id == "INN-1" -> "ИНН должен содержать 12 цифр"
                    failed.id == "VISA-1" -> "Ошибка контрольной цифры MRZ визы"
                    failed.id == "VISA-6" -> "Дата въезда позже даты выезда"
                    failed.id.startsWith("VISA") ->
                        failed.reference?.let { "Не совпало с MRZ ($it)" } ?: "Не совпало с MRZ"
                    failed.id.startsWith("DATE") -> "Проверьте формат или порядок дат"
                    else -> "Проверьте формат (${failed.id})"
                }
                "Проверьте" to hint
            }
            else -> null
        }
    }

    fun buildFormattedText(
        docType: String,
        fields: Map<String, String>,
        linkedDocType: String? = null,
    ): String {
        val sb = StringBuilder()
        sb.appendLine(linkedDocTitle(docType, linkedDocType))
        for (k in sortFieldKeys(fields.keys)) {
            val v = fields[k]?.trim().orEmpty()
            if (v.isEmpty()) continue
            sb.appendLine("${fieldLabel(k, docType)}: $v")
        }
        return sb.toString().trim()
    }

    fun buildJsonText(
        docType: String,
        fields: Map<String, String>,
        linkedDocType: String? = null,
        licenceNumberMatch: String? = null,
    ): String = buildJsonExport(docType, fields, linkedDocType, licenceNumberMatch)

    fun buildJsonExport(
        docType: String,
        fields: Map<String, String>,
        linkedDocType: String? = null,
        licenceNumberMatch: String? = null,
    ): String {
        val content = LinkedHashMap<String, JsonPrimitive>()
        content["doc_type"] = JsonPrimitive(docType)
        if (!linkedDocType.isNullOrBlank()) {
            content["linked_doc_type"] = JsonPrimitive(linkedDocType)
            if (!licenceNumberMatch.isNullOrBlank()) {
                content["licence_number_match"] = JsonPrimitive(licenceNumberMatch)
            }
        }
        for (k in sortFieldKeys(fields.keys)) {
            val v = fields[k] ?: continue
            content[k] = JsonPrimitive(v)
        }
        return prettyJson.encodeToString(JsonObject.serializer(), JsonObject(content))
    }

    fun buildCopyPresets(
        docType: String,
        fields: Map<String, String>,
        normalizedDates: Map<String, String>,
        linkedDocType: String? = null,
        licenceNumberMatch: String? = null,
    ): List<CopyPreset> {
        val presets = mutableListOf<CopyPreset>()

        val fioRu = listOfNotNull(
            fields["Last_name_ru"]?.trim()?.takeIf { it.isNotEmpty() },
            fields["First_name_ru"]?.trim()?.takeIf { it.isNotEmpty() },
            fields["Middle_name_ru"]?.trim()?.takeIf { it.isNotEmpty() },
        ).joinToString(" ")

        val fioEn = listOfNotNull(
            fields["Last_name_en"]?.trim()?.takeIf { it.isNotEmpty() },
            fields["First_name_en"]?.trim()?.takeIf { it.isNotEmpty() },
        ).joinToString(" ")

        if (fioRu.isNotEmpty()) {
            presets += CopyPreset("fio", "ФИО", fioRu)
        } else if (fioEn.isNotEmpty()) {
            presets += CopyPreset("fio_en", "ФИО (лат.)", fioEn)
        }

        val num = fields["Licence_number"]?.trim().orEmpty()
        if (num.isNotEmpty()) {
            val label = when {
                docType.startsWith("SNILS") -> "Номер СНИЛС"
                docType.startsWith("INN", ignoreCase = true) -> "ИНН"
                docType.startsWith("VISARUS", ignoreCase = true) -> "Номер паспорта"
                docType.startsWith("DL") -> "Номер ВУ"
                else -> "Серия и номер"
            }
            presets += CopyPreset("num", label, num)
        }

        if (docType.startsWith("VISARUS", ignoreCase = true)) {
            fields["Visa_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("visa_num", "Номер визы", it)
            }
        }

        if (docType.startsWith("INTPASSPORT") && !docType.startsWith("INTPASSPORTADDR")) {
            val lines = mutableListOf<String>()
            if (fioRu.isNotEmpty()) lines += fioRu
            val dob = normalizedDates["Birth_date"] ?: fields["Birth_date"]
            if (!dob.isNullOrBlank()) lines += "Дата рождения: $dob"
            if (num.isNotEmpty()) lines += "Паспорт: $num"
            val org = fields["Issue_organization_ru"]?.trim().orEmpty()
            val issDate = normalizedDates["Issue_date"] ?: fields["Issue_date"]
            val code = fields["Issue_organisation_code"]?.trim().orEmpty()
            val issued = buildString {
                if (org.isNotEmpty()) append("Выдан: $org")
                if (!issDate.isNullOrBlank()) {
                    if (isNotEmpty()) append(", ")
                    append(issDate)
                }
                if (code.isNotEmpty()) {
                    if (isNotEmpty()) append(", ")
                    append("код $code")
                }
            }
            if (issued.isNotEmpty()) lines += issued
            if (lines.size >= 2) {
                presets += CopyPreset("form_block", "Для анкеты", lines.joinToString("\n"))
            }
        }

        if (docType.startsWith("STS")) {
            fields["Reg_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("reg", "Госномер", it)
            }
            fields["VIN"]?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("vin", "VIN", it)
            }
            val summary = listOfNotNull(
                fields["Vehicle_make_ru"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "ТС: $it" },
                fields["Reg_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "Госномер: $it" },
                fields["VIN"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "VIN: $it" },
                num.takeIf { it.isNotEmpty() }?.let { "СТС: $it" },
            ).joinToString("\n")
            if (summary.isNotEmpty()) {
                presets += CopyPreset("sts_short", "СТС кратко", summary)
            }
        }

        if (docType.startsWith("DL")) {
            fields["Driver_class"]?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("cats", "Категории", it)
            }
        }

        val isAddrStandalone = docType.startsWith("INTPASSPORTADDR")
        val hasLinkedAddr = linkedDocType?.startsWith("INTPASSPORTADDR") == true
        if (isAddrStandalone || hasLinkedAddr) {
            val fullAddr = listOfNotNull(
                fields["Address"]?.replace('\n', ' ')?.trim()?.takeIf { it.isNotEmpty() },
                fields["House_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "д. $it" },
                fields["Korp_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "корп. $it" },
                fields["Apartment_number"]?.trim()?.takeIf { it.isNotEmpty() }?.let { "кв. $it" },
            ).joinToString(", ")
            if (fullAddr.isNotEmpty()) {
                presets += CopyPreset("full_addr", "Полный адрес", fullAddr)
            }
            (normalizedDates["Reg_date"] ?: fields["Reg_date"])?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("reg_date", "Дата регистрации", it)
            }
            val regCode = if (isAddrStandalone) fields["Issue_organisation_code"] else fields["Reg_organisation_code"]
            regCode?.trim()?.takeIf { it.isNotEmpty() }?.let {
                presets += CopyPreset("reg_code", "Код подразделения", it)
            }
        }

        val allText = buildFormattedText(docType, fields, linkedDocType)
        if (allText.isNotEmpty()) {
            presets += CopyPreset("all", "Всё текстом", allText)
            presets += CopyPreset("json", "JSON", buildJsonExport(docType, fields, linkedDocType, licenceNumberMatch))
        }
        return presets
    }
}
