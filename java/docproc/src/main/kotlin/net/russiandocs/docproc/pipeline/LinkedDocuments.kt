package net.russiandocs.docproc.pipeline

/**
 * Result of merging two complementary sides of a single document (e.g., passport spread +
 * registration page, or front + back of DL/STS).
 */
public data class LinkedDocumentMerge(
    val primaryDocType: String,
    val secondaryDocType: String,
    val fields: Map<String, String>,
    val normalized: Map<String, String>,
    val fieldChecks: Map<String, FieldVerdict>,
    val leasing: Map<String, Boolean>?,
    val licenceNumberMatch: String,
)

/**
 * Links and merges two separately scanned sides of one Russian document into a unified view.
 *
 * Supported pairs:
 * - `INTPASSPORT_*` <-> `INTPASSPORTADDR*`
 * - `DL_*` <-> `DLBACK*`
 * - `STS_*` <-> `STSBACK*`
 */
public object LinkedDocuments {

    public const val MATCH_MATCHED: String = "matched"
    public const val MATCH_MISMATCH: String = "mismatch"
    public const val MATCH_NOT_APPLICABLE: String = "not_applicable"

    private val CYRILLIC_TO_LATIN: Map<Char, Char> = mapOf(
        'А' to 'A',
        'В' to 'B',
        'Е' to 'E',
        'Ё' to 'E',
        'К' to 'K',
        'М' to 'M',
        'Н' to 'H',
        'О' to 'O',
        'Р' to 'P',
        'С' to 'C',
        'Т' to 'T',
        'У' to 'Y',
        'Х' to 'X',
    )

    public fun docSideFamily(docType: String): String {
        val t = docType.trim().uppercase()
        return when {
            t.startsWith("INTPASSPORTADDR") -> "INTPASSPORTADDR"
            t.startsWith("INTPASSPORT_") || t == "INTPASSPORT" -> "INTPASSPORT"
            t.startsWith("DLBACK") -> "DLBACK"
            t.startsWith("DL_") || t == "DL" -> "DL"
            t.startsWith("STSBACK") -> "STSBACK"
            t.startsWith("STS_") || t == "STS" -> "STS"
            else -> ""
        }
    }

    public fun companionFamily(docType: String): String = when (docSideFamily(docType)) {
        "INTPASSPORT" -> "INTPASSPORTADDR"
        "INTPASSPORTADDR" -> "INTPASSPORT"
        "DL" -> "DLBACK"
        "DLBACK" -> "DL"
        "STS" -> "STSBACK"
        "STSBACK" -> "STS"
        else -> ""
    }

    public fun canLink(docTypeA: String, docTypeB: String): Boolean {
        val companion = companionFamily(docTypeA)
        return companion.isNotEmpty() && companion == docSideFamily(docTypeB)
    }

    public fun isPrimarySide(docType: String): Boolean = when (docSideFamily(docType)) {
        "INTPASSPORT", "DL", "STS" -> true
        else -> false
    }

    /**
     * Normalizes a document series/number for cross-side comparison: uppercases, removes spaces,
     * hyphens, dots, and slashes, and folds Cyrillic homoglyphs to Latin.
     */
    public fun normalizeDocNumber(raw: String): String {
        if (raw.isEmpty()) return ""
        val sb = StringBuilder(raw.length)
        for (ch in raw.uppercase()) {
            if (ch.isWhitespace() || ch == '-' || ch == '–' || ch == '—' || ch == '.' || ch == '/' || ch == '\\') {
                continue
            }
            sb.append(CYRILLIC_TO_LATIN[ch] ?: ch)
        }
        return sb.toString()
    }

    public fun mergeMaps(
        primaryDocType: String,
        primaryFields: Map<String, String>,
        primaryNormalized: Map<String, String> = emptyMap(),
        primaryChecks: Map<String, FieldVerdict> = emptyMap(),
        primaryLeasing: Map<String, Boolean>? = null,
        secondaryDocType: String,
        secondaryFields: Map<String, String>,
        secondaryNormalized: Map<String, String> = emptyMap(),
        secondaryChecks: Map<String, FieldVerdict> = emptyMap(),
        secondaryLeasing: Map<String, Boolean>? = null,
    ): LinkedDocumentMerge {
        require(canLink(primaryDocType, secondaryDocType)) {
            "Cannot link incompatible document types: $primaryDocType and $secondaryDocType"
        }

        val swap = !isPrimarySide(primaryDocType) && isPrimarySide(secondaryDocType)
        val pDoc = if (swap) secondaryDocType else primaryDocType
        val pFields = if (swap) secondaryFields else primaryFields
        val pNorm = if (swap) secondaryNormalized else primaryNormalized
        val pChecks = if (swap) secondaryChecks else primaryChecks
        val pLeasing = if (swap) secondaryLeasing else primaryLeasing

        val sDoc = if (swap) primaryDocType else secondaryDocType
        val sFields = if (swap) primaryFields else secondaryFields
        val sNorm = if (swap) primaryNormalized else secondaryNormalized
        val sChecks = if (swap) primaryChecks else secondaryChecks
        val sLeasing = if (swap) primaryLeasing else secondaryLeasing

        val pFamily = docSideFamily(pDoc)
        val sFamily = docSideFamily(sDoc)
        val isPassportPair = pFamily == "INTPASSPORT" && sFamily == "INTPASSPORTADDR"

        fun mapSecondaryKey(key: String): String = when {
            isPassportPair && key == "Issue_organization_ru" -> "Reg_organization_ru"
            isPassportPair && key == "Issue_organisation_code" -> "Reg_organisation_code"
            else -> key
        }

        val mergedFields = LinkedHashMap<String, String>(pFields)
        for ((k, v) in sFields) {
            if (v.isBlank()) continue
            val targetKey = mapSecondaryKey(k)
            if (mergedFields[targetKey].isNullOrBlank()) {
                mergedFields[targetKey] = v
            }
        }

        val mergedNorm = LinkedHashMap<String, String>(pNorm)
        for ((k, v) in sNorm) {
            if (v.isBlank()) continue
            val targetKey = mapSecondaryKey(k)
            if (mergedNorm[targetKey].isNullOrBlank()) {
                mergedNorm[targetKey] = v
            }
        }

        val mergedChecks = LinkedHashMap<String, FieldVerdict>(pChecks)
        for ((k, v) in sChecks) {
            val targetKey = mapSecondaryKey(k)
            if (!mergedChecks.containsKey(targetKey)) {
                mergedChecks[targetKey] = v
            }
        }

        val mergedLeasing: Map<String, Boolean>? = when {
            pLeasing?.get("leasing") == true || sLeasing?.get("leasing") == true -> mapOf("leasing" to true)
            pLeasing != null -> LinkedHashMap(pLeasing)
            sLeasing != null -> LinkedHashMap(sLeasing)
            else -> null
        }

        val licenceNumberMatch = if (pFamily == "DL" || pFamily == "STS") {
            val pNum = normalizeDocNumber(pFields["Licence_number"].orEmpty())
            val sNum = normalizeDocNumber(sFields["Licence_number"].orEmpty())
            when {
                pNum.isEmpty() || sNum.isEmpty() -> MATCH_NOT_APPLICABLE
                pNum == sNum -> MATCH_MATCHED
                else -> MATCH_MISMATCH
            }
        } else {
            MATCH_NOT_APPLICABLE
        }

        return LinkedDocumentMerge(
            primaryDocType = pDoc,
            secondaryDocType = sDoc,
            fields = mergedFields,
            normalized = mergedNorm,
            fieldChecks = mergedChecks,
            leasing = mergedLeasing,
            licenceNumberMatch = licenceNumberMatch,
        )
    }

    public fun mergeResults(a: Results, b: Results): LinkedDocumentMerge = mergeMaps(
        primaryDocType = a.docType,
        primaryFields = a.ocr,
        primaryNormalized = a.ocrNormalized,
        primaryChecks = a.fieldChecks,
        primaryLeasing = a.leasing,
        secondaryDocType = b.docType,
        secondaryFields = b.ocr,
        secondaryNormalized = b.ocrNormalized,
        secondaryChecks = b.fieldChecks,
        secondaryLeasing = b.leasing,
    )
}
