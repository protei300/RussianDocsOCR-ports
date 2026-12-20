package pipeline

import (
	"fmt"
	"strings"
	"unicode"
)

// CrossCheckStatus represents the outcome of a cross-side consistency check.
type CrossCheckStatus = string

const (
	CrossCheckMatched       CrossCheckStatus = "matched"
	CrossCheckMismatch      CrossCheckStatus = "mismatch"
	CrossCheckNotApplicable CrossCheckStatus = "not_applicable"
)

// LinkedDocumentResult is the merged view of two companion sides of the same document
// (INTPASSPORT + INTPASSPORTADDR, DL + DLBACK, or STS + STSBACK).
type LinkedDocumentResult struct {
	PrimaryDocType         string                  `json:"primary_doc_type"`
	SecondaryDocType       string                  `json:"secondary_doc_type"`
	PrimaryConfidence      float64                 `json:"primary_confidence"`
	SecondaryConfidence    float64                 `json:"secondary_confidence"`
	Fields                 map[string]string       `json:"fields"`
	NormalizedDates        map[string]string       `json:"normalized_dates,omitempty"`
	FieldChecks            map[string]FieldVerdict `json:"field_checks,omitempty"`
	Leasing                map[string]bool         `json:"leasing,omitempty"`
	LicenceNumberMatch     string                  `json:"licence_number_match"`
	PrimaryLicenceNumber   string                  `json:"primary_licence_number,omitempty"`
	SecondaryLicenceNumber string                  `json:"secondary_licence_number,omitempty"`
}

// DocSideFamily normalizes a concrete document type label (or family name) into its
// multi-side family identifier, or "" when the type does not participate in side linking.
func DocSideFamily(docType string) string {
	label := strings.ToUpper(strings.TrimSpace(docType))
	switch {
	case strings.HasPrefix(label, "INTPASSPORTADDR"):
		return "INTPASSPORTADDR"
	case label == "INTPASSPORT" || strings.HasPrefix(label, "INTPASSPORT_"):
		return "INTPASSPORT"
	case strings.HasPrefix(label, "DLBACK"):
		return "DLBACK"
	case label == "DL" || strings.HasPrefix(label, "DL_"):
		return "DL"
	case strings.HasPrefix(label, "STSBACK"):
		return "STSBACK"
	case label == "STS" || strings.HasPrefix(label, "STS_"):
		return "STS"
	default:
		return ""
	}
}

// CompanionFamily returns the opposite side's family identifier for a linkable document type
// (or family name), or "" if the type has no companion side.
func CompanionFamily(docType string) string {
	switch DocSideFamily(docType) {
	case "INTPASSPORT":
		return "INTPASSPORTADDR"
	case "INTPASSPORTADDR":
		return "INTPASSPORT"
	case "DL":
		return "DLBACK"
	case "DLBACK":
		return "DL"
	case "STS":
		return "STSBACK"
	case "STSBACK":
		return "STS"
	default:
		return ""
	}
}

// CanLinkDocTypes reports whether docTypeA and docTypeB are complementary sides of the same
// multi-side document family.
func CanLinkDocTypes(docTypeA, docTypeB string) bool {
	companion := CompanionFamily(docTypeA)
	return companion != "" && companion == DocSideFamily(docTypeB)
}

func isPrimarySideFamily(family string) bool {
	return family == "INTPASSPORT" || family == "DL" || family == "STS"
}

var cyrillicHomoglyphs = map[rune]rune{
	'А': 'A',
	'В': 'B',
	'Е': 'E',
	'К': 'K',
	'М': 'M',
	'Н': 'H',
	'О': 'O',
	'Р': 'P',
	'С': 'C',
	'Т': 'T',
	'У': 'Y',
	'Х': 'X',
}

// normalizeLicenceNumber strips separators/whitespace, uppercases, transliterates Cyrillic
// homoglyphs to Latin equivalents, and retains only alphanumeric/letter runes.
func normalizeLicenceNumber(raw string) string {
	var b strings.Builder
	for _, r := range strings.ToUpper(strings.TrimSpace(raw)) {
		if lat, ok := cyrillicHomoglyphs[r]; ok {
			r = lat
		}
		if (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || unicode.IsLetter(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func cloneFieldVerdict(v FieldVerdict) FieldVerdict {
	checks := make([]FieldCheck, len(v.Checks))
	for i, c := range v.Checks {
		cp := c
		if c.Reference != nil {
			ref := *c.Reference
			cp.Reference = &ref
		}
		checks[i] = cp
	}
	notes := make([]FieldNote, len(v.Notes))
	copy(notes, v.Notes)
	return FieldVerdict{
		Status: v.Status,
		Checks: checks,
		Notes:  notes,
	}
}

func mergeLeasingMaps(primary, secondary map[string]any) map[string]bool {
	if len(primary) == 0 && len(secondary) == 0 {
		return nil
	}
	out := make(map[string]bool)
	apply := func(src map[string]any) {
		for k, v := range src {
			b, ok := v.(bool)
			if !ok {
				continue
			}
			if cur, exists := out[k]; exists {
				out[k] = cur || b
			} else {
				out[k] = b
			}
		}
	}
	apply(primary)
	apply(secondary)
	if len(out) == 0 {
		return nil
	}
	return out
}

func mapSecondaryFieldKey(primaryFamily, secondaryFamily, key string) string {
	if primaryFamily == "INTPASSPORT" && secondaryFamily == "INTPASSPORTADDR" {
		switch key {
		case "Issue_organization_ru":
			return "Reg_organization_ru"
		case "Issue_organisation_code":
			return "Reg_organisation_code"
		}
	}
	return key
}

// MergeLinkedResults validates and merges two complementary document side Results into a
// canonical LinkedDocumentResult where the main side (INTPASSPORT, DL, STS) is always Primary.
func MergeLinkedResults(a, b *Results) (*LinkedDocumentResult, error) {
	if a == nil || b == nil {
		return nil, fmt.Errorf("cannot link documents: both results must be non-nil")
	}
	if !CanLinkDocTypes(a.DocType, b.DocType) {
		return nil, fmt.Errorf("cannot link incompatible document types %q and %q", a.DocType, b.DocType)
	}

	primary, secondary := a, b
	if !isPrimarySideFamily(DocSideFamily(a.DocType)) {
		primary, secondary = b, a
	}

	primaryFamily := DocSideFamily(primary.DocType)
	secondaryFamily := DocSideFamily(secondary.DocType)

	fields := make(map[string]string, len(primary.Ocr)+len(secondary.Ocr))
	for k, v := range primary.Ocr {
		fields[k] = v
	}
	filledFromSecondary := make(map[string]bool)
	for k, v := range secondary.Ocr {
		targetKey := mapSecondaryFieldKey(primaryFamily, secondaryFamily, k)
		if targetKey != k && strings.TrimSpace(secondary.Ocr[targetKey]) != "" {
			continue
		}
		if strings.TrimSpace(fields[targetKey]) == "" && strings.TrimSpace(v) != "" {
			fields[targetKey] = v
			filledFromSecondary[targetKey] = true
		}
	}

	normDates := make(map[string]string, len(primary.OcrNormalized)+len(secondary.OcrNormalized))
	for k, v := range primary.OcrNormalized {
		normDates[k] = v
	}
	for k, v := range secondary.OcrNormalized {
		targetKey := mapSecondaryFieldKey(primaryFamily, secondaryFamily, k)
		if targetKey != k && strings.TrimSpace(secondary.OcrNormalized[targetKey]) != "" {
			continue
		}
		if strings.TrimSpace(normDates[targetKey]) == "" && strings.TrimSpace(v) != "" {
			normDates[targetKey] = v
		}
	}

	fieldChecks := make(map[string]FieldVerdict, len(primary.FieldChecks)+len(secondary.FieldChecks))
	for k, v := range primary.FieldChecks {
		fieldChecks[k] = cloneFieldVerdict(v)
	}
	for k, v := range secondary.FieldChecks {
		targetKey := mapSecondaryFieldKey(primaryFamily, secondaryFamily, k)
		if targetKey != k {
			if _, hasDirect := secondary.FieldChecks[targetKey]; hasDirect {
				continue
			}
		}
		if _, exists := fieldChecks[targetKey]; !exists || filledFromSecondary[targetKey] {
			fieldChecks[targetKey] = cloneFieldVerdict(v)
		}
	}

	primaryLicence := strings.TrimSpace(primary.Ocr["Licence_number"])
	secondaryLicence := strings.TrimSpace(secondary.Ocr["Licence_number"])
	licenceMatch := CrossCheckNotApplicable
	if (primaryFamily == "DL" && secondaryFamily == "DLBACK") ||
		(primaryFamily == "STS" && secondaryFamily == "STSBACK") {
		normPrimary := normalizeLicenceNumber(primaryLicence)
		normSecondary := normalizeLicenceNumber(secondaryLicence)
		if normPrimary != "" && normSecondary != "" {
			if normPrimary == normSecondary {
				licenceMatch = CrossCheckMatched
			} else {
				licenceMatch = CrossCheckMismatch
			}
		}
	}

	return &LinkedDocumentResult{
		PrimaryDocType:         primary.DocType,
		SecondaryDocType:       secondary.DocType,
		PrimaryConfidence:      primary.DocConfidence,
		SecondaryConfidence:    secondary.DocConfidence,
		Fields:                 fields,
		NormalizedDates:        normDates,
		FieldChecks:            fieldChecks,
		Leasing:                mergeLeasingMaps(primary.Leasing, secondary.Leasing),
		LicenceNumberMatch:     licenceMatch,
		PrimaryLicenceNumber:   primaryLicence,
		SecondaryLicenceNumber: secondaryLicence,
	}, nil
}
