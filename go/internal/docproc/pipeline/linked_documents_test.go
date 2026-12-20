package pipeline

import (
	"testing"
)

func TestDocSideFamilyAndCompanion(t *testing.T) {
	familyCases := []struct {
		in   string
		want string
	}{
		{"INTPASSPORT_1997", "INTPASSPORT"},
		{"INTPASSPORT_2011", "INTPASSPORT"},
		{"intpassport_2011", "INTPASSPORT"},
		{"INTPASSPORTADDR_ALL", "INTPASSPORTADDR"},
		{"DL_2011", "DL"},
		{"DL_2020", "DL"},
		{"DLBACK_ALL", "DLBACK"},
		{"STS_1996", "STS"},
		{"STS_2019", "STS"},
		{"STSBACK_1996", "STSBACK"},
		{"STSBACK_2019", "STSBACK"},
		{"SNILS_1996", ""},
		{"EXTPASSPORT_2003", ""},
		{"NONE", ""},
		{"", ""},
	}
	for _, tc := range familyCases {
		if got := DocSideFamily(tc.in); got != tc.want {
			t.Errorf("DocSideFamily(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	companionCases := []struct {
		in   string
		want string
	}{
		{"INTPASSPORT_2011", "INTPASSPORTADDR"},
		{"INTPASSPORT", "INTPASSPORTADDR"},
		{"INTPASSPORTADDR_ALL", "INTPASSPORT"},
		{"DL_2020", "DLBACK"},
		{"DLBACK_ALL", "DL"},
		{"STS_2019", "STSBACK"},
		{"STSBACK_1996", "STS"},
		{"SNILS_1996", ""},
		{"NONE", ""},
	}
	for _, tc := range companionCases {
		if got := CompanionFamily(tc.in); got != tc.want {
			t.Errorf("CompanionFamily(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestCanLinkDocTypes(t *testing.T) {
	cases := []struct {
		a, b string
		want bool
	}{
		// All 3 valid pairs in both orders
		{"INTPASSPORT_1997", "INTPASSPORTADDR_ALL", true},
		{"INTPASSPORTADDR_ALL", "INTPASSPORT_2011", true},
		{"DL_2011", "DLBACK_ALL", true},
		{"DLBACK_ALL", "DL_2020", true},
		{"STS_1996", "STSBACK_1996", true},
		{"STSBACK_2019", "STS_2019", true},
		// Invalid pairs
		{"INTPASSPORT_2011", "SNILS_1996", false},
		{"DL_2020", "DL_2011", false},
		{"STS_2019", "DLBACK_ALL", false},
		{"INTPASSPORT_2011", "INTPASSPORT_1997", false},
		{"NONE", "NONE", false},
		{"NONE", "DLBACK_ALL", false},
		{"", "STS_2019", false},
	}
	for _, tc := range cases {
		if got := CanLinkDocTypes(tc.a, tc.b); got != tc.want {
			t.Errorf("CanLinkDocTypes(%q, %q) = %v, want %v", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestMergeLinkedResultsValidationErrors(t *testing.T) {
	valid := &Results{DocType: "INTPASSPORT_2011", DocConfidence: 0.9}
	if _, err := MergeLinkedResults(nil, valid); err == nil {
		t.Fatal("expected error when first result is nil")
	}
	if _, err := MergeLinkedResults(valid, nil); err == nil {
		t.Fatal("expected error when second result is nil")
	}
	if _, err := MergeLinkedResults(valid, &Results{DocType: "SNILS_1996"}); err == nil {
		t.Fatal("expected error for incompatible document types")
	}
}

func TestMergeLinkedResultsCanonicalOrderAndPassportRegFields(t *testing.T) {
	// Secondary scanned first: INTPASSPORTADDR_ALL before INTPASSPORT_2011
	addrRef := "770-001"
	addr := &Results{
		DocType:       "INTPASSPORTADDR_ALL",
		DocConfidence: 0.88,
		Ocr: map[string]string{
			"Issue_organization_ru":   "ТП УФМС РЕГИСТРАЦИИ",
			"Issue_organisation_code": "770-999",
			"Reg_address":             "г. Москва, ул. Ленина, д. 1",
			"Last_name_ru":            "ИВАНОВ-ОШИБКА",
		},
		OcrNormalized: map[string]string{
			"Registration_date": "15.03.2021",
			"Birth_date":        "01.01.1999",
		},
		FieldChecks: map[string]FieldVerdict{
			"Issue_organisation_code": {
				Status: FieldVerified,
				Checks: []FieldCheck{{ID: "REG-1", Kind: CheckConfirming, Result: "ok", Reference: &addrRef}},
				Notes:  []FieldNote{{ID: "N1", Text: "stamp"}},
			},
			"Reg_address": {
				Status: FieldUnchecked,
				Checks: []FieldCheck{},
				Notes:  []FieldNote{},
			},
		},
	}

	passport := &Results{
		DocType:       "INTPASSPORT_2011",
		DocConfidence: 0.97,
		Ocr: map[string]string{
			"Issue_organization_ru":   "ГУ МВД РОССИИ ПО Г. МОСКВЕ",
			"Issue_organisation_code": "770-001",
			"Last_name_ru":            "ИВАНОВ",
			"Reg_address":             "",
		},
		OcrNormalized: map[string]string{
			"Birth_date": "12.04.1990",
		},
		FieldChecks: map[string]FieldVerdict{
			"Issue_organisation_code": {
				Status: FieldVerified,
				Checks: []FieldCheck{{ID: "PASS-4", Kind: CheckConfirming, Result: "ok"}},
				Notes:  []FieldNote{},
			},
		},
	}

	res, err := MergeLinkedResults(addr, passport)
	if err != nil {
		t.Fatalf("MergeLinkedResults failed: %v", err)
	}
	if res.PrimaryDocType != "INTPASSPORT_2011" || res.SecondaryDocType != "INTPASSPORTADDR_ALL" {
		t.Fatalf("unexpected canonical order: primary=%q secondary=%q", res.PrimaryDocType, res.SecondaryDocType)
	}
	if res.PrimaryConfidence != 0.97 || res.SecondaryConfidence != 0.88 {
		t.Fatalf("unexpected confidences: primary=%v secondary=%v", res.PrimaryConfidence, res.SecondaryConfidence)
	}
	if res.Fields["Issue_organization_ru"] != "ГУ МВД РОССИИ ПО Г. МОСКВЕ" {
		t.Errorf("Issue_organization_ru clobbered: %q", res.Fields["Issue_organization_ru"])
	}
	if res.Fields["Issue_organisation_code"] != "770-001" {
		t.Errorf("Issue_organisation_code clobbered: %q", res.Fields["Issue_organisation_code"])
	}
	if res.Fields["Reg_organization_ru"] != "ТП УФМС РЕГИСТРАЦИИ" {
		t.Errorf("Reg_organization_ru = %q, want %q", res.Fields["Reg_organization_ru"], "ТП УФМС РЕГИСТРАЦИИ")
	}
	if res.Fields["Reg_organisation_code"] != "770-999" {
		t.Errorf("Reg_organisation_code = %q, want %q", res.Fields["Reg_organisation_code"], "770-999")
	}
	if res.Fields["Last_name_ru"] != "ИВАНОВ" {
		t.Errorf("primary Last_name_ru clobbered: %q", res.Fields["Last_name_ru"])
	}
	if res.Fields["Reg_address"] != "г. Москва, ул. Ленина, д. 1" {
		t.Errorf("blank primary Reg_address not filled from secondary: %q", res.Fields["Reg_address"])
	}
	if res.NormalizedDates["Birth_date"] != "12.04.1990" {
		t.Errorf("primary normalized Birth_date clobbered: %q", res.NormalizedDates["Birth_date"])
	}
	if res.NormalizedDates["Registration_date"] != "15.03.2021" {
		t.Errorf("Registration_date missing from NormalizedDates: %q", res.NormalizedDates["Registration_date"])
	}
	if res.FieldChecks["Issue_organisation_code"].Checks[0].ID != "PASS-4" {
		t.Errorf("primary FieldChecks clobbered: %+v", res.FieldChecks["Issue_organisation_code"])
	}
	if res.FieldChecks["Reg_organisation_code"].Checks[0].ID != "REG-1" {
		t.Errorf("secondary Issue_organisation_code check not mapped to Reg_organisation_code: %+v", res.FieldChecks["Reg_organisation_code"])
	}
	if res.LicenceNumberMatch != CrossCheckNotApplicable {
		t.Errorf("INTPASSPORT LicenceNumberMatch = %q, want %q", res.LicenceNumberMatch, CrossCheckNotApplicable)
	}
	if _, ok := res.FieldChecks["Reg_address"]; !ok {
		t.Errorf("expected Reg_address check from secondary")
	}

	// Ensure even when primary Issue_organization_* are empty, secondary stamp does NOT fill them.
	emptyPassport := &Results{
		DocType: "INTPASSPORT_1997",
		Ocr:     map[string]string{},
	}
	resEmpty, err := MergeLinkedResults(emptyPassport, addr)
	if err != nil {
		t.Fatalf("MergeLinkedResults(emptyPassport, addr) failed: %v", err)
	}
	if resEmpty.Fields["Issue_organization_ru"] != "" || resEmpty.Fields["Issue_organisation_code"] != "" {
		t.Errorf("registration stamp leaked into Issue_organization_*: %+v", resEmpty.Fields)
	}
	if resEmpty.Fields["Reg_organization_ru"] != "ТП УФМС РЕГИСТРАЦИИ" || resEmpty.Fields["Reg_organisation_code"] != "770-999" {
		t.Errorf("registration stamp not mapped to Reg_organization_*: %+v", resEmpty.Fields)
	}
}

func TestMergeLinkedResultsLicenceNumberMatchAndLeasing(t *testing.T) {
	// DL matched (spaces/hyphens normalized)
	dlFront := &Results{
		DocType:       "DL_2020",
		DocConfidence: 0.95,
		Ocr:           map[string]string{"Licence_number": "99 05 123456"},
	}
	dlBack := &Results{
		DocType:       "DLBACK_ALL",
		DocConfidence: 0.91,
		Ocr:           map[string]string{"Licence_number": "9905-123456"},
	}
	gotDLMatch, err := MergeLinkedResults(dlBack, dlFront)
	if err != nil {
		t.Fatalf("DL match merge failed: %v", err)
	}
	if gotDLMatch.PrimaryDocType != "DL_2020" || gotDLMatch.SecondaryDocType != "DLBACK_ALL" {
		t.Errorf("unexpected DL order: %q / %q", gotDLMatch.PrimaryDocType, gotDLMatch.SecondaryDocType)
	}
	if gotDLMatch.LicenceNumberMatch != CrossCheckMatched {
		t.Errorf("DL LicenceNumberMatch = %q, want %q", gotDLMatch.LicenceNumberMatch, CrossCheckMatched)
	}
	if gotDLMatch.PrimaryLicenceNumber != "99 05 123456" || gotDLMatch.SecondaryLicenceNumber != "9905-123456" {
		t.Errorf("unexpected DL licence numbers: %q / %q", gotDLMatch.PrimaryLicenceNumber, gotDLMatch.SecondaryLicenceNumber)
	}

	// DL mismatch
	gotDLMismatch, err := MergeLinkedResults(dlFront, &Results{
		DocType: "DLBACK_ALL",
		Ocr:     map[string]string{"Licence_number": "99 05 654321"},
	})
	if err != nil {
		t.Fatalf("DL mismatch merge failed: %v", err)
	}
	if gotDLMismatch.LicenceNumberMatch != CrossCheckMismatch {
		t.Errorf("DL LicenceNumberMatch = %q, want %q", gotDLMismatch.LicenceNumberMatch, CrossCheckMismatch)
	}

	// DL not_applicable (missing back licence number)
	gotDLNA, err := MergeLinkedResults(dlFront, &Results{
		DocType: "DLBACK_ALL",
		Ocr:     map[string]string{},
	})
	if err != nil {
		t.Fatalf("DL na merge failed: %v", err)
	}
	if gotDLNA.LicenceNumberMatch != CrossCheckNotApplicable {
		t.Errorf("DL LicenceNumberMatch = %q, want %q", gotDLNA.LicenceNumberMatch, CrossCheckNotApplicable)
	}

	// STS matched with Cyrillic/Latin homoglyphs + Leasing OR-merge (false || true -> true)
	stsFront := &Results{
		DocType: "STS_2019",
		Ocr:     map[string]string{"Licence_number": "99 АЕ 123456"}, // Cyrillic АЕ
		Leasing: map[string]any{"leasing": false},
	}
	stsBack := &Results{
		DocType: "STSBACK_2019",
		Ocr:     map[string]string{"Licence_number": "99ae-123456"}, // Latin ae
		Leasing: map[string]any{"leasing": true},
	}
	gotSTS, err := MergeLinkedResults(stsBack, stsFront)
	if err != nil {
		t.Fatalf("STS merge failed: %v", err)
	}
	if gotSTS.PrimaryDocType != "STS_2019" || gotSTS.SecondaryDocType != "STSBACK_2019" {
		t.Errorf("unexpected STS order: %q / %q", gotSTS.PrimaryDocType, gotSTS.SecondaryDocType)
	}
	if gotSTS.LicenceNumberMatch != CrossCheckMatched {
		t.Errorf("STS homoglyph LicenceNumberMatch = %q, want %q", gotSTS.LicenceNumberMatch, CrossCheckMatched)
	}
	if !gotSTS.Leasing["leasing"] {
		t.Errorf("expected Leasing[leasing]=true via OR-merge, got %+v", gotSTS.Leasing)
	}

	// STS mismatch + Leasing OR-merge (true || nil -> true)
	gotSTSMismatch, err := MergeLinkedResults(
		&Results{
			DocType: "STS_1996",
			Ocr:     map[string]string{"Licence_number": "77 ВА 111111"},
			Leasing: map[string]any{"leasing": true},
		},
		&Results{
			DocType: "STSBACK_1996",
			Ocr:     map[string]string{"Licence_number": "77 BA 222222"},
		},
	)
	if err != nil {
		t.Fatalf("STS mismatch merge failed: %v", err)
	}
	if gotSTSMismatch.LicenceNumberMatch != CrossCheckMismatch {
		t.Errorf("STS LicenceNumberMatch = %q, want %q", gotSTSMismatch.LicenceNumberMatch, CrossCheckMismatch)
	}
	if !gotSTSMismatch.Leasing["leasing"] {
		t.Errorf("expected Leasing[leasing]=true when primary is true, got %+v", gotSTSMismatch.Leasing)
	}

	// STS not_applicable (one side missing) + both false/nil
	gotSTSNA, err := MergeLinkedResults(
		&Results{
			DocType: "STS_2019",
			Ocr:     map[string]string{"Licence_number": "77 BA 111111"},
		},
		&Results{
			DocType: "STSBACK_2019",
			Ocr:     map[string]string{"Licence_number": "   "},
		},
	)
	if err != nil {
		t.Fatalf("STS na merge failed: %v", err)
	}
	if gotSTSNA.LicenceNumberMatch != CrossCheckNotApplicable {
		t.Errorf("STS LicenceNumberMatch = %q, want %q", gotSTSNA.LicenceNumberMatch, CrossCheckNotApplicable)
	}
	if gotSTSNA.Leasing["leasing"] {
		t.Errorf("expected Leasing[leasing]=false when neither side has leasing, got %+v", gotSTSNA.Leasing)
	}
}
