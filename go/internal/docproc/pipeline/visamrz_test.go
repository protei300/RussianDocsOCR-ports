package pipeline

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

// Mirrors tests/test_visa_mrz.py and tests/test_visarus_support.py of the reference.
// Every zone here is fictitious: invented names and numbers, with check digits computed
// from the documented positions and pinned by a literal zone test.

var visaToday = time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)

func buildVisaZone(name, passport, nationality, birth, sex, invitation, visaID string) string {
	pad := func(s string, n int) string {
		if len(s) >= n {
			return s[:n]
		}
		return s + strings.Repeat("<", n-len(s))
	}
	digit := func(s string) int {
		d, ok := checkDigit([]rune(s))
		if !ok {
			panic("invalid MRZ payload in test helper: " + s)
		}
		return d
	}
	area := pad(name, 42)
	number := pad(passport, 12)
	invited := pad(invitation, 9)
	return fmt.Sprintf("V%s%d\n%s%d%s%s%d%s%s%d%s%d",
		area, digit(area),
		number, digit(number), nationality, birth, digit(birth), sex,
		invited, digit(invited), visaID, digit(visaID))
}

func defaultVisaZone() string {
	return buildVisaZone("OBRAZEC<<IM8", "E00000000", "CHN", "010190", "M", "", "D2P000000")
}

func defaultVisaPage() ocrMap {
	return ocrMap{
		"MRZ":            defaultVisaZone(),
		"Visa_number":    "Д2П000000",
		"Licence_number": "E00000000",
		"Citizenship":    "КИТАЙ",
		"Last_name_en":   "OBRAZETS",
		"First_name_en":  "IMIA",
		"Birth_date":     "01.01.1990",
		"Sex_en":         "МУЖ",
		"Stay_from":      "24.05.2025",
		"Stay_to":        "24.12.2025",
	}
}

// --- OCROptionsVISARUS & date normalization --------------------------------------------

func TestMakeOcrOptionsRoutesVisarusAll(t *testing.T) {
	wantSplit := []string{
		"Last_name_ru", "First_name_ru", "Last_name_en", "First_name_en",
		"Citizenship", "Visit_purpose", "Inviting_party",
	}
	wantExtra := []string{"Stay_from", "Stay_to"}
	wantEn := []string{
		"Last_name_en", "First_name_en", "Licence_number", "Issue_date",
		"Birth_date", "Stay_from", "Stay_to", "Invitation_number", "MRZ",
	}
	wantRu := []string{
		"Last_name_ru", "First_name_ru", "Citizenship", "Visa_number",
		"Sex_ru", "Visit_purpose", "Inviting_party",
	}

	for _, docType := range []string{"VISARUS_ALL", "VISARUS", "visarus_all"} {
		bare, _ := SplitDocType(docType)
		for _, probe := range []string{docType, bare} {
			opts := MakeOcrOptions(probe)
			if opts.HasAddress || opts.NeedsLicenceRotation {
				t.Errorf("%s: unexpected flags HasAddress=%v NeedsLicenceRotation=%v", probe, opts.HasAddress, opts.NeedsLicenceRotation)
			}
			if !reflect.DeepEqual(opts.NeededSplit, wantSplit) {
				t.Errorf("%s: NeededSplit = %v, want %v", probe, opts.NeededSplit, wantSplit)
			}
			if !reflect.DeepEqual(opts.ExtraDates, wantExtra) {
				t.Errorf("%s: ExtraDates = %v, want %v", probe, opts.ExtraDates, wantExtra)
			}
			if !reflect.DeepEqual(opts.EnFields, wantEn) {
				t.Errorf("%s: EnFields = %v, want %v", probe, opts.EnFields, wantEn)
			}
			if !reflect.DeepEqual(opts.RuFields, wantRu) {
				t.Errorf("%s: RuFields = %v, want %v", probe, opts.RuFields, wantRu)
			}
			// Explicit key invariants from issue #34.
			if !contains(opts.RuFields, "Visa_number") || opts.NeedsSplit("Visa_number") {
				t.Errorf("%s: Visa_number must be in RuFields and NOT in NeededSplit", probe)
			}
			if !contains(opts.EnFields, "Licence_number") || opts.NeedsSplit("Licence_number") {
				t.Errorf("%s: Licence_number must be in EnFields and NOT in NeededSplit", probe)
			}
			if !contains(opts.EnFields, "MRZ") || opts.NeedsSplit("MRZ") {
				t.Errorf("%s: MRZ must be in EnFields and NOT in NeededSplit", probe)
			}
		}
	}

	// Negative control: "visarus" in the middle must not match HasPrefix("visarus").
	if o := MakeOcrOptions("CUSTOM_VISARUS_ALL"); len(o.RuFields) != 0 || len(o.EnFields) != 0 || len(o.NeededSplit) != 0 {
		t.Errorf("non-prefix type must yield empty options, got %+v", o)
	}
}

func TestVisarusNormalizeDatesAndVisaDate(t *testing.T) {
	opts := MakeOcrOptions("VISARUS_ALL")

	// Four-digit Stay_from/Stay_to normalize via ExtraDates; 2-digit Stay dates stay unnormalized
	// in NormalizeDates (matching viewmodel.json), while VisaDate expands them for validation.
	ocr4 := ocrMap{"Birth_date": "01.01.1990", "Stay_from": "24.05.2025", "Stay_to": "24.12.2025"}
	got4 := NormalizeDates(ocr4, []string{"Birth_date", "Stay_from", "Stay_to"}, opts.ExtraDates...)
	want4 := map[string]string{
		"Birth_date": "01.01.1990",
		"Stay_from":  "24.05.2025",
		"Stay_to":    "24.12.2025",
	}
	if !reflect.DeepEqual(got4, want4) {
		t.Errorf("NormalizeDates(4-digit) = %v, want %v", got4, want4)
	}

	ocr2 := ocrMap{"Birth_date": "31.03.1997", "Issue_date": "28.04.25", "Stay_from": "12.05.25", "Stay_to": "11.06.25"}
	got2 := NormalizeDates(ocr2, []string{"Issue_date", "Stay_from", "Stay_to", "Birth_date"}, opts.ExtraDates...)
	want2 := map[string]string{"Birth_date": "31.03.1997"}
	if !reflect.DeepEqual(got2, want2) {
		t.Errorf("NormalizeDates(2-digit) = %v, want %v", got2, want2)
	}

	// VisaDate expands dd.mm.yy -> dd.mm.20yy only for Stay_from and Stay_to.
	if got := VisaDate("Stay_from", " 24.05.25 "); got != "24.05.2025" {
		t.Errorf("VisaDate(Stay_from, 24.05.25) = %q, want 24.05.2025", got)
	}
	if got := VisaDate("Stay_to", "11.06.25"); got != "11.06.2025" {
		t.Errorf("VisaDate(Stay_to, 11.06.25) = %q, want 11.06.2025", got)
	}
	if got := VisaDate("Stay_from", "24.05.2025"); got != "24.05.2025" {
		t.Errorf("VisaDate(4-digit) = %q, want unchanged", got)
	}
	// Negative controls: Birth_date and Issue_date are never expanded.
	if got := VisaDate("Birth_date", "01.01.90"); got != "01.01.90" {
		t.Errorf("VisaDate(Birth_date) = %q, want unchanged", got)
	}
	if got := VisaDate("Issue_date", "28.04.25"); got != "28.04.25" {
		t.Errorf("VisaDate(Issue_date) = %q, want unchanged", got)
	}
}

// --- Visa MRZ parser, check digits, repair, Cyrillic decoding --------------------------

func TestVisaLayoutPinnedByLiteralZone(t *testing.T) {
	literal := "VOBRAZEC<<IM8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<1\n" +
		"E00000000<<<8CHN0101907M<<<<<<<<<0D2P0000002"
	if got := defaultVisaZone(); got != literal {
		t.Fatalf("helper zone mismatch:\n got: %q\nwant: %q", got, literal)
	}
	res := ValidateVisaMrz(literal, visaToday)
	if !res.OK {
		t.Fatalf("ValidateVisaMrz(literal) not ok: %+v", res)
	}
	wantChecks := map[string]string{
		"name":              "ok",
		"passport_number":   "ok",
		"birth_date":        "ok",
		"invitation_number": "ok",
		"visa_id":           "ok",
	}
	if !reflect.DeepEqual(res.Checks, wantChecks) {
		t.Errorf("checks = %v, want %v", res.Checks, wantChecks)
	}
	if res.NameRepaired {
		t.Error("clean zone must not set NameRepaired")
	}
}

func TestParseVisaMrzFields(t *testing.T) {
	zone := buildVisaZone("OBRAZEC<<IM8", "E00000000", "CHN", "010190", "F", "2F0000001", "D2P000000")
	got := ParseVisaMrz(zone, visaToday)
	want := VisaMrzFields{
		DocumentType:     "V",
		Surname:          "OBRAZEC",
		GivenNames:       "IM8",
		SurnameRu:        "ОБРАЗЕЦ",
		GivenNamesRu:     "ИМЯ",
		PassportNumber:   "E00000000",
		Nationality:      "CHN",
		BirthDate:        "01.01.1990",
		Sex:              "F",
		InvitationNumber: "2F0000001",
		VisaID:           "D2P000000",
	}
	if got != want {
		t.Errorf("ParseVisaMrz:\n got: %+v\nwant: %+v", got, want)
	}
}

func TestVisaBirthDateIsDayFirst(t *testing.T) {
	if got := ParseVisaMrz(buildVisaZone("OBRAZEC<<IM8", "E00000000", "CHN", "310785", "M", "", "D2P000000"), visaToday).BirthDate; got != "31.07.1985" {
		t.Errorf("DDMMYY 310785 = %q, want 31.07.1985", got)
	}
	// YYMMDD (850731) is invalid as DDMMYY because day=85.
	if got := ParseVisaMrz(buildVisaZone("OBRAZEC<<IM8", "E00000000", "CHN", "850731", "M", "", "D2P000000"), visaToday).BirthDate; got != "" {
		t.Errorf("YYMMDD 850731 = %q, want empty", got)
	}
}

func TestVisaNamesDecodeToCyrillic(t *testing.T) {
	fields := ParseVisaMrz(buildVisaZone("47KIN9<<6L9VIRA<73ENOVNA", "E00000000", "CHN", "010190", "F", "", "D2P000000"), visaToday)
	if fields.SurnameRu != "ШЮКИНЬ" {
		t.Errorf("SurnameRu = %q, want ШЮКИНЬ", fields.SurnameRu)
	}
	if fields.GivenNamesRu != "ЭЛЬВИРА ЮЧЕНОВНА" {
		t.Errorf("GivenNamesRu = %q, want ЭЛЬВИРА ЮЧЕНОВНА", fields.GivenNamesRu)
	}
}

func TestVisaOneWrongCharacterFailsItsOwnDigitOnly(t *testing.T) {
	cases := []struct {
		line, pos int
		part      string
	}{
		{0, 2, "name"},
		{1, 1, "passport_number"},
		{1, 16, "birth_date"},
		{1, 24, "invitation_number"},
		{1, 40, "visa_id"},
	}
	for _, tc := range cases {
		lines := strings.Split(defaultVisaZone(), "\n")
		rs := []rune(lines[tc.line])
		if rs[tc.pos] != '7' {
			rs[tc.pos] = '7'
		} else {
			rs[tc.pos] = '8'
		}
		lines[tc.line] = string(rs)
		res := ValidateVisaMrz(strings.Join(lines, "\n"), visaToday)
		if res.OK {
			t.Errorf("%s: corrupted zone unexpectedly OK", tc.part)
		}
		var failed []string
		for k, v := range res.Checks {
			if v == "failed" {
				failed = append(failed, k)
			}
		}
		if !reflect.DeepEqual(failed, []string{tc.part}) {
			t.Errorf("%s: failed checks = %v, want [%s]", tc.part, failed, tc.part)
		}
	}
}

func TestVisaNameRepairOnlyWhenDigitProvesIt(t *testing.T) {
	misread := strings.Replace(defaultVisaZone(), "OBRAZEC<<IM8", "0BRAZEC<<1M8", 1)
	res := ValidateVisaMrz(misread, visaToday)
	if res.Checks["name"] != "failed" || res.OK {
		t.Errorf("repaired name must still fail raw check: ok=%v checks=%v", res.OK, res.Checks)
	}
	if !res.NameRepaired {
		t.Error("expected NameRepaired=true when 0/1 -> O/I restores check digit")
	}
	if res.Fields.Surname != "OBRAZEC" || res.Fields.GivenNames != "IM8" {
		t.Errorf("repaired fields = (%q, %q), want (OBRAZEC, IM8)", res.Fields.Surname, res.Fields.GivenNames)
	}
	if res.Fields.SurnameRu != "ОБРАЗЕЦ" || res.Fields.GivenNamesRu != "ИМЯ" {
		t.Errorf("repaired Cyrillic = (%q, %q), want (ОБРАЗЕЦ, ИМЯ)", res.Fields.SurnameRu, res.Fields.GivenNamesRu)
	}

	// Negative control: extra error (C -> K) makes 0/1 -> O/I not satisfy check digit.
	hopeless := strings.Replace(defaultVisaZone(), "OBRAZEC<<IM8", "0BRAZEK<<1M8", 1)
	res2 := ValidateVisaMrz(hopeless, visaToday)
	if res2.NameRepaired {
		t.Error("expected NameRepaired=false when check digit still fails")
	}
	if res2.Fields.Surname != "0BRAZEK" {
		t.Errorf("unrepaired surname = %q, want 0BRAZEK", res2.Fields.Surname)
	}
}

func TestVisaMalformedZoneErrors(t *testing.T) {
	visa := defaultVisaZone()
	cases := []struct {
		text, wantErr string
	}{
		{visa[:len(visa)-1], "line 2 malformed (len=43)"},
		{visa[1:], "line 1 malformed (len=43)"},
		{strings.Split(visa, "\n")[0], "expected 2 lines"},
		{"", "expected 2 lines"},
		{strings.Replace(visa, "OBRAZEC", "OBRA!EC", 1), "line 1 malformed (len=44)"},
	}
	for _, tc := range cases {
		res := ValidateVisaMrz(tc.text, visaToday)
		if res.OK {
			t.Errorf("%q: expected OK=false", tc.wantErr)
		}
		if res.Error != tc.wantErr {
			t.Errorf("error = %q, want %q", res.Error, tc.wantErr)
		}
	}
}

func TestIsVisaZoneDistinguishesRussianLayoutFromIcao(t *testing.T) {
	if !IsVisaZone(defaultVisaZone()) {
		t.Error("Russian visa zone must be recognized")
	}
	if !IsVisaZone(buildVisaZone("NUSA<<IM8", "E00000000", "CHN", "010190", "M", "", "D2P000000")) {
		t.Error("Russian visa zone starting with VN... must be recognized")
	}
	pad44 := func(s string) string { return s + strings.Repeat("<", 44-len(s)) }
	icao2 := "L000000000UTO9001011M3001011<<<<<<<<<<<<<<<<"
	for _, nonVisa := range []string{
		pad44("V<UTOSPECIMEN<<ANNA") + "\n" + icao2,
		pad44("VNUTOSPECIMEN<<ANNA") + "\n" + icao2,
		pad44("P<RUSROGOVA<<IRINA"),
		"",
	} {
		if IsVisaZone(nonVisa) {
			t.Errorf("IsVisaZone(%q) = true, want false", nonVisa)
		}
	}
}

// --- CrossCheckVisa & ValidateMrzOcr dispatch ------------------------------------------

func TestCrossCheckVisaAndOfficeLetters(t *testing.T) {
	visa := defaultVisaZone()
	page := defaultVisaPage()

	res := CrossCheckVisa(visa, page, visaToday)
	if res.OK == nil || !*res.OK {
		t.Fatalf("CrossCheckVisa(consistent) ok=%v checks=%v", res.OK, res.Checks)
	}
	wantChecks := map[string]string{
		"Licence_number": "ok",
		"Birth_date":     "ok",
		"Visa_number":    "ok",
		"Sex_en":         "ok",
	}
	if !reflect.DeepEqual(res.Checks, wantChecks) {
		t.Errorf("checks = %v, want %v", res.Checks, wantChecks)
	}

	// Mismatch on Visa_number, absent Birth_date.
	bad := with(page, "Visa_number", "Д2П000001")
	delete(bad, "Birth_date")
	resBad := CrossCheckVisa(visa, bad, visaToday)
	if resBad.OK == nil || *resBad.OK {
		t.Fatalf("CrossCheckVisa(bad visa number) expected ok=false, got %v", resBad.OK)
	}
	wantBad := map[string]string{
		"Licence_number": "ok",
		"Visa_number":    "mismatch",
		"Sex_en":         "ok",
	}
	if !reflect.DeepEqual(resBad.Checks, wantBad) {
		t.Errorf("bad checks = %v, want %v", resBad.Checks, wantBad)
	}

	// Empty comparison yields OK=nil and empty checks.
	empty := CrossCheckVisa(visa, ocrMap{"MRZ": visa}, visaToday)
	if empty.OK != nil || len(empty.Checks) != 0 {
		t.Errorf("empty cross-check = %+v, want OK=nil and empty checks", empty)
	}

	// Office letters do not have to match (ГНЧ vs CAN).
	canZone := buildVisaZone("OBRAZEC<<IM8", "E00000000", "CHN", "010190", "M", "", "CAN000123")
	office := CrossCheckVisa(canZone, ocrMap{"Visa_number": "ГНЧ 000123"}, visaToday)
	if office.OK == nil || !*office.OK {
		t.Errorf("office letters check = %+v, want ok=true", office)
	}
}

func TestValidateMrzOcrDispatchesVisaAndPassport(t *testing.T) {
	// Visa zone dispatches to ValidateVisaMrz + CrossCheckVisa.
	vRes := ValidateMrzOcr(defaultVisaPage(), visaToday)
	if !vRes.IsVisa || vRes.VisaChecksum == nil || vRes.MrzChecksum != nil || vRes.MrzVsVisual == nil {
		t.Fatalf("expected visa dispatch, got %+v", vRes)
	}
	if !vRes.VisaChecksum.OK || vRes.VisaChecksum.Fields.VisaID != "D2P000000" {
		t.Errorf("visa checksum = %+v", vRes.VisaChecksum)
	}
	if vRes.MrzVsVisual.OK == nil || !*vRes.MrzVsVisual.OK {
		t.Errorf("visa visual cross-check = %+v", vRes.MrzVsVisual)
	}

	// Passport zone dispatches to ValidateMrz + CrossCheckMrz.
	pRes := ValidateMrzOcr(extOcrConsistent(), visaToday)
	if pRes.IsVisa || pRes.MrzChecksum == nil || pRes.VisaChecksum != nil || pRes.MrzVsVisual == nil {
		t.Fatalf("expected passport dispatch, got %+v", pRes)
	}
	if !pRes.MrzChecksum.OK || pRes.MrzVsVisual.OK == nil || !*pRes.MrzVsVisual.OK {
		t.Errorf("passport validation = %+v, %+v", pRes.MrzChecksum, pRes.MrzVsVisual)
	}

	// No MRZ returns empty result.
	empty := ValidateMrzOcr(ocrMap{"Birth_date": "01.01.1990"}, visaToday)
	if empty.IsVisa || empty.MrzChecksum != nil || empty.VisaChecksum != nil || empty.MrzVsVisual != nil {
		t.Errorf("no MRZ expected empty, got %+v", empty)
	}
}

// --- FieldChecks for VISARUS (VISA-1 .. VISA-6) ----------------------------------------

func TestVisarusFieldChecksFullMatrix(t *testing.T) {
	if got := FieldFamily("VISARUS_ALL"); got != "VISARUS" {
		t.Fatalf("FieldFamily(VISARUS_ALL) = %q, want VISARUS", got)
	}

	got := FieldChecks(defaultVisaPage(), "VISARUS_ALL", visaToday)
	wantStatuses := map[string]string{
		"MRZ":            FieldUnchecked,
		"Visa_number":    FieldVerified,
		"Licence_number": FieldVerified,
		"Citizenship":    FieldUnchecked,
		"Last_name_en":   FieldUnchecked,
		"First_name_en":  FieldUnchecked,
		"Birth_date":     FieldVerified,
		"Sex_en":         FieldVerified,
		"Stay_from":      FieldUnchecked,
		"Stay_to":        FieldUnchecked,
	}
	for field, want := range wantStatuses {
		if got[field].Status != want {
			t.Errorf("%s: status = %q, want %q", field, got[field].Status, want)
		}
	}

	// Verify exact check IDs and references.
	if c := findCheck(t, got["MRZ"], "VISA-1"); c.Kind != CheckRefuting || c.Result != checkOK || c.Reference != nil {
		t.Errorf("VISA-1 = %+v", c)
	}
	if c := findCheck(t, got["Licence_number"], "VISA-2"); c.Kind != CheckConfirming || c.Result != checkOK || c.Reference == nil || *c.Reference != "E00000000" {
		t.Errorf("VISA-2 = %+v", c)
	}
	if c := findCheck(t, got["Birth_date"], "VISA-3"); c.Kind != CheckConfirming || c.Result != checkOK || c.Reference == nil || *c.Reference != "01.01.1990" {
		t.Errorf("VISA-3 = %+v", c)
	}
	if c := findCheck(t, got["Visa_number"], "VISA-4"); c.Kind != CheckConfirming || c.Result != checkOK || c.Reference == nil || *c.Reference != "D2P000000" {
		t.Errorf("VISA-4 = %+v", c)
	}
	if c := findCheck(t, got["Sex_en"], "VISA-5"); c.Kind != CheckConfirming || c.Result != checkOK || c.Reference == nil || *c.Reference != "M" {
		t.Errorf("VISA-5 = %+v", c)
	}
	if c := findCheck(t, got["Stay_to"], "VISA-6"); c.Kind != CheckRefuting || c.Result != checkOK {
		t.Errorf("VISA-6 = %+v", c)
	}
}

func TestVisarusFailedDigitTakesPartOutOfPlay(t *testing.T) {
	broken := strings.Replace(defaultVisaZone(), "D2P0000002", "D2P0000012", 1)
	verdicts := FieldChecks(with(defaultVisaPage(), "MRZ", broken), "VISARUS_ALL", visaToday)
	if verdicts["MRZ"].Status != FieldMismatch {
		t.Errorf("MRZ status = %q, want mismatch", verdicts["MRZ"].Status)
	}
	if verdicts["Visa_number"].Status != FieldUnchecked {
		t.Errorf("Visa_number status = %q, want unchecked when visa_id digit failed", verdicts["Visa_number"].Status)
	}
	if verdicts["Licence_number"].Status != FieldVerified {
		t.Errorf("Licence_number status = %q, want verified (its own digit still holds)", verdicts["Licence_number"].Status)
	}
}

func TestVisarusRepairedNameIsNotedNotRefuted(t *testing.T) {
	misread := strings.Replace(defaultVisaZone(), "OBRAZEC<<IM8", "0BRAZEC<<1M8", 1)
	zone := FieldChecks(with(defaultVisaPage(), "MRZ", misread), "VISARUS_ALL", visaToday)["MRZ"]
	if zone.Status != FieldUnchecked {
		t.Errorf("repaired MRZ status = %q, want unchecked", zone.Status)
	}
	if c := findCheck(t, zone, "VISA-1"); c.Kind != CheckRefuting || c.Result != checkOK {
		t.Errorf("repaired VISA-1 = %+v, want refuting/ok", c)
	}
	if len(zone.Notes) != 1 || zone.Notes[0].ID != "VISA-1" ||
		zone.Notes[0].Text != "name area read with 0/1 for O/I; its check digit holds after the replacement" {
		t.Errorf("repaired notes = %+v, want single VISA-1 note", zone.Notes)
	}
	// The zone as read is still reported as failed.
	if ValidateVisaMrz(misread, visaToday).OK {
		t.Error("ValidateVisaMrz(misread).OK must remain false")
	}
	// Clean zone has no notes.
	clean := FieldChecks(defaultVisaPage(), "VISARUS_ALL", visaToday)["MRZ"]
	if len(clean.Notes) != 0 {
		t.Errorf("clean MRZ notes = %+v, want empty", clean.Notes)
	}

	// Negative controls: unrepairable name or simultaneous line-2 error still fail with no notes.
	badCases := []struct {
		name string
		mrz  string
	}{
		{"unrepairable", strings.Replace(defaultVisaZone(), "OBRAZEC<<IM8", "0BRAZEK<<1M8", 1)},
		{"line2_error", strings.Replace(misread, "D2P0000002", "D2P0000012", 1)},
	}
	for _, tc := range badCases {
		entry := FieldChecks(with(defaultVisaPage(), "MRZ", tc.mrz), "VISARUS_ALL", visaToday)["MRZ"]
		if entry.Status != FieldMismatch {
			t.Errorf("%s: status = %q, want mismatch", tc.name, entry.Status)
		}
		if len(entry.Notes) != 0 {
			t.Errorf("%s: notes = %+v, want empty", tc.name, entry.Notes)
		}
	}
}

func TestVisarusSeries24TwoDigitYearsAndCyrillicSex(t *testing.T) {
	today := time.Date(2026, 12, 23, 0, 0, 0, 0, time.UTC)
	ocr := ocrMap{
		"MRZ":            defaultVisaZone(),
		"Visa_number":    "Д2П000000",
		"Licence_number": "E00000000",
		"Birth_date":     "01.01.1990",
		"Sex_ru":         "МУЖ",
		"Stay_from":      "21.08.25",
		"Stay_to":        "20.08.28",
	}
	verdicts := FieldChecks(ocr, "VISARUS_ALL", today)
	for _, f := range []string{"Visa_number", "Licence_number", "Birth_date", "Sex_ru"} {
		if verdicts[f].Status != FieldVerified {
			t.Errorf("%s: status = %q, want verified", f, verdicts[f].Status)
		}
	}
	if verdicts["Stay_from"].Status != FieldUnchecked || verdicts["Stay_to"].Status != FieldUnchecked {
		t.Errorf("2-digit stay dates should pass GEN-1/VISA-6 as unchecked: from=%q to=%q",
			verdicts["Stay_from"].Status, verdicts["Stay_to"].Status)
	}

	// Reversed 2-digit stay dates fail VISA-6 on both fields.
	badStay := with(ocr, "Stay_from", "21.08.28", "Stay_to", "20.08.25")
	badVerdicts := FieldChecks(badStay, "VISARUS_ALL", today)
	if badVerdicts["Stay_from"].Status != FieldMismatch || badVerdicts["Stay_to"].Status != FieldMismatch {
		t.Errorf("reversed stay dates: from=%q to=%q, want both mismatch",
			badVerdicts["Stay_from"].Status, badVerdicts["Stay_to"].Status)
	}
	if c := findCheck(t, badVerdicts["Stay_to"], "VISA-6"); c.Result != FieldMismatch {
		t.Errorf("Stay_to VISA-6 = %+v, want mismatch", c)
	}

	// Negative control: MIGRATIONCARD keeps refusing 2-digit stay years.
	card := FieldChecks(ocrMap{"Stay_from": "24.05.25"}, "MIGRATIONCARD_ALL", today)
	if card["Stay_from"].Status != FieldMismatch {
		t.Errorf("MIGRATIONCARD must still refuse 2-digit Stay_from, got %q", card["Stay_from"].Status)
	}

	// Negative control: future Birth_date fails GEN-2 without false-alarming valid Stay_from.
	fut := FieldChecks(with(ocr, "Birth_date", "01.01.2090"), "VISARUS_ALL", today)
	if fut["Birth_date"].Status != FieldMismatch {
		t.Errorf("future Birth_date status = %q, want mismatch", fut["Birth_date"].Status)
	}
	if fut["Stay_from"].Status != FieldUnchecked {
		t.Errorf("valid Stay_from must remain unchecked on future Birth_date, got %q", fut["Stay_from"].Status)
	}
}
