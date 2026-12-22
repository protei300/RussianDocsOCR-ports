package pipeline

import (
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
)

type spec struct {
	label string
	conf  float64
}

func fieldsOf(specs ...spec) []modules.Field {
	out := make([]modules.Field, len(specs))
	for i, s := range specs {
		out[i] = modules.Field{Box: postprocess.Box{Label: s.label, Conf: s.conf}}
	}
	return out
}

// The internal passport prints its series and number twice, so the detector returns two
// Licence_number boxes and only the more confident one may be read.
func TestDuplicateFieldIndicesKeepsHighestConfidence(t *testing.T) {
	drop := duplicateFieldIndices(fieldsOf(
		spec{"Last_name_ru", 0.9},
		spec{"Licence_number", 0.71},
		spec{"Licence_number", 0.88},
	), "")
	if len(drop) != 1 || !drop[1] {
		t.Fatalf("expected to drop only index 1, got %v", drop)
	}
}

// On EQUAL confidence Python's max() returns the FIRST maximum, so the earlier detection
// survives. A port using >= would keep the later one and read a different crop.
func TestDuplicateFieldIndicesTieKeepsEarlier(t *testing.T) {
	drop := duplicateFieldIndices(fieldsOf(
		spec{"Licence_number", 0.8},
		spec{"Licence_number", 0.8},
	), "")
	if len(drop) != 1 || !drop[1] {
		t.Fatalf("a tie must keep the EARLIER detection; dropped %v", drop)
	}
}

// Only fields that must be unique are deduplicated. Two Birth_place_ru boxes are a
// legitimate multi-line field and both contribute words.
func TestDuplicateFieldIndicesIgnoresOtherLabels(t *testing.T) {
	drop := duplicateFieldIndices(fieldsOf(
		spec{"Birth_place_ru", 0.9},
		spec{"Birth_place_ru", 0.5},
	), "")
	if len(drop) != 0 {
		t.Fatalf("non-unique labels must not be deduplicated, dropped %v", drop)
	}
}

// The dedup covers the FMS code as well as the licence number, and each label is treated
// independently.
func TestDuplicateFieldIndicesPerLabel(t *testing.T) {
	drop := duplicateFieldIndices(fieldsOf(
		spec{"Issue_organisation_code", 0.4},
		spec{"Licence_number", 0.6},
		spec{"Issue_organisation_code", 0.9},
		spec{"Licence_number", 0.5},
	), "")
	if len(drop) != 2 || !drop[0] || !drop[3] {
		t.Fatalf("expected to drop indices 0 and 3, got %v", drop)
	}
}

// 'intpassportaddr' CONTAINS 'intpassport', so the longer label must be tested first.
// Getting this backwards routes every registration page down the text-field path, which
// then produces no address at all.
func TestMakeOcrOptionsChecksAddrBeforeIntpassport(t *testing.T) {
	addr := MakeOcrOptions("INTPASSPORTADDR_ALL")
	if !addr.HasAddress {
		t.Fatal("INTPASSPORTADDR must take the address path")
	}
	if addr.NeedsLicenceRotation {
		t.Fatal("the address page has no rotated licence number")
	}

	plain := MakeOcrOptions("INTPASSPORT_2011")
	if plain.HasAddress {
		t.Fatal("an ordinary internal passport must NOT take the address path")
	}
	if !plain.NeedsLicenceRotation {
		t.Fatal("the internal passport prints its licence number sideways")
	}
}

// An unrecognised type yields empty options rather than an error, matching the
// reference's deliberate choice: the pipeline produces no OCR fields instead of crashing
// on the next attribute access.
func TestMakeOcrOptionsUnknownTypeIsEmptyNotFatal(t *testing.T) {
	o := MakeOcrOptions("SOMETHING_ELSE")
	if o.HasAddress || o.NeedsLicenceRotation ||
		len(o.EnFields) != 0 || len(o.RuFields) != 0 || len(o.NeededSplit) != 0 {
		t.Fatalf("unknown type must yield empty options, got %+v", o)
	}
	if o.IsOcrField("Last_name_ru") {
		t.Fatal("empty options must claim no OCR fields")
	}
}

// Detected but never read: Face and Signature have no place in either engine's list, and
// a port that treated "detected" as "read" would OCR a photograph.
func TestIsOcrFieldExcludesVisualClasses(t *testing.T) {
	o := MakeOcrOptions("DL_2020")
	for _, label := range []string{"Face", "Signature"} {
		if o.IsOcrField(label) {
			t.Fatalf("%s must not be an OCR field", label)
		}
	}
	if !o.IsOcrField("Last_name_ru") || !o.IsOcrField("Licence_number") {
		t.Fatal("real fields must be claimed")
	}
}

// SNILS splits nearly everything; the external passport splits only three fields. The
// distinction decides whether a field reaches the word detector at all.
func TestNeedsSplit(t *testing.T) {
	snils := MakeOcrOptions("SNILS_1996")
	if !snils.NeedsSplit("Issue_date") {
		t.Fatal("SNILS dates are split: they read as '31 октября 1998'")
	}
	ext := MakeOcrOptions("EXTPASSPORT_2003")
	if ext.NeedsSplit("Issue_date") {
		t.Fatal("the external passport does not split its dates")
	}
	if !ext.NeedsSplit("Birth_place_en") {
		t.Fatal("Birth_place_en is split on the external passport")
	}
}

type stubWordSplitter struct {
	calls int
}

func (s *stubWordSplitter) PredictTransform(patch imaging.Image) ([]postprocess.Box, []imaging.Image, error) {
	s.calls++
	c1, err := imaging.ClampedCrop(patch, 0, 0, 45, 20)
	if err != nil {
		return nil, nil, err
	}
	c2, err := imaging.ClampedCrop(patch, 55, 0, 100, 20)
	if err != nil {
		_ = c1.Close()
		return nil, nil, err
	}
	boxes := []postprocess.Box{
		{X1: 0, Y1: 0, X2: 45, Y2: 20, Conf: 0.9},
		{X1: 55, Y1: 0, X2: 100, Y2: 20, Conf: 0.8},
	}
	return boxes, []imaging.Image{c1, c2}, nil
}

// With OCRCyrillic.SupportsSpace() == true, pure Cyrillic text lines AND all SNILS
// multi-word fields skip WordsDetector, while Licence_number (non-SNILS), BIRTHCERT
// dates, en_fields, and fast-tier (SupportsSpace()==false) stay split.
// Mirrors test_space_capable_cyrillic_bypasses_words_detector_on_eligible_fields.
func TestSpaceCapableCyrillicBypassesWordsDetectorOnEligibleFields(t *testing.T) {
	// High-contrast striped patch so LaplacianVariance > LineMinInk if gap guard inspects it.
	buf := make([]byte, 20*100)
	for y := 0; y < 20; y++ {
		for x := 0; x < 100; x++ {
			if (x/5)%2 == 0 {
				buf[y*100+x] = 255
			}
		}
	}
	lineImg, err := imaging.NewGrayFromBytes(buf, 100, 20)
	if err != nil {
		t.Fatal(err)
	}
	defer lineImg.Close()

	type caseSpec struct {
		name          string
		docType       string
		field         string
		supportsSpace bool
		ruFields      []string
		enFields      []string
		wantCalls     int
		wantPatches   int
		wantWholeLine bool
	}
	cases := []caseSpec{
		{"intpassport_org_v18", "INTPASSPORT", "Issue_organization_ru", true, []string{"Issue_organization_ru"}, nil, 0, 1, true},
		{"intpassport_org_fast", "INTPASSPORT", "Issue_organization_ru", false, []string{"Issue_organization_ru"}, nil, 1, 2, false},
		{"intpassport_licence", "INTPASSPORT", "Licence_number", true, []string{"Licence_number"}, nil, 1, 2, false},
		{"snils_birthplace_v18", "SNILS", "Birth_place_ru", true, []string{"Birth_place_ru"}, nil, 0, 1, true},
		{"snils_birthplace_fast", "SNILS", "Birth_place_ru", false, []string{"Birth_place_ru"}, nil, 1, 2, false},
		{"snils_birth_date_v18", "SNILS", "Birth_date", true, nil, []string{"Birth_date"}, 0, 1, true},
		{"snils_licence_v18", "SNILS", "Licence_number", true, nil, []string{"Licence_number"}, 0, 1, true},
		{"snils_year_prefix_v18", "SNILS_1996", "Birth_place_ru", true, []string{"Birth_place_ru"}, nil, 0, 1, true},
		{"birthcert_issue_date", "BIRTHCERT", "Issue_date", true, []string{"Issue_date"}, nil, 1, 2, false},
		{"birthcert_act_date", "BIRTHCERT_2018", "Act_date", true, []string{"Act_date"}, nil, 1, 2, false},
		{"birthcert_org", "BIRTHCERT", "Issue_organization_ru", true, []string{"Issue_organization_ru"}, nil, 0, 1, true},
		{"sts_mixed_en_field", "STS", "Living_region_ru", true, []string{"Living_region_ru"}, []string{"Living_region_ru"}, 1, 2, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := &stubWordSplitter{}
			opts := OcrOptions{
				RuFields:    tc.ruFields,
				EnFields:    tc.enFields,
				NeededSplit: []string{tc.field},
			}
			fields := []modules.Field{{
				Box:   postprocess.Box{X1: 0, Y1: 0, X2: 100, Y2: 20, Conf: 0.9, Label: tc.field},
				Patch: lineImg.Clone(),
			}}
			defer modules.FieldsClose(fields)

			got, _, _, err := SplitWords(fields, opts, stub, tc.docType, tc.supportsSpace, false)
			if err != nil {
				t.Fatal(err)
			}
			defer FieldWordsClose(got)

			if len(got) != 1 {
				t.Fatalf("got %d FieldWords, want 1", len(got))
			}
			if stub.calls != tc.wantCalls {
				t.Errorf("WordsDetector calls = %d, want %d", stub.calls, tc.wantCalls)
			}
			if len(got[0].Patches) != tc.wantPatches {
				t.Errorf("patches = %d, want %d", len(got[0].Patches), tc.wantPatches)
			}
			if got[0].WholeLine != tc.wantWholeLine {
				t.Errorf("WholeLine = %v, want %v", got[0].WholeLine, tc.wantWholeLine)
			}
			if tc.wantWholeLine {
				if len(got[0].WordBoxes) != 1 || got[0].WordBoxes[0] != nil {
					t.Errorf("whole-line WordBoxes = %v, want [nil]", got[0].WordBoxes)
				}
				if len(got[0].Lines) != 1 || got[0].Lines[0] != 1 {
					t.Errorf("whole-line Lines = %v, want [1]", got[0].Lines)
				}
			}
		})
	}
}

// With OCRLatin.SupportsSpace() == true (models-v19), eligible pure-Latin multi-word
// fields (Birth_place_en, Living_region_en, Middle_name_en, Driver_class, DL Licence_number,
// STS Vehicle_make_en) skip WordsDetector; fast tier (latSupportsSpace=false) stays split.
func TestSpaceCapableLatinBypassesWordsDetectorOnEligibleFields(t *testing.T) {
	buf := make([]byte, 20*100)
	for y := 0; y < 20; y++ {
		for x := 0; x < 100; x++ {
			if (x/5)%2 == 0 {
				buf[y*100+x] = 255
			}
		}
	}
	lineImg, err := imaging.NewGrayFromBytes(buf, 100, 20)
	if err != nil {
		t.Fatal(err)
	}
	defer lineImg.Close()

	type caseSpec struct {
		name             string
		docType          string
		field            string
		latSupportsSpace bool
		wantCalls        int
		wantPatches      int
		wantWholeLine    bool
	}
	cases := []caseSpec{
		{"dl_birth_place_en_v19", "DL", "Birth_place_en", true, 0, 1, true},
		{"dl_living_region_en_v19", "DL", "Living_region_en", true, 0, 1, true},
		{"dl_middle_name_en_v19", "DL", "Middle_name_en", true, 0, 1, true},
		{"dl_driver_class_v19", "DL", "Driver_class", true, 0, 1, true},
		{"dl_licence_number_v19", "DL", "Licence_number", true, 0, 1, true},
		{"dl_driver_class_fast", "DL", "Driver_class", false, 1, 2, false},
		{"dl_licence_number_fast", "DL", "Licence_number", false, 1, 2, false},
		{"extpassport_birth_place_en_v19", "EXTPASSPORT", "Birth_place_en", true, 0, 1, true},
		{"extpassport_licence_not_en", "EXTPASSPORT", "Licence_number", true, 1, 2, false},
		{"sts_vehicle_make_en_v19", "STS", "Vehicle_make_en", true, 0, 1, true},
		{"sts_vehicle_make_en_fast", "STS", "Vehicle_make_en", false, 1, 2, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := &stubWordSplitter{}
			opts := MakeOcrOptions(tc.docType)
			fields := []modules.Field{{
				Box:   postprocess.Box{X1: 0, Y1: 0, X2: 100, Y2: 20, Conf: 0.9, Label: tc.field},
				Patch: lineImg.Clone(),
			}}
			defer modules.FieldsClose(fields)

			got, _, _, err := SplitWords(fields, opts, stub, tc.docType, false, tc.latSupportsSpace)
			if err != nil {
				t.Fatal(err)
			}
			defer FieldWordsClose(got)

			if len(got) != 1 {
				t.Fatalf("got %d FieldWords, want 1", len(got))
			}
			if stub.calls != tc.wantCalls {
				t.Errorf("WordsDetector calls = %d, want %d", stub.calls, tc.wantCalls)
			}
			if len(got[0].Patches) != tc.wantPatches {
				t.Errorf("patches = %d, want %d", len(got[0].Patches), tc.wantPatches)
			}
			if got[0].WholeLine != tc.wantWholeLine {
				t.Errorf("WholeLine = %v, want %v", got[0].WholeLine, tc.wantWholeLine)
			}
		})
	}
}

// Wave 2.3: pure-numeric fields on the internal Russian passport are routed to OCRCyrillic,
// leaving EnFields with only MRZ.
func TestIntPassportNumericFieldsRoutedToCyrillic(t *testing.T) {
	o := MakeOcrOptions("INTPASSPORT_2011")
	if len(o.EnFields) != 1 || o.EnFields[0] != "MRZ" {
		t.Fatalf("INTPASSPORT EnFields = %v, want [MRZ]", o.EnFields)
	}
	for _, f := range []string{"Issue_date", "Expiration_date", "Birth_date", "Issue_organisation_code", "Licence_number"} {
		if !contains(o.RuFields, f) {
			t.Errorf("INTPASSPORT RuFields missing %q", f)
		}
		if contains(o.EnFields, f) {
			t.Errorf("INTPASSPORT EnFields must not contain %q", f)
		}
	}
}

// INN family options cover all 4 form generations (INN_1999, INN_2011, INN_2017, INN_EGRN_2026)
// and route every field through the Cyrillic engine while keeping Licence_number and
// Issue_organisation_code unsplit.
func TestInnOptionsAllFourGenerations(t *testing.T) {
	wantSplit := []string{
		"Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
		"Birth_date", "Birth_place_ru", "Issue_date", "Issue_organization_ru",
	}
	wantRu := []string{
		"Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
		"Birth_date", "Birth_place_ru", "Licence_number", "Issue_date",
		"Issue_organization_ru", "Issue_organisation_code",
	}

	for _, docType := range []string{"INN_1999", "INN_2011", "INN_2017", "INN_EGRN_2026", "inn_egrn_2026"} {
		bare, _ := SplitDocType(docType)
		for _, probe := range []string{docType, bare} {
			o := MakeOcrOptions(probe)
			if o.HasAddress || o.NeedsLicenceRotation {
				t.Errorf("%s: unexpected flags HasAddress=%v NeedsLicenceRotation=%v", probe, o.HasAddress, o.NeedsLicenceRotation)
			}
			if len(o.EnFields) != 0 {
				t.Errorf("%s: EnFields = %v, want empty", probe, o.EnFields)
			}
			if len(o.NeededSplit) != len(wantSplit) {
				t.Errorf("%s: NeededSplit len = %d, want %d (%v)", probe, len(o.NeededSplit), len(wantSplit), o.NeededSplit)
			}
			for _, f := range wantSplit {
				if !o.NeedsSplit(f) {
					t.Errorf("%s: NeededSplit missing %q", probe, f)
				}
			}
			for _, f := range []string{"Licence_number", "Issue_organisation_code"} {
				if o.NeedsSplit(f) {
					t.Errorf("%s: %q must NOT be in NeededSplit", probe, f)
				}
			}
			if len(o.RuFields) != len(wantRu) {
				t.Errorf("%s: RuFields len = %d, want %d (%v)", probe, len(o.RuFields), len(wantRu), o.RuFields)
			}
			for _, f := range wantRu {
				if !contains(o.RuFields, f) {
					t.Errorf("%s: RuFields missing %q", probe, f)
				}
			}
		}
	}

	// Negative control: "inn" in the middle must NOT match HasPrefix("inn").
	if o := MakeOcrOptions("CUSTOM_INN_2026"); len(o.RuFields) != 0 || len(o.NeededSplit) != 0 {
		t.Errorf("non-prefix type must yield empty options, got %+v", o)
	}
}

type singleBoxWordSplitter struct {
	calls int
}

func (s *singleBoxWordSplitter) PredictTransform(patch imaging.Image) ([]postprocess.Box, []imaging.Image, error) {
	s.calls++
	box := postprocess.Box{X1: 0, Y1: 0, X2: float64(patch.Width()), Y2: float64(patch.Height()), Conf: 0.99}
	return []postprocess.Box{box}, []imaging.Image{patch.Clone()}, nil
}

// INN_EGRN* (KND 1122003) prints FIO, birth date and INN in both the header and the summary
// table; SplitWords deduplicates Last_name_ru, First_name_ru, Middle_name_ru, Birth_date,
// Licence_number and Issue_organisation_code keeping the highest-confidence box.
func TestInnEgrnDeduplicatesHeaderAndTableBoxes(t *testing.T) {
	for _, dt := range []string{"INN_EGRN", "INN_EGRN_2026", "inn_egrn_2026"} {
		drop := duplicateFieldIndices(fieldsOf(
			spec{"Last_name_ru", 0.72},
			spec{"Last_name_ru", 0.95},
			spec{"First_name_ru", 0.90},
			spec{"First_name_ru", 0.80},
			spec{"Middle_name_ru", 0.65},
			spec{"Middle_name_ru", 0.85},
			spec{"Birth_date", 0.77},
			spec{"Birth_date", 0.77}, // tie keeps earlier (index 6)
			spec{"Licence_number", 0.91},
			spec{"Licence_number", 0.80},
			spec{"Issue_organisation_code", 0.60},
			spec{"Issue_organisation_code", 0.89},
			spec{"Birth_place_ru", 0.90}, // multi-line field: never deduplicated
			spec{"Birth_place_ru", 0.80},
			spec{"Issue_organization_ru", 0.88}, // multi-line field: never deduplicated
			spec{"Issue_organization_ru", 0.75},
		), dt)
		wantDrop := map[int]bool{0: true, 3: true, 4: true, 7: true, 9: true, 10: true}
		if len(drop) != len(wantDrop) {
			t.Fatalf("%s: dropped %v, want %v", dt, drop, wantDrop)
		}
		for idx := range wantDrop {
			if !drop[idx] {
				t.Errorf("%s: expected index %d dropped, got %v", dt, idx, drop)
			}
		}
	}

	// Negative control: older INN blanks do NOT deduplicate FIO / Birth_date.
	if drop := duplicateFieldIndices(fieldsOf(
		spec{"Last_name_ru", 0.72},
		spec{"Last_name_ru", 0.95},
		spec{"Birth_date", 0.70},
		spec{"Birth_date", 0.90},
	), "INN_2017"); len(drop) != 0 {
		t.Fatalf("INN_2017 must not deduplicate FIO/Birth_date, dropped %v", drop)
	}

	// End-to-end SplitWords verification mirroring test_inn_support.py:
	// distinct pixel intensities prove the exact surviving patches.
	solidPatch := func(w, h int, val byte) imaging.Image {
		buf := make([]byte, w*h)
		for i := range buf {
			buf[i] = val
		}
		img, err := imaging.NewGrayFromBytes(buf, w, h)
		if err != nil {
			t.Fatal(err)
		}
		return img
	}

	fields := []modules.Field{
		{Box: postprocess.Box{X1: 100, Y1: 150, X2: 220, Y2: 180, Conf: 0.72, Label: "Last_name_ru"}, Patch: solidPatch(120, 30, 10)},
		{Box: postprocess.Box{X1: 300, Y1: 420, X2: 420, Y2: 450, Conf: 0.95, Label: "Last_name_ru"}, Patch: solidPatch(120, 30, 20)},
		{Box: postprocess.Box{X1: 100, Y1: 210, X2: 260, Y2: 240, Conf: 0.91, Label: "Licence_number"}, Patch: solidPatch(160, 30, 30)},
		{Box: postprocess.Box{X1: 300, Y1: 460, X2: 460, Y2: 490, Conf: 0.80, Label: "Licence_number"}, Patch: solidPatch(160, 30, 40)},
	}
	defer modules.FieldsClose(fields)

	stub := &singleBoxWordSplitter{}
	got, _, _, err := SplitWords(fields, MakeOcrOptions("INN_EGRN"), stub, "INN_EGRN", false, false)
	if err != nil {
		t.Fatal(err)
	}
	defer FieldWordsClose(got)

	// Licence_number is not split; only the single surviving Last_name_ru reaches WordsDetector.
	if stub.calls != 1 {
		t.Errorf("WordsDetector calls = %d, want 1", stub.calls)
	}
	byLabel := map[string]FieldWords{}
	for _, fw := range got {
		byLabel[fw.Label] = fw
	}
	if len(byLabel["Last_name_ru"].Patches) != 1 {
		t.Fatalf("Last_name_ru patches = %d, want 1", len(byLabel["Last_name_ru"].Patches))
	}
	if b, err := byLabel["Last_name_ru"].Patches[0].Bytes(); err != nil || len(b) == 0 || b[0] != 20 {
		t.Errorf("Last_name_ru surviving pixel = %v (err=%v), want 20 (higher-conf table box)", b[:min(1, len(b))], err)
	}
	if len(byLabel["Licence_number"].Patches) != 1 {
		t.Fatalf("Licence_number patches = %d, want 1", len(byLabel["Licence_number"].Patches))
	}
	if b, err := byLabel["Licence_number"].Patches[0].Bytes(); err != nil || len(b) == 0 || b[0] != 30 {
		t.Errorf("Licence_number surviving pixel = %v (err=%v), want 30 (higher-conf header box)", b[:min(1, len(b))], err)
	}
}
