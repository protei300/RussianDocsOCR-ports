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
	))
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
	))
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
	))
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
	))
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

// With OCRCyrillic.SupportsSpace() == true, pure Cyrillic text lines skip WordsDetector,
// while Licence_number, SNILS, BIRTHCERT dates, en_fields, and fast-tier (SupportsSpace()==false)
// stay split. Mirrors test_space_capable_cyrillic_bypasses_words_detector_on_eligible_fields.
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
		enFields      []string
		wantCalls     int
		wantPatches   int
		wantWholeLine bool
	}
	cases := []caseSpec{
		{"intpassport_org_v18", "INTPASSPORT", "Issue_organization_ru", true, nil, 0, 1, true},
		{"intpassport_org_fast", "INTPASSPORT", "Issue_organization_ru", false, nil, 1, 2, false},
		{"intpassport_licence", "INTPASSPORT", "Licence_number", true, nil, 1, 2, false},
		{"snils_birthplace", "SNILS", "Birth_place_ru", true, nil, 1, 2, false},
		{"snils_year_prefix", "SNILS_1996", "Birth_place_ru", true, nil, 1, 2, false},
		{"birthcert_issue_date", "BIRTHCERT", "Issue_date", true, nil, 1, 2, false},
		{"birthcert_act_date", "BIRTHCERT_2018", "Act_date", true, nil, 1, 2, false},
		{"birthcert_org", "BIRTHCERT", "Issue_organization_ru", true, nil, 0, 1, true},
		{"sts_mixed_en_field", "STS", "Living_region_ru", true, []string{"Living_region_ru"}, 1, 2, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stub := &stubWordSplitter{}
			opts := OcrOptions{
				RuFields:    []string{tc.field},
				EnFields:    tc.enFields,
				NeededSplit: []string{tc.field},
			}
			fields := []modules.Field{{
				Box:   postprocess.Box{X1: 0, Y1: 0, X2: 100, Y2: 20, Conf: 0.9, Label: tc.field},
				Patch: lineImg.Clone(),
			}}
			defer modules.FieldsClose(fields)

			got, _, _, err := SplitWords(fields, opts, stub, tc.docType, tc.supportsSpace)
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
