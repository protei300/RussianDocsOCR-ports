package viewmodel

import (
	"encoding/json"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
)

func box(label string, conf float64) postprocess.Box {
	return postprocess.Box{Label: label, Conf: conf, X1: 1, Y1: 2, X2: 3, Y2: 4}
}

// The highest-confidence box of a label owns the text; the others are flagged ambiguous.
// This exists because the correspondence is NOT recoverable from the library's output --
// Licence_number is detected twice on internal passports and the pipeline deduplicates the
// field, not the boxes.
func TestAmbiguousMarksTheNonOwningDuplicate(t *testing.T) {
	boxes := buildBoxes(
		[]postprocess.Box{box("Licence_number", 0.71), box("Licence_number", 0.88)},
		map[string]string{"Licence_number": "69 18 812211"},
	)
	if boxes[0].Text != nil {
		t.Errorf("the lower-confidence box must not carry the text, got %q", *boxes[0].Text)
	}
	if !boxes[0].Ambiguous {
		t.Error("the lower-confidence box must be flagged ambiguous")
	}
	if boxes[1].Text == nil || *boxes[1].Text != "69 18 812211" {
		t.Error("the higher-confidence box must own the text")
	}
	if boxes[1].Ambiguous {
		t.Error("the owning box must not be flagged ambiguous")
	}
}

// A label with no recognised text is not ambiguous -- there is no text to be ambiguous
// ABOUT. Face is the everyday case: two boxes, no OCR, neither flagged.
func TestAmbiguousIsFalseWithoutOcrText(t *testing.T) {
	boxes := buildBoxes([]postprocess.Box{box("Face", 0.9), box("Face", 0.8)}, map[string]string{})
	for i, b := range boxes {
		if b.Ambiguous {
			t.Errorf("box %d: a label absent from the OCR dict cannot be ambiguous", i)
		}
		if b.Text != nil {
			t.Errorf("box %d: expected no text", i)
		}
	}
}

// Face and Signature are detected but never OCR'd, so they are visual and carry no text.
// A UI expecting every box to have a value renders them as broken rows otherwise.
func TestKindIsVisualForNonTextLabels(t *testing.T) {
	boxes := buildBoxes(
		[]postprocess.Box{box("Face", 0.9), box("Signature", 0.9), box("Last_name_ru", 0.9)},
		map[string]string{"Last_name_ru": "ИВАНОВ"},
	)
	want := []string{"visual", "visual", "text"}
	for i, b := range boxes {
		if b.Kind != want[i] {
			t.Errorf("box %d (%s): kind %q, want %q", i, b.Label, b.Kind, want[i])
		}
	}
}

// Fields come out in document READING order, which is neither alphabetical nor the
// library's insertion order.
func TestFieldsAreInReadingOrder(t *testing.T) {
	ocr := map[string]string{
		"Birth_date":     "06.01.1985",
		"Last_name_ru":   "ИВАНОВ",
		"Licence_number": "1234",
		"First_name_ru":  "ПЕТР",
	}
	fields := buildFields("SNILS_1996", ocr, nil, nil)
	got := make([]string, len(fields))
	for i, f := range fields {
		got[i] = f.Name
	}
	want := []string{"Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("order %v, want %v", got, want)
		}
	}
}

// A field the labels table does not know about is APPENDED alphabetically rather than
// dropped, so the API degrades gracefully when the library gains a field first.
func TestUnknownFieldsAreAppendedAlphabetically(t *testing.T) {
	fields := buildFields("SNILS_1996", map[string]string{
		"Zzz_new_field": "x",
		"Last_name_ru":  "ИВАНОВ",
		"Aaa_new_field": "y",
	}, nil, nil)
	got := make([]string, len(fields))
	for i, f := range fields {
		got[i] = f.Name
	}
	want := []string{"Last_name_ru", "Aaa_new_field", "Zzz_new_field"}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("order %v, want %v", got, want)
		}
	}
}

// A field's conf is the confidence of the box OWNING its text, not of any box sharing the
// label -- which is why the duplicate above must not overwrite it.
func TestFieldConfComesFromTheOwningBox(t *testing.T) {
	ocr := map[string]string{"Licence_number": "1234"}
	boxes := buildBoxes([]postprocess.Box{box("Licence_number", 0.71), box("Licence_number", 0.88)}, ocr)
	fields := buildFields("SNILS_1996", ocr, boxes, nil)
	if len(fields) != 1 {
		t.Fatalf("expected one field, got %d", len(fields))
	}
	if fields[0].Conf == nil || *fields[0].Conf != 0.88 {
		t.Fatalf("conf = %v, want 0.88 (the owning box)", fields[0].Conf)
	}
	// Both boxes are still linked: one field can legitimately own several.
	if len(fields[0].BoxIds) != 2 {
		t.Fatalf("box_ids = %v, want both boxes", fields[0].BoxIds)
	}
}

// The monospace check precedes the suffix check: Licence_number has no script suffix, and
// Birth_date would otherwise fall through to the "ru" default.
func TestFieldScript(t *testing.T) {
	cases := map[string]string{
		"Last_name_ru":            "ru",
		"Last_name_en":            "en",
		"Licence_number":          "num",
		"Birth_date":              "num",
		"Issue_organisation_code": "num",
		"Driver_class":            "ru",
		"Address":                 "ru",
	}
	for name, want := range cases {
		if got := FieldScript(name); got != want {
			t.Errorf("FieldScript(%q) = %q, want %q", name, got, want)
		}
	}
}

func TestDocTypeSplitting(t *testing.T) {
	if got := BaseDocType("INTPASSPORTADDR_ALL"); got != "INTPASSPORTADDR" {
		t.Errorf("base = %q", got)
	}
	if era := DocTypeEra("INTPASSPORTADDR_ALL"); era == nil || *era != "ALL" {
		t.Errorf("era = %v, want ALL (the UI renders it as a chip like any other)", era)
	}
	if got := BaseDocType("INN_EGRN_2026"); got != "INN_EGRN" {
		t.Errorf("INN_EGRN_2026 base = %q, want INN_EGRN", got)
	}
	if era := DocTypeEra("INN_EGRN_2026"); era == nil || *era != "2026" {
		t.Errorf("INN_EGRN_2026 era = %v, want 2026", era)
	}
	// No underscore: survivable, unlike the pipeline's own split.
	if got := BaseDocType("NONE"); got != "NONE" {
		t.Errorf("base = %q", got)
	}
	if era := DocTypeEra("NONE"); era != nil {
		t.Errorf("era = %v, want null", *era)
	}
}

func TestInnFieldsAreInReadingOrder(t *testing.T) {
	ocr := map[string]string{
		"Issue_organisation_code": "0012",
		"Licence_number":          "001234567887",
		"Birth_date":              "15.04.1990",
		"Last_name_ru":            "ТЕСТОВ",
		"Issue_organization_ru":   "ИФНС",
		"First_name_ru":           "ИВАН",
		"Issue_date":              "07.05.2022",
	}
	want := []string{
		"Last_name_ru", "First_name_ru", "Birth_date",
		"Licence_number", "Issue_date", "Issue_organization_ru", "Issue_organisation_code",
	}
	for _, docType := range []string{"INN_1999", "INN_2011", "INN_2017", "INN_EGRN_2026"} {
		fields := buildFields(docType, ocr, nil, nil)
		got := make([]string, len(fields))
		for i, f := range fields {
			got[i] = f.Name
		}
		if len(got) != len(want) {
			t.Fatalf("%s: got %v, want %v", docType, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: order %v, want %v", docType, got, want)
			}
		}
	}
}

// Requirement 4 of the spec: emit null, never omit. A key that vanishes fails the
// checker's key-set comparison for a reason nobody intended.
func TestEveryContractKeyIsPresentEvenWhenEmpty(t *testing.T) {
	raw, err := json.Marshal(Build(Input{DocType: "NONE", CanvasMissing: true}, false))
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]json.RawMessage
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"doc_type", "doc_type_base", "doc_type_era", "recognised",
		"device", "canvas", "coord_space", "coord_space_note", "boxes", "fields",
		"ocr", "quality", "timings", "address"} {
		if _, ok := got[key]; !ok {
			t.Errorf("key %q is absent; it must be present and null", key)
		}
	}
	if len(got) != 14 {
		t.Errorf("got %d top-level keys, want exactly 14: %v", len(got), keysOf(got))
	}
	// debug is the one key that may be absent, and only without --include-debug.
	if _, ok := got["debug"]; ok {
		t.Error("debug must be omitted unless include_debug is set")
	}
}

// An unrecognised document is a normal outcome the SPA renders as a state, not an error.
func TestNoneIsNotRecognisedButStillWellFormed(t *testing.T) {
	p := Build(Input{DocType: "NONE", CanvasMissing: true}, false)
	if p.Recognised {
		t.Error("NONE must not be reported as recognised")
	}
	if !p.Canvas.IsFallback {
		t.Error("a run with no canvas must set is_fallback")
	}
	if p.Canvas.Width != nil || p.Canvas.Height != nil {
		t.Error("a fallback canvas has null dimensions, not zeros")
	}
	// Empty collections, not null: the keys are non-nullable in the contract.
	if p.Boxes == nil || p.Fields == nil || p.Ocr == nil {
		t.Error("boxes, fields and ocr must be empty containers rather than null")
	}
}

// An empty doc_type yields a null base rather than an empty string, matching the
// reference's `base_doc_type(...) or None`.
func TestEmptyDocTypeYieldsNullBase(t *testing.T) {
	p := Build(Input{DocType: "", CanvasMissing: true}, false)
	if p.DocTypeBase != nil {
		t.Errorf("doc_type_base = %q, want null", *p.DocTypeBase)
	}
	if p.Recognised {
		t.Error("an empty doc_type is not recognised")
	}
}

func TestNumRoundsHalfToEvenAndRejectsNaN(t *testing.T) {
	// Half-to-even, matching Python's round(): 0.00005 -> 0.0000, 0.00015 -> 0.0002.
	if v := num(0.123456); v == nil || *v != 0.1235 {
		t.Errorf("num(0.123456) = %v, want 0.1235", v)
	}
	if v := num(float64(0) / 1); v == nil || *v != 0 {
		t.Errorf("num(0) = %v", v)
	}
	nan := func() float64 { var z float64; return z / z }()
	if v := num(nan); v != nil {
		t.Errorf("NaN must become null, got %v", *v)
	}
}

func keysOf(m map[string]json.RawMessage) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

// The address block is null for another document and for a page with no box and no line.
func TestNoAddressWithoutBoxesAndLines(t *testing.T) {
	if buildAddress(nil, nil) != nil {
		t.Fatal("an address block without a box or a line")
	}
}

// Lines and boxes line up, one box to a line: the boxes are rounded to four decimals, the angle
// to six.
func TestAnAlignedAddressCarriesTheBoxes(t *testing.T) {
	text := "Г. ПСКОВ"
	got := buildAddress(
		[]postprocess.ObbBox{{Cx: 664.31371, Cy: 184.58562, W: 90.01941, H: 19.769, Angle: 0.01600412,
			Conf: 0.68894, Label: "Living_region_ru"}},
		[]AddressLineInput{{Kind: "printed", PHandwritten: 0.0, Text: &text}})
	if got == nil || !got.Aligned || len(got.Lines) != 1 {
		t.Fatalf("%+v", got)
	}
	l := got.Lines[0]
	if l.ID != "o0" || l.Obbox == nil || *l.Obbox.Cx != 664.3137 || *l.Obbox.AngleRad != 0.016004 ||
		*l.Obbox.Conf != 0.6889 || *l.Obbox.Label != "Living_region_ru" {
		t.Errorf("%+v %+v", l, l.Obbox)
	}
}

// When a patch was skipped the two lists differ in length: the text stays, the geometry goes,
// so that no box is captioned with another line's text.
func TestAMisalignedAddressDropsTheGeometry(t *testing.T) {
	text := "Г. ПСКОВ"
	got := buildAddress(
		[]postprocess.ObbBox{{Cx: 1}, {Cx: 2}},
		[]AddressLineInput{{Kind: "printed", Text: &text}})
	if got == nil || got.Aligned || got.Lines[0].Obbox != nil || got.Lines[0].Text == nil {
		t.Fatalf("%+v", got)
	}
}

// A handwritten line has a score and no text; the key is present and null.
func TestAHandwrittenLineHasNoText(t *testing.T) {
	got := buildAddress(
		[]postprocess.ObbBox{{Cx: 1}},
		[]AddressLineInput{{Kind: "handwritten", PHandwritten: 0.99997908}})
	blob, err := json.Marshal(got.Lines[0])
	if err != nil {
		t.Fatal(err)
	}
	var back map[string]any
	_ = json.Unmarshal(blob, &back)
	if v, has := back["text"]; !has || v != nil {
		t.Errorf("text %v (present %v)", v, has)
	}
	if back["p_handwritten"] != 1.0 {
		t.Errorf("p_handwritten %v", back["p_handwritten"])
	}
}

func TestVisarusLabelsScriptAndOrder(t *testing.T) {
	if got := BaseDocType("VISARUS_ALL"); got != "VISARUS" {
		t.Errorf("BaseDocType(VISARUS_ALL) = %q, want VISARUS", got)
	}
	if era := DocTypeEra("VISARUS_ALL"); era == nil || *era != "ALL" {
		t.Errorf("DocTypeEra(VISARUS_ALL) = %v, want ALL", era)
	}

	wantLabels := map[string]string{
		"Stay_from":         "Entry from",
		"Stay_to":           "Stay until",
		"Citizenship":       "Citizenship",
		"Visa_number":       "Visa ID",
		"Visit_purpose":     "Purpose of entry",
		"Inviting_party":    "Invited by",
		"Invitation_number": "Invitation number",
		"MRZ":               "MRZ",
	}
	for field, want := range wantLabels {
		if got := FieldDisplay(field); got != want {
			t.Errorf("FieldDisplay(%q) = %q, want %q", field, got, want)
		}
	}

	wantScripts := map[string]string{
		"Stay_from":         "num",
		"Stay_to":           "num",
		"Visa_number":       "num",
		"Invitation_number": "num",
		"Citizenship":       "ru",
		"Visit_purpose":     "ru",
		"Inviting_party":    "ru",
		"MRZ":               "ru",
		"Last_name_en":      "en",
	}
	for field, want := range wantScripts {
		if got := FieldScript(field); got != want {
			t.Errorf("FieldScript(%q) = %q, want %q", field, got, want)
		}
	}

	ordered := OrderFields("VISARUS_ALL", []string{
		"MRZ", "Stay_to", "Visa_number", "Last_name_ru", "Stay_from", "Licence_number",
	})
	wantOrder := []string{
		"Last_name_ru", "Licence_number", "Visa_number", "Stay_from", "Stay_to", "MRZ",
	}
	if len(ordered) != len(wantOrder) {
		t.Fatalf("OrderFields len = %d, want %d (%v)", len(ordered), len(wantOrder), ordered)
	}
	for i := range wantOrder {
		if ordered[i] != wantOrder[i] {
			t.Fatalf("OrderFields = %v, want %v", ordered, wantOrder)
		}
	}

	ocr := map[string]string{
		"MRZ":               "VMOHAMMADI<<ZAHRA<<<<<<<<<<<<<<<<<<<<<<<<<<1\nS73896516<<<3UT03103979F7724692470ZZ02032001",
		"Inviting_party":    "ООО РОСЭКСПОРТ",
		"Visit_purpose":     "ДЕЛОВАЯ",
		"Stay_to":           "11.06.25",
		"Stay_from":         "12.05.25",
		"Issue_date":        "28.04.25",
		"Invitation_number": "772469247",
		"Visa_number":       "3З0203200",
		"Licence_number":    "S73896516",
		"Sex_ru":            "Ж",
		"Birth_date":        "31.03.1997",
		"Citizenship":       "ИРАН",
		"First_name_en":     "ZAHRA",
		"Last_name_en":      "MOHAMMADI",
		"First_name_ru":     "ЗАХРА",
		"Last_name_ru":      "МОХАММАДИ",
	}
	fields := buildFields("VISARUS_ALL", ocr, nil, map[string]string{"Birth_date": "31.03.1997"})
	wantFull := []string{
		"Last_name_ru", "First_name_ru", "Last_name_en", "First_name_en",
		"Citizenship", "Birth_date", "Sex_ru",
		"Licence_number", "Visa_number", "Invitation_number",
		"Issue_date", "Stay_from", "Stay_to",
		"Visit_purpose", "Inviting_party", "MRZ",
	}
	if len(fields) != len(wantFull) {
		t.Fatalf("buildFields len = %d, want %d", len(fields), len(wantFull))
	}
	for i, w := range wantFull {
		if fields[i].Name != w {
			t.Fatalf("fields[%d].Name = %q, want %q", i, fields[i].Name, w)
		}
	}
}
