package pipeline

import "testing"

// A digit date joins with '.', but a date spelled out in WORDS ("31 октября 1998") joins
// with spaces -- joining those with '.' would produce "31.октября.1998". SNILS is worded by
// definition; a birth certificate is worded by content (the 2018 blank spells every date
// out, the 1998 blank keeps a digit Birth_date).
func TestJoinFieldDateSeparatorFollowsContent(t *testing.T) {
	if got := joinField(map[string]string{}, "Birth_date", "DL",
		[]string{"06", "01", "1985"}); got != "06.01.1985" {
		t.Fatalf("got %q, want 06.01.1985", got)
	}
	if got := joinField(map[string]string{}, "Birth_date", "SNILS",
		[]string{"26", "СЕНТЯБРЯ", "1997"}); got != "26 СЕНТЯБРЯ 1997" {
		t.Fatalf("got %q, want the space-joined form", got)
	}
	if got := joinField(map[string]string{}, "Birth_date", "BIRTHCERT",
		[]string{"15", "ОКТЯБРЯ", "2020", "Г."}); got != "15 ОКТЯБРЯ 2020 Г." {
		t.Fatalf("got %q, want the space-joined form", got)
	}
	if got := joinField(map[string]string{}, "Birth_date", "BIRTHCERT",
		[]string{"22", "06", "2010"}); got != "22.06.2010" {
		t.Fatalf("got %q, want 22.06.2010 -- the 1998 blank's digit birth date", got)
	}
}

// The date test is a case-insensitive SUBSTRING of the label, so Issue_date,
// Expiration_date and Birth_date all match -- and so would anything else containing it.
func TestJoinFieldDetectsDateBySubstring(t *testing.T) {
	for _, label := range []string{"Issue_date", "Expiration_date", "Birth_date"} {
		if got := joinField(map[string]string{}, label, "DL", []string{"1", "2"}); got != "1.2" {
			t.Errorf("%s: got %q, want the dot-joined form", label, got)
		}
	}
	if got := joinField(map[string]string{}, "Last_name_ru", "DL",
		[]string{"1", "2"}); got != "1 2" {
		t.Fatalf("a non-date field must space-join, got %q", got)
	}
}

// Runs of whitespace are collapsed to a single space and trimmed, matching Python's
// re.sub(r'\s+', ' ', ...).strip().
func TestJoinFieldCollapsesWhitespaceRuns(t *testing.T) {
	got := joinField(map[string]string{}, "Last_name_ru", "DL", []string{"A", "", "", "B"})
	if got != "A B" {
		t.Fatalf("got %q, want %q", got, "A B")
	}
	got = joinField(map[string]string{}, "Issue_organization_ru", "INTPASSPORT",
		[]string{"  УМВД   РОССИИ ", " ПО   ТОМСКОЙ  "})
	if got != "УМВД РОССИИ ПО ТОМСКОЙ" {
		t.Fatalf("got %q, want %q", got, "УМВД РОССИИ ПО ТОМСКОЙ")
	}
}

// Surrounding whitespace is trimmed, so a field whose words are all empty comes out
// empty rather than as a run of spaces.
func TestJoinFieldTrims(t *testing.T) {
	if got := joinField(map[string]string{}, "Last_name_ru", "DL", []string{"", ""}); got != "" {
		t.Fatalf("got %q, want empty", got)
	}
}

// A non-date field APPENDS to an existing value rather than replacing it. Inert on the
// serial path (each label is visited once) but carried faithfully, because the reference
// relies on the accumulated dict and the address path can pre-populate it.
func TestJoinFieldAppendsToExistingValue(t *testing.T) {
	acc := map[string]string{"Birth_place_ru": "ТОМСКАЯ"}
	if got := joinField(acc, "Birth_place_ru", "INTPASSPORT",
		[]string{"ОБЛАСТЬ"}); got != "ТОМСКАЯ ОБЛАСТЬ" {
		t.Fatalf("got %q, want the appended form", got)
	}
}

// A DATE field, by contrast, ignores any accumulated value entirely -- its branch
// assigns rather than appends.
func TestJoinFieldDateIgnoresAccumulator(t *testing.T) {
	acc := map[string]string{"Issue_date": "01.01.2000"}
	if got := joinField(acc, "Issue_date", "DL", []string{"28", "06", "2016"}); got != "28.06.2016" {
		t.Fatalf("got %q, want the date to replace, not append", got)
	}
}

// The OCR routing compares the BARE type with == "SNILS", which the '<TYPE>_<YEAR>'
// label never equals -- so the split has to happen, and a label with no underscore must
// not be an error.
func TestSplitDocType(t *testing.T) {
	cases := []struct{ in, bare, year string }{
		{"SNILS_1996", "SNILS", "1996"},
		{"INTPASSPORT_2011", "INTPASSPORT", "2011"},
		{"INTPASSPORTADDR_ALL", "INTPASSPORTADDR", "ALL"},
		{"SNILS", "SNILS", ""},
		{"", "", ""},
	}
	for _, c := range cases {
		bare, year := SplitDocType(c.in)
		if bare != c.bare || year != c.year {
			t.Errorf("SplitDocType(%q) = (%q,%q), want (%q,%q)", c.in, bare, year, c.bare, c.year)
		}
	}
}

// Verifies Wave 2.1 (SNILS whole-line routes all SNILS fields to cyr, legacy keeps parity)
// and Wave 2.3 (INTPASSPORT numeric fields route to cyr while MRZ stays lat; STS_2019
// Vehicle_make_ru routes to lat; DL whole-line Latin fields route to lat).
func TestWordEngineRouting(t *testing.T) {
	snils := MakeOcrOptions("SNILS")
	intp := MakeOcrOptions("INTPASSPORT")
	dl := MakeOcrOptions("DL")
	sts := MakeOcrOptions("STS")

	cases := []struct {
		name      string
		opts      OcrOptions
		docType   string
		year      string
		field     string
		wholeLine bool
		wordIdx   int
		want      string
	}{
		{"snils_whole_birth_date", snils, "SNILS", "1996", "Birth_date", true, 0, "cyr"},
		{"snils_whole_issue_date", snils, "SNILS", "1996", "Issue_date", true, 0, "cyr"},
		{"snils_whole_licence", snils, "SNILS", "1996", "Licence_number", true, 0, "cyr"},
		{"snils_split_date_even", snils, "SNILS", "1996", "Birth_date", false, 0, "lat"},
		{"snils_split_date_odd", snils, "SNILS", "1996", "Birth_date", false, 1, "cyr"},
		{"snils_split_date_year", snils, "SNILS", "1996", "Birth_date", false, 2, "lat"},
		{"intp_issue_date", intp, "INTPASSPORT", "2011", "Issue_date", false, 0, "cyr"},
		{"intp_exp_date", intp, "INTPASSPORT", "2011", "Expiration_date", false, 0, "cyr"},
		{"intp_birth_date", intp, "INTPASSPORT", "2011", "Birth_date", false, 0, "cyr"},
		{"intp_org_code", intp, "INTPASSPORT", "2011", "Issue_organisation_code", false, 0, "cyr"},
		{"intp_mrz", intp, "INTPASSPORT", "2011", "MRZ", false, 0, "lat"},
		{"dl_driver_class_whole", dl, "DL", "2020", "Driver_class", true, 0, "lat"},
		{"dl_licence_whole", dl, "DL", "2020", "Licence_number", true, 0, "lat"},
		{"sts_2019_make_ru", sts, "STS", "2019", "Vehicle_make_ru", true, 0, "lat"},
		{"sts_2010_make_ru", sts, "STS", "2010", "Vehicle_make_ru", true, 0, "cyr"},
		{"sts_make_en", sts, "STS", "2019", "Vehicle_make_en", true, 0, "lat"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := wordEngine(tc.field, tc.docType, tc.year, tc.opts, tc.wholeLine, tc.wordIdx); got != tc.want {
				t.Errorf("wordEngine(%s, %s/%s, whole=%v, i=%d) = %q, want %q",
					tc.field, tc.docType, tc.year, tc.wholeLine, tc.wordIdx, got, tc.want)
			}
		})
	}
}
