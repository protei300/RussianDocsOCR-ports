package pipeline

import (
	"reflect"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
)

// Mirrors reference/tests/test_mixed_script_ocr.py unit tests (no ONNX models required).

type stubOcrReader struct {
	text         string
	alpha        []rune
	probs        []float32
	steps        int
	classes      int
	calls        int
	probCalls    int
	lastPatchW   int
	lastPatchH   int
	lastFixField string
}

func (s *stubOcrReader) Predict(patch imaging.Image) (string, error) {
	s.calls++
	if !patch.Empty() {
		s.lastPatchW = patch.Width()
		s.lastPatchH = patch.Height()
	}
	return s.text, nil
}

func (s *stubOcrReader) PredictProbs(patch imaging.Image) ([]float32, int, int, error) {
	s.probCalls++
	if !patch.Empty() {
		s.lastPatchW = patch.Width()
		s.lastPatchH = patch.Height()
	}
	return s.probs, s.steps, s.classes, nil
}

func (s *stubOcrReader) Alphabet() []rune {
	return s.alpha
}

func (s *stubOcrReader) FixErrors(fieldType, text string) string {
	s.lastFixField = fieldType
	return text
}

func TestRomanTableCovers1To39(t *testing.T) {
	if len(roman1To39) != 39 {
		t.Fatalf("len(roman1To39) = %d, want 39", len(roman1To39))
	}
	if roman1To39[0] != "I" || roman1To39[3] != "IV" || roman1To39[13] != "XIV" || roman1To39[38] != "XXXIX" {
		t.Fatalf("unexpected Roman table entries: [0]=%q [3]=%q [13]=%q [38]=%q",
			roman1To39[0], roman1To39[3], roman1To39[13], roman1To39[38])
	}
}

func TestRomanCtcViterbiDecodesCleanPaths(t *testing.T) {
	cases := []struct {
		expected string
		seq      []int
	}{
		{"I", []int{0, 1, 0, 0}},
		{"II", []int{0, 1, 0, 1, 0}},
		{"III", []int{1, 0, 1, 0, 1}},
		{"IV", []int{0, 1, 1, 2, 2, 0}},
		{"XIV", []int{0, 3, 1, 2, 0}},
		{"XXVIII", []int{3, 0, 3, 2, 1, 0, 1, 0, 1}},
		{"XXXIX", []int{3, 0, 3, 0, 3, 1, 3}},
	}
	for _, tc := range cases {
		T := len(tc.seq)
		probs := make([]float64, T*4)
		for i := range probs {
			probs[i] = 1e-4
		}
		for step, cls := range tc.seq {
			probs[step*4+cls] = 0.9997
		}
		lp := makeRegretLogp(probs, T, 4, regretLogpEps)
		lp4 := make([][4]float64, T)
		for step := 0; step < T; step++ {
			lp4[step] = [4]float64{lp[step*4], lp[step*4+1], lp[step*4+2], lp[step*4+3]}
		}
		if got := romanCtcViterbi(lp4); got != tc.expected {
			t.Errorf("seq %v: got %q, want %q", tc.seq, got, tc.expected)
		}
	}
	if got := romanCtcViterbi(nil); got != "" {
		t.Errorf("empty input: got %q, want empty", got)
	}
}

func TestCyr2CharBackwardViterbiHandlesDistinctAndRepeatedLetters(t *testing.T) {
	chars := []rune(rusLetters)
	K := len(chars)
	for _, expected := range []string{"МЮ", "ТВ", "АА", "ВС", "ЯЯ"} {
		er := []rune(expected)
		i1 := indexRune(chars, er[0])
		i2 := indexRune(chars, er[1])
		// Insert a blank between letters so repeated letters ("АА", "ЯЯ") are valid CTC.
		T := 6
		C := K + 1
		probs := make([]float64, T*C)
		for i := range probs {
			probs[i] = 1e-4
		}
		probs[0*C+0] = 0.99
		probs[1*C+i1+1] = 0.99
		probs[2*C+0] = 0.99
		probs[3*C+i2+1] = 0.99
		probs[4*C+i2+1] = 0.99
		probs[5*C+0] = 0.99

		lp := makeRegretLogp(probs, T, C, regretLogpEps)
		lpB := make([]float64, T)
		lpC := make([]float64, T*K)
		for step := 0; step < T; step++ {
			lpB[step] = lp[step*C]
			copy(lpC[step*K:(step+1)*K], lp[step*C+1:(step+1)*C])
		}
		if got := ctcBest2CharSuffix(lpB, lpC, chars); got != expected {
			t.Errorf("%q: got %q", expected, got)
		}
	}
	if got := ctcBest2CharSuffix([]float64{0}, make([]float64, K), chars); got != "" {
		t.Errorf("T=1: got %q, want empty", got)
	}
}

func TestDecodeBirthcertSeriesWithStubs(t *testing.T) {
	patch := imaging.NewFilled(32, 100, 0, 0, 0)
	defer patch.Close()

	cyrAlpha := []rune("-" + rusLetters)
	cyrC := len(cyrAlpha) + 1
	cyrT := 10
	cyrProbs := make([]float32, cyrT*cyrC)
	for i := range cyrProbs {
		cyrProbs[i] = 1e-4
	}
	hyphenCls := indexRune(cyrAlpha, '-') + 1
	mCls := indexRune(cyrAlpha, 'М') + 1
	yuCls := indexRune(cyrAlpha, 'Ю') + 1

	cyrProbs[0*cyrC+0] = 0.99
	cyrProbs[1*cyrC+0] = 0.99
	cyrProbs[2*cyrC+0] = 0.99
	cyrProbs[3*cyrC+hyphenCls] = 0.95 // t_star = 3
	cyrProbs[4*cyrC+0] = 0.99
	cyrProbs[5*cyrC+mCls] = 0.99
	cyrProbs[6*cyrC+0] = 0.99
	cyrProbs[7*cyrC+yuCls] = 0.99
	cyrProbs[8*cyrC+yuCls] = 0.99
	cyrProbs[9*cyrC+0] = 0.99

	// Use alias '1' for 'I' and 'V' to exercise alias pooling in decodeBirthcertSeries.
	latAlpha := []rune("1IL|VX")
	latC := len(latAlpha) + 1
	latT := 5
	latProbs := make([]float32, latT*latC)
	for i := range latProbs {
		latProbs[i] = 1e-4
	}
	oneCls := indexRune(latAlpha, '1') + 1
	vCls := indexRune(latAlpha, 'V') + 1
	latProbs[0*latC+0] = 0.99
	latProbs[1*latC+oneCls] = 0.99
	latProbs[2*latC+0] = 0.99
	latProbs[3*latC+vCls] = 0.99
	latProbs[4*latC+0] = 0.99

	cyrStub := &stubOcrReader{alpha: cyrAlpha, probs: cyrProbs, steps: cyrT, classes: cyrC}
	latStub := &stubOcrReader{alpha: latAlpha, probs: latProbs, steps: latT, classes: latC}

	got, fired, err := decodeBirthcertSeries(patch, cyrStub, latStub, "FALLBACK")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !fired || got != "IV-МЮ" {
		t.Fatalf("got (%q, %v), want (%q, true)", got, fired, "IV-МЮ")
	}
	// t_star=3, T=10, w=100 -> x_star=round(3.5/10*100)=35, x_l=round(35+0.03*100)=38.
	if latStub.lastPatchW != 38 || latStub.lastPatchH != 32 {
		t.Errorf("left crop size = %dx%d, want 38x32", latStub.lastPatchW, latStub.lastPatchH)
	}

	// Below hyphen probability threshold -> must not fire and must not call Latin OCR.
	cyrProbs[3*cyrC+hyphenCls] = 0.005
	latStub.probCalls = 0
	got, fired, err = decodeBirthcertSeries(patch, cyrStub, latStub, "FALLBACK")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if fired || got != "FALLBACK" || latStub.probCalls != 0 {
		t.Fatalf("below threshold: got (%q, %v, latCalls=%d), want (FALLBACK, false, 0)",
			got, fired, latStub.probCalls)
	}
}

func TestDropBirthcertNumSignRemovesSpuriousMiddleToken(t *testing.T) {
	cases := []struct {
		words []string
		fired bool
		want  []string
	}{
		{[]string{"III-МЮ", "Х", "961147"}, true, []string{"III-МЮ", "961147"}},
		{[]string{"IV-НА", "9", "450437"}, true, []string{"IV-НА", "450437"}},
		{[]string{"II-МЮ", "№", "715330"}, true, []string{"II-МЮ", "715330"}},
		// Must not drop if series did not fire or middle is a multi-digit number.
		{[]string{"0КВ", "М", "000000"}, false, []string{"0КВ", "М", "000000"}},
		{[]string{"II-МЮ", "12", "715330"}, true, []string{"II-МЮ", "12", "715330"}},
		{[]string{"II-МЮ", "715330"}, true, []string{"II-МЮ", "715330"}},
	}
	for _, tc := range cases {
		if got := dropBirthcertNumSign(tc.words, tc.fired); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("dropBirthcertNumSign(%v, %v) = %v, want %v", tc.words, tc.fired, got, tc.want)
		}
	}
}

func TestStsLastNameRuIsInNeededSplit(t *testing.T) {
	opts := optionsSTS()
	if !opts.NeedsSplit("Last_name_ru") {
		t.Error("Last_name_ru must be in optionsSTS().NeededSplit")
	}
	if opts.NeedsSplit("Type_approval") {
		t.Error("Type_approval must NOT be in optionsSTS().NeededSplit")
	}
}

func TestStsBodyNumberFallbackSkipsValidVinsAndRecoversAbsent(t *testing.T) {
	patch := imaging.NewFilled(32, 160, 0, 0, 0)
	defer patch.Close()
	patches := []imaging.Image{patch}

	cyr := &stubOcrReader{text: "ОТСУТСТВУЕТ"}
	// Valid VIN -> zero Cyrillic OCR calls.
	got, err := resolveStsBodyNumber("WF0DXXGAJD1A00001", patches, cyr)
	if err != nil || got != "WF0DXXGAJD1A00001" || cyr.calls != 0 {
		t.Fatalf("valid VIN: got (%q, err=%v, calls=%d), want (WF0DXXGAJD1A00001, nil, 0)", got, err, cyr.calls)
	}
	// Garbled ОТСУТСТВУЕТ read by Latin -> triggers Cyrillic & recovers.
	got, err = resolveStsBodyNumber("0TCYTCTBYET", patches, cyr)
	if err != nil || got != "ОТСУТСТВУЕТ" || cyr.calls != 1 {
		t.Fatalf("garbled absent: got (%q, err=%v, calls=%d), want (ОТСУТСТВУЕТ, nil, 1)", got, err, cyr.calls)
	}
	// Triggered but Cyrillic does NOT read an absence word -> keep original Latin.
	cyrOther := &stubOcrReader{text: "АБВГДЕЖЗ"}
	got, err = resolveStsBodyNumber("ABCDEFGH", patches, cyrOther)
	if err != nil || got != "ABCDEFGH" || cyrOther.calls != 1 {
		t.Fatalf("non-absent cyr: got (%q, err=%v, calls=%d), want (ABCDEFGH, nil, 1)", got, err, cyrOther.calls)
	}
}

func TestStsChassisNumberFallbackSkipsAbsentAndRecoversVin(t *testing.T) {
	patch := imaging.NewFilled(32, 160, 0, 0, 0)
	defer patch.Close()
	patches := []imaging.Image{patch}

	lat := &stubOcrReader{text: "JTEBU29J005012345"}
	// Normal Cyrillic ОТСУТСТВУЕТ -> zero Latin OCR calls.
	got, err := resolveStsChassisNumber("ОТСУТСТВУЕТ", patches, lat)
	if err != nil || got != "ОТСУТСТВУЕТ" || lat.calls != 0 {
		t.Fatalf("normal absent: got (%q, err=%v, calls=%d), want (ОТСУТСТВУЕТ, nil, 0)", got, err, lat.calls)
	}
	// Garbled VIN read by Cyrillic -> triggers Latin & recovers.
	got, err = resolveStsChassisNumber("ТЕВИ29005012345", patches, lat)
	if err != nil || got != "JTEBU29J005012345" || lat.calls != 1 {
		t.Fatalf("garbled VIN: got (%q, err=%v, calls=%d), want (JTEBU29J005012345, nil, 1)", got, err, lat.calls)
	}
}

func TestStsTypeApprovalFixesTcAndEaesWithoutSplittingDots(t *testing.T) {
	patch := imaging.NewFilled(32, 240, 0, 0, 0)
	defer patch.Close()
	patches := []imaging.Image{patch}

	cyrNoop := &stubOcrReader{text: ""}
	// TC -> ТС with 0 extra OCR calls and dots intact.
	got, err := resolveStsTypeApproval("TCRUE-JP.SA01.34108", patches, cyrNoop)
	if err != nil || got != "ТС RU E-JP.SA01.34108" || cyrNoop.calls != 0 {
		t.Fatalf("TC prefix: got (%q, err=%v, calls=%d), want (ТС RU E-JP.SA01.34108, nil, 0)", got, err, cyrNoop.calls)
	}
	// Garbled ЕАЭС -> probes left 28% with OCRCyrillic.
	cyrEaes := &stubOcrReader{text: "ЕАЭС"}
	got, err = resolveStsTypeApproval("FACRUE-RU.MT02.00123", patches, cyrEaes)
	if err != nil || got != "ЕАЭС RU E-RU.MT02.00123" || cyrEaes.calls != 1 {
		t.Fatalf("EAES prefix: got (%q, err=%v, calls=%d), want (ЕАЭС RU E-RU.MT02.00123, nil, 1)", got, err, cyrEaes.calls)
	}
	// 0.28 * 240 = 67.2 -> round(67.2) = 67.
	if cyrEaes.lastPatchW != 67 || cyrEaes.lastPatchH != 32 {
		t.Errorf("left probe size = %dx%d, want 67x32", cyrEaes.lastPatchW, cyrEaes.lastPatchH)
	}
	// Unrelated string untouched.
	got, err = resolveStsTypeApproval("UNKNOWN123", patches, cyrNoop)
	if err != nil || got != "UNKNOWN123" || cyrNoop.calls != 0 {
		t.Fatalf("unrelated: got (%q, err=%v, calls=%d), want (UNKNOWN123, nil, 0)", got, err, cyrNoop.calls)
	}
	// Latin-only EA3C fallback when Cyrillic probe returns empty.
	got, err = resolveStsTypeApproval("EA3CRU E-RU.MT02.00123", patches, cyrNoop)
	if err != nil || got != "ЕАЭС RU E-RU.MT02.00123" || cyrNoop.calls != 1 {
		t.Fatalf("EA3C fallback: got (%q, err=%v, calls=%d), want (ЕАЭС RU E-RU.MT02.00123, nil, 1)", got, err, cyrNoop.calls)
	}
}

func TestAbsentPredicates(t *testing.T) {
	if !looksLikeAbsentCyr("ОТСУТСТВУЕТ") {
		t.Error("expected ОТСУТСТВУЕТ to match looksLikeAbsentCyr")
	}
	if !looksLikeAbsentCyr("ОТСУТСТВУЕГ") {
		t.Error("expected ОТСУТСТВУЕГ to match looksLikeAbsentCyr")
	}
	if looksLikeAbsentCyr("ХТА210990123456") {
		t.Error("expected ХТА210990123456 not to match looksLikeAbsentCyr")
	}
	if !looksLikeAbsentLat("OTCYTCTBYET") {
		t.Error("expected OTCYTCTBYET to match looksLikeAbsentLat")
	}
	if !looksLikeAbsentLat("0TCYTCTBYET") {
		t.Error("expected 0TCYTCTBYET to match looksLikeAbsentLat")
	}
	if looksLikeAbsentLat("XTA210990123456") {
		t.Error("expected XTA210990123456 not to match looksLikeAbsentLat")
	}
}

func TestCleanStsOcrField(t *testing.T) {
	cases := []struct {
		field    string
		src      string
		expected string
	}{
		{"Last_name_ru", `ООО """""""РОМАШКА"""""""`, `ООО "РОМАШКА"`},
		{"Last_name_ru", `ПАО """ЭНЕРГОСБЫТ"""""""`, `ПАО "ЭНЕРГОСБЫТ"`},
		{"Last_name_ru", `"""АО""""УРАЛСТРОЙ"""""""`, `АО "УРАЛСТРОЙ"`},
		{"Last_name_ru", `"""ООО""""РОМАШКА"""""""`, `ООО "РОМАШКА"`},
		{"Last_name_ru", `О00 """""""РОМАШКА"""""""`, `ООО "РОМАШКА"`},
		{"Last_name_ru", `000 """"""АВТОТРЕЙД"""""""`, `ООО "АВТОТРЕЙД"`},
		{"Last_name_ru", `О0О """""""РОМАШКА"""""""`, `ООО "РОМАШКА"`},
		{"Last_name_ru", `000 РОМАШКА`, `ООО РОМАШКА`},
		{"Last_name_ru", `000 """""""АЛЬФА""" """ЛИЗИНГ"""""""`, `ООО "АЛЬФА ЛИЗИНГ"`},
		{"Special_marks", `ЛИЗИНГОДАТЕЛЬ ООО """""""ГАЗПРОМБАНК""" """ЛИЗИНГ""""""" ДОГОВОР`,
			`ЛИЗИНГОДАТЕЛЬ ООО "ГАЗПРОМБАНК ЛИЗИНГ" ДОГОВОР`},
		{"Special_marks", `СОБСТВЕННИК ТС 000 """""""АЛЬФА-ЛИЗИНГ"""""" ЛИЗИНГОПОЛУЧАТЕЛЬ`,
			`СОБСТВЕННИК ТС ООО "АЛЬФА-ЛИЗИНГ" ЛИЗИНГОПОЛУЧАТЕЛЬ`},
		{"Special_marks", `ДОГОВОР 000 ОТ 01.01.2020`, `ДОГОВОР 000 ОТ 01.01.2020`},
		{"Last_name_ru", `ГК "А" """""""РОМАШКА"""""""`, `ГК "А" "РОМАШКА"`},
		{"Issue_date", `"""28""2019`, `28 2019`},
		{"Issue_date", `05.03.2025`, `05.03.2025`},
		{"Last_name_ru", `ИВАНОВ`, `ИВАНОВ`},
		{"Last_name_en", `"OOO""ROMASHKA"""`, `"OOO"ROMASHKA"`},
	}
	for _, tc := range cases {
		if got := cleanStsOcrField(tc.field, tc.src); got != tc.expected {
			t.Errorf("cleanStsOcrField(%q, %q) = %q, want %q", tc.field, tc.src, got, tc.expected)
		}
	}
}

func TestIsSpreadDocType(t *testing.T) {
	spreads := []string{
		"INTPASSPORT_1997",
		"INTPASSPORT_2011",
		"INTPASSPORTADDR_ALL",
		"EXTPASSPORT_2003",
		"EXTPASSPORT_2010",
		"extpassport",
	}
	for _, dt := range spreads {
		if !isSpreadDocType(dt) {
			t.Errorf("isSpreadDocType(%q) = false, want true", dt)
		}
	}
	singles := []string{
		"STS_1996",
		"STS_2019",
		"STSBACK_2019",
		"BIRTHCERT_1998",
		"BIRTHCERT_2018",
		"DL_2011",
		"SNILS_1996",
		"NONE",
		"",
	}
	for _, dt := range singles {
		if isSpreadDocType(dt) {
			t.Errorf("isSpreadDocType(%q) = true, want false", dt)
		}
	}
}
