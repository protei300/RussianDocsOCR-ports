package pipeline

import (
	"math"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
)

// Targeted dual-script OCR resolvers for fields that mix Latin and Cyrillic.
// Port of document_processing/pipeline/mixed_script.py.

// ocrReader is the minimal OCR engine contract used by mixed-script resolvers.
// *modules.OcrEngine satisfies it; unit tests provide an in-memory stub without ONNX models.
type ocrReader interface {
	Predict(patch imaging.Image) (string, error)
	PredictProbs(patch imaging.Image) ([]float32, int, int, error)
	Alphabet() []rune
	FixErrors(fieldType, text string) string
}

var _ ocrReader = (*modules.OcrEngine)(nil)

const (
	rusLetters    = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
	ctcNegInf     = -1e30
	regretLogpEps = 1e-7
)

var (
	// Statutory ZAGS birth-certificate series cover Roman numerals I..XXXIX.
	roman1To39 []string
	romanExt   [][]int
	romanSkip  [][]bool
	romanEnd1  []int
	romanEnd2  []int

	absentCyrTarget = []rune("ОТСУТСТВУЕТ")
	eaesTarget      = []rune("ЕАЭС")

	taTcRe      = regexp.MustCompile(`^TC\s*RU\s*([CE]-.+)$`)
	taGenRe     = regexp.MustCompile(`^([A-Z0-9]{2,5})\s*RU\s*([CE]-.+)$`)
	taEaesLatRe = regexp.MustCompile(`^EA[3E9B8S]C$`)

	stsDquoteRun     = regexp.MustCompile(`"{2,}`)
	stsUnsplitQuoted = regexp.MustCompile(`^"{2,}([^"\s]+)"+([^"\s]+)"{2,}$`)
)

func init() {
	roman1To39 = make([]string, 39)
	for i := 1; i <= 39; i++ {
		roman1To39[i-1] = intToRoman(i)
	}
	romanExt, romanSkip, romanEnd1, romanEnd2 = prepRomanTables(roman1To39)
}

func intToRoman(n int) string {
	vals := []struct {
		v int
		s string
	}{
		{100, "C"}, {90, "XC"}, {50, "L"}, {40, "XL"},
		{10, "X"}, {9, "IX"}, {5, "V"}, {4, "IV"}, {1, "I"},
	}
	var b strings.Builder
	for _, pair := range vals {
		for n >= pair.v {
			b.WriteString(pair.s)
			n -= pair.v
		}
	}
	return b.String()
}

func prepRomanTables(romans []string) ([][]int, [][]bool, []int, []int) {
	n := len(romans)
	extMat := make([][]int, n)
	skipMat := make([][]bool, n)
	end1 := make([]int, n)
	end2 := make([]int, n)
	for i, r := range romans {
		ext := make([]int, 0, 2*len(r)+1)
		ext = append(ext, 0)
		for j := 0; j < len(r); j++ {
			var cls int
			switch r[j] {
			case 'I':
				cls = 1
			case 'V':
				cls = 2
			case 'X':
				cls = 3
			}
			ext = append(ext, cls, 0)
		}
		sk := make([]bool, len(ext))
		for s := 2; s < len(ext); s++ {
			if ext[s] != 0 && ext[s] != ext[s-2] {
				sk[s] = true
			}
		}
		extMat[i] = ext
		skipMat[i] = sk
		end1[i] = len(ext) - 1
		end2[i] = len(ext) - 2
	}
	return extMat, skipMat, end1, end2
}

// makeRegretLogp converts a flattened [steps, classes] probability matrix into per-row
// regret log-probabilities in float64, subtracting the row maximum across ALL classes.
func makeRegretLogp(probs []float64, steps, classes int, eps float64) []float64 {
	if steps <= 0 || classes <= 0 {
		return nil
	}
	out := make([]float64, steps*classes)
	for t := 0; t < steps; t++ {
		base := t * classes
		rowMax := math.Inf(-1)
		for c := 0; c < classes; c++ {
			v := probs[base+c]
			if v < eps {
				v = eps
			} else if v > 1.0 {
				v = 1.0
			}
			lp := math.Log(v)
			out[base+c] = lp
			if c == 0 || lp > rowMax {
				rowMax = lp
			}
		}
		for c := 0; c < classes; c++ {
			out[base+c] -= rowMax
		}
	}
	return out
}

// romanCtcViterbi returns the best Roman numeral in I..XXXIX over [T, 4] regret log-probs
// ordered as [blank, I, V, X].
func romanCtcViterbi(logp4 [][4]float64) string {
	T := len(logp4)
	if T == 0 {
		return ""
	}
	bestIdx := 0
	bestScore := math.Inf(-1)

	for i, ext := range romanExt {
		L := len(ext)
		skip := romanSkip[i]
		prev := make([]float64, L)
		cur := make([]float64, L)
		for s := 0; s < L; s++ {
			prev[s] = ctcNegInf
		}
		prev[0] = logp4[0][ext[0]]
		prev[1] = logp4[0][ext[1]]

		for t := 1; t < T; t++ {
			row := logp4[t]
			for s := 0; s < L; s++ {
				best := prev[s]
				if s >= 1 && prev[s-1] > best {
					best = prev[s-1]
				}
				if skip[s] && s >= 2 && prev[s-2] > best {
					best = prev[s-2]
				}
				cur[s] = best + row[ext[s]]
			}
			prev, cur = cur, prev
		}

		sc := prev[romanEnd1[i]]
		if prev[romanEnd2[i]] > sc {
			sc = prev[romanEnd2[i]]
		}
		if i == 0 || sc > bestScore {
			bestScore = sc
			bestIdx = i
		}
	}

	if bestScore > ctcNegInf/2 {
		return roman1To39[bestIdx]
	}
	return ""
}

func argmaxFloat64(xs []float64) int {
	bestIdx := 0
	bestVal := xs[0]
	for i := 1; i < len(xs); i++ {
		if xs[i] > bestVal {
			bestVal = xs[i]
			bestIdx = i
		}
	}
	return bestIdx
}

// ctcBest2CharSuffix runs exact 5-state backward CTC Viterbi for the best 2-letter string
// over [0..T). lpB has length T; lpC is flattened row-major [T, K] where K = len(chars).
func ctcBest2CharSuffix(lpB, lpC []float64, chars []rune) string {
	T := len(lpB)
	K := len(chars)
	if T < 2 || K == 0 || len(lpC) < T*K {
		return ""
	}

	b2 := ctcNegInf
	c2 := make([]float64, K)
	b1 := ctcNegInf
	b1C2 := -1
	c1 := make([]float64, K)
	c1C2 := make([]int, K)
	for k := 0; k < K; k++ {
		c2[k] = ctcNegInf
		c1[k] = ctcNegInf
		c1C2[k] = -1
	}
	b0 := ctcNegInf
	b0P1, b0P2 := -1, -1

	nc2 := make([]float64, K)
	nc1 := make([]float64, K)
	nc1C2 := make([]int, K)

	for t := T - 1; t >= 0; t-- {
		lb := lpB[t]
		lc := lpC[t*K : (t+1)*K]
		if t == T-1 {
			b2 = lb
			copy(c2, lc)
		} else {
			nb2 := lb + b2
			for k := 0; k < K; k++ {
				m := c2[k]
				if b2 > m {
					m = b2
				}
				nc2[k] = lc[k] + m
			}

			top1Idx := argmaxFloat64(c2)
			top1Val := c2[top1Idx]
			var nb1 float64
			var nb1C2 int
			if b1 >= top1Val {
				nb1, nb1C2 = lb+b1, b1C2
			} else {
				nb1, nb1C2 = lb+top1Val, top1Idx
			}

			old := c2[top1Idx]
			c2[top1Idx] = ctcNegInf
			top2Idx := argmaxFloat64(c2)
			top2Val := c2[top2Idx]
			c2[top1Idx] = old

			for k := 0; k < K; k++ {
				av, ai := top1Val, top1Idx
				if k == top1Idx {
					av, ai = top2Val, top2Idx
				}
				bv, bk := c1[k], c1C2[k]
				if b1 > bv {
					bv, bk = b1, b1C2
				}
				if av > bv {
					bv, bk = av, ai
				}
				nc1[k] = lc[k] + bv
				nc1C2[k] = bk
			}

			bestC1Idx := argmaxFloat64(c1)
			bestC1Val := c1[bestC1Idx]
			var nb0 float64
			var nb0P1, nb0P2 int
			if b0 >= bestC1Val {
				nb0, nb0P1, nb0P2 = lb+b0, b0P1, b0P2
			} else {
				nb0, nb0P1, nb0P2 = lb+bestC1Val, bestC1Idx, c1C2[bestC1Idx]
			}

			b2 = nb2
			c2, nc2 = nc2, c2
			b1, b1C2 = nb1, nb1C2
			c1, nc1 = nc1, c1
			c1C2, nc1C2 = nc1C2, c1C2
			b0, b0P1, b0P2 = nb0, nb0P1, nb0P2
		}
	}

	bestC1Now := argmaxFloat64(c1)
	var score float64
	var i1, i2 int
	if b0 >= c1[bestC1Now] {
		score = b0
		i1, i2 = b0P1, b0P2
	} else {
		score = c1[bestC1Now]
		i1, i2 = bestC1Now, c1C2[bestC1Now]
	}
	if i1 >= 0 && i2 >= 0 && score > ctcNegInf/2 {
		return string([]rune{chars[i1], chars[i2]})
	}
	return ""
}

func indexRune(alpha []rune, target rune) int {
	for i, r := range alpha {
		if r == target {
			return i
		}
	}
	return -1
}

func float32sToFloat64s(src []float32) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		out[i] = float64(v)
	}
	return out
}

// decodeBirthcertSeries decodes a birth-certificate "<ROMAN>-<CYR2>" word patch.
// Returns (decoded, fired, err). When no hyphen peak >= 0.01 is present or either half
// fails to decode, returns (fallbackText, false, nil).
func decodeBirthcertSeries(wordPatch imaging.Image, ocrCyr, ocrLat ocrReader, fallbackText string) (string, bool, error) {
	return decodeBirthcertSeriesWithParams(wordPatch, ocrCyr, ocrLat, fallbackText, 0.03, 0.01)
}

func decodeBirthcertSeriesWithParams(wordPatch imaging.Image, ocrCyr, ocrLat ocrReader,
	fallbackText string, pad, minHyphenProb float64) (string, bool, error) {

	if ocrCyr == nil || ocrLat == nil {
		return fallbackText, false, nil
	}
	cyrAlpha := ocrCyr.Alphabet()
	latAlpha := ocrLat.Alphabet()
	hyphenPos := indexRune(cyrAlpha, '-')
	latI := indexRune(latAlpha, 'I')
	latV := indexRune(latAlpha, 'V')
	latX := indexRune(latAlpha, 'X')
	if hyphenPos < 0 || latI < 0 || latV < 0 || latX < 0 {
		return fallbackText, false, nil
	}
	if wordPatch.Empty() || wordPatch.Width() < 8 || wordPatch.Height() <= 0 {
		return fallbackText, false, nil
	}

	pc32, T, C, err := ocrCyr.PredictProbs(wordPatch)
	if err != nil {
		return "", false, err
	}
	if T < 3 {
		return fallbackText, false, nil
	}

	hyphenIdx := hyphenPos + 1
	if hyphenIdx >= C {
		return fallbackText, false, nil
	}
	bestRel := 0
	maxHp := float64(pc32[1*C+hyphenIdx])
	for t := 2; t < T-1; t++ {
		v := float64(pc32[t*C+hyphenIdx])
		if v > maxHp {
			maxHp = v
			bestRel = t - 1
		}
	}
	if maxHp < minHyphenProb {
		return fallbackText, false, nil
	}

	tStar := 1 + bestRel
	w := wordPatch.Width()
	h := wordPatch.Height()
	xStar := int(math.RoundToEven((float64(tStar) + 0.5) / float64(T) * float64(w)))
	xL := int(math.RoundToEven(float64(xStar) + pad*float64(w)))
	if xL > w-2 {
		xL = w - 2
	}
	if xL < 2 {
		xL = 2
	}
	cropL, err := imaging.ClampedCrop(wordPatch, 0, 0, xL, h)
	if err != nil {
		return "", false, err
	}
	defer cropL.Close()

	pl32, tl, cl, err := ocrLat.PredictProbs(cropL)
	if err != nil {
		return "", false, err
	}
	if tl == 0 || cl == 0 {
		return fallbackText, false, nil
	}

	iIdx, vIdx, xIdx := latI+1, latV+1, latX+1
	if iIdx >= cl || vIdx >= cl || xIdx >= cl {
		return fallbackText, false, nil
	}
	iCols := []int{iIdx}
	for _, alias := range []rune{'1', 'L', '|'} {
		if pos := indexRune(latAlpha, alias); pos >= 0 && pos+1 < cl {
			iCols = append(iCols, pos+1)
		}
	}

	lpL := makeRegretLogp(float32sToFloat64s(pl32), tl, cl, regretLogpEps)
	lp4 := make([][4]float64, tl)
	for t := 0; t < tl; t++ {
		row := lpL[t*cl : (t+1)*cl]
		bestI := row[iCols[0]]
		for _, col := range iCols[1:] {
			if row[col] > bestI {
				bestI = row[col]
			}
		}
		lp4[t] = [4]float64{row[0], bestI, row[vIdx], row[xIdx]}
	}
	roman := romanCtcViterbi(lp4)
	if roman == "" {
		return fallbackText, false, nil
	}

	var rusChars []rune
	var rusCols []int
	for _, ch := range rusLetters {
		if pos := indexRune(cyrAlpha, ch); pos >= 0 && pos+1 < C {
			rusChars = append(rusChars, ch)
			rusCols = append(rusCols, pos+1)
		}
	}
	suffixT := T - (tStar + 1)
	if suffixT < 2 || len(rusChars) == 0 {
		return fallbackText, false, nil
	}
	lpC := makeRegretLogp(float32sToFloat64s(pc32[(tStar+1)*C:T*C]), suffixT, C, regretLogpEps)
	k := len(rusCols)
	lpB := make([]float64, suffixT)
	lpK := make([]float64, suffixT*k)
	for t := 0; t < suffixT; t++ {
		row := lpC[t*C : (t+1)*C]
		lpB[t] = row[0]
		for j, col := range rusCols {
			lpK[t*k+j] = row[col]
		}
	}
	cyr2 := ctcBest2CharSuffix(lpB, lpK, rusChars)
	if cyr2 == "" {
		return fallbackText, false, nil
	}
	return roman + "-" + cyr2, true, nil
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

func hasAnyDigit(s string) bool {
	for _, r := range s {
		if unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

// dropBirthcertNumSign drops the middle "№" misread token when words are [series, noise, 5+digits].
func dropBirthcertNumSign(words []string, seriesFired bool) []string {
	if !seriesFired || len(words) != 3 {
		return words
	}
	mid := strings.TrimSpace(words[1])
	num := strings.TrimSpace(words[2])
	midLen := utf8.RuneCountInString(mid)
	numLen := utf8.RuneCountInString(num)
	if isAllDigits(num) && numLen >= 5 && midLen <= 2 && (!isAllDigits(mid) || midLen == 1) {
		return []string{words[0], words[2]}
	}
	return words
}

// ---------------------------------------------------------------------------
// STS mixed-script helpers (Body_number, Chassis_number, Type_approval)
// ---------------------------------------------------------------------------

func levenshteinRunes(a, b []rune) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i, ca := range a {
		cur[0] = i + 1
		for j, cb := range b {
			sub := prev[j]
			if ca != cb {
				sub++
			}
			m := prev[j+1] + 1
			if cur[j]+1 < m {
				m = cur[j] + 1
			}
			if sub < m {
				m = sub
			}
			cur[j+1] = m
		}
		prev, cur = cur, prev
	}
	return prev[len(b)]
}

// looksLikeAbsentCyr reports whether Cyrillic OCR read an STS absence marker ("ОТСУТСТВУЕТ", etc.).
func looksLikeAbsentCyr(text string) bool {
	t := strings.Join(strings.Fields(strings.ToUpper(text)), " ")
	if t == "" {
		return false
	}
	if strings.Contains(t, "ОТСУТСТВ") {
		return true
	}
	switch t {
	case "НЕТ", "Б/Н", "БН", "НЕ УСТАНОВЛЕНО", "НЕ УСТАНОВЛЕН":
		return true
	}
	tr := []rune(t)
	if len(tr) >= 8 && levenshteinRunes(tr, absentCyrTarget) <= 3 {
		return true
	}
	return false
}

// looksLikeAbsentLat triggers on Latin-routed Body_number to check whether it is Cyrillic "ОТСУТСТВУЕТ".
func looksLikeAbsentLat(text string) bool {
	t := strings.Join(strings.Fields(strings.ToUpper(text)), "")
	if utf8.RuneCountInString(t) < 6 {
		return false
	}
	tNo0 := strings.ReplaceAll(t, "0", "O")
	return !hasAnyDigit(tNo0)
}

// resolveStsBodyNumber falls back to OCRCyrillic only when Latin Body_number has no digits.
func resolveStsBodyNumber(latText string, patches []imaging.Image, ocrCyr ocrReader) (string, error) {
	if len(patches) == 0 || ocrCyr == nil || !looksLikeAbsentLat(latText) {
		return latText, nil
	}
	var parts []string
	for _, p := range patches {
		raw, err := ocrCyr.Predict(p)
		if err != nil {
			return "", err
		}
		fixed := ocrCyr.FixErrors("Body_number", raw)
		if fixed != "" {
			parts = append(parts, fixed)
		}
	}
	cyrText := strings.TrimSpace(strings.Join(parts, " "))
	if looksLikeAbsentCyr(cyrText) {
		return cyrText, nil
	}
	return latText, nil
}

// resolveStsChassisNumber falls back to OCRLatin when Cyrillic Chassis_number is not an absence word.
func resolveStsChassisNumber(cyrText string, patches []imaging.Image, ocrLat ocrReader) (string, error) {
	t := strings.TrimSpace(cyrText)
	if len(patches) == 0 || ocrLat == nil || t == "" || looksLikeAbsentCyr(t) {
		return cyrText, nil
	}
	if !hasAnyDigit(t) && utf8.RuneCountInString(t) < 6 {
		return cyrText, nil
	}
	var parts []string
	for _, p := range patches {
		raw, err := ocrLat.Predict(p)
		if err != nil {
			return "", err
		}
		fixed := ocrLat.FixErrors("Chassis_number", raw)
		if fixed != "" {
			parts = append(parts, fixed)
		}
	}
	latText := strings.TrimSpace(strings.Join(parts, " "))
	if hasAnyDigit(latText) {
		return latText, nil
	}
	return cyrText, nil
}

// resolveStsTypeApproval fixes the Cyrillic "ТС" / "ЕАЭС" prefix on unsplit Latin Type_approval.
func resolveStsTypeApproval(latText string, patches []imaging.Image, ocrCyr ocrReader) (string, error) {
	t := strings.TrimSpace(latText)
	if t == "" {
		return latText, nil
	}
	if m := taTcRe.FindStringSubmatch(t); m != nil {
		return "ТС RU " + m[1], nil
	}
	m := taGenRe.FindStringSubmatch(t)
	if m == nil || len(patches) == 0 || ocrCyr == nil {
		return latText, nil
	}
	prefixLat, body := m[1], m[2]
	p0 := patches[0]
	if p0.Empty() || p0.Width() < 16 || p0.Height() <= 0 {
		return latText, nil
	}
	xEnd := int(math.RoundToEven(0.28 * float64(p0.Width())))
	if xEnd < 8 {
		xEnd = 8
	}
	left, err := imaging.ClampedCrop(p0, 0, 0, xEnd, p0.Height())
	if err != nil {
		return "", err
	}
	defer left.Close()

	raw, err := ocrCyr.Predict(left)
	if err != nil {
		return "", err
	}
	var cyrLeftRunes []rune
	for _, r := range strings.ToUpper(raw) {
		if (r >= 'А' && r <= 'Я') || r == 'Ё' {
			cyrLeftRunes = append(cyrLeftRunes, r)
		}
	}
	cyrLeft := string(cyrLeftRunes)
	if cyrLeft != "" {
		prefix4 := cyrLeftRunes
		if len(prefix4) > 4 {
			prefix4 = prefix4[:4]
		}
		if strings.Contains(cyrLeft, "ЕАЭС") || (len(cyrLeftRunes) >= 3 && levenshteinRunes(prefix4, eaesTarget) <= 1) {
			return "ЕАЭС RU " + body, nil
		}
		if strings.HasPrefix(cyrLeft, "ТС") {
			return "ТС RU " + body, nil
		}
	}
	if taEaesLatRe.MatchString(prefixLat) {
		return "ЕАЭС RU " + body, nil
	}
	return latText, nil
}

// ---------------------------------------------------------------------------
// STS CTC quote-run & legal-form cleanup (pure post-join string helper)
// ---------------------------------------------------------------------------

// isOooWithZero reports whether tok is a 3-rune token of Cyrillic 'О' (U+041E) and ASCII '0'
// containing at least one '0'.
func isOooWithZero(tok string) bool {
	rs := []rune(tok)
	if len(rs) != 3 {
		return false
	}
	hasZero := false
	for _, r := range rs {
		if r == '0' {
			hasZero = true
		} else if r != 'О' {
			return false
		}
	}
	return hasZero
}

// cleanStsOcrField cleans STS CTC quote-run oscillations and "ООО" digit-zero confusions.
// Scoped to STS documents only (must not run before BIRTHCERT ruler cleanup).
func cleanStsOcrField(fieldName, text string) string {
	if text == "" {
		return text
	}

	if fieldName == "Issue_date" {
		if strings.ContainsRune(text, '"') {
			return strings.Join(strings.Fields(strings.ReplaceAll(text, `"`, " ")), " ")
		}
		return text
	}

	rawWords := strings.Fields(text)
	if len(rawWords) == 0 {
		return text
	}

	cleaned := make([]string, len(rawWords))
	for i, w := range rawWords {
		if m := stsUnsplitQuoted.FindStringSubmatch(w); m != nil {
			cleaned[i] = m[1] + ` "` + m[2] + `"`
		} else {
			cleaned[i] = stsDquoteRun.ReplaceAllString(w, `"`)
		}
	}

	// Merge inner boundary when adjacent raw words BOTH carried facing quote runs
	// (multi-word quoted legal name split by WordsDetector).
	for i := 0; i < len(rawWords)-1; i++ {
		if strings.HasSuffix(rawWords[i], `""`) &&
			strings.HasPrefix(rawWords[i+1], `""`) &&
			strings.HasSuffix(cleaned[i], `"`) &&
			strings.HasPrefix(cleaned[i+1], `"`) &&
			len(cleaned[i]) > 1 &&
			len(cleaned[i+1]) > 1 {
			cleaned[i] = cleaned[i][:len(cleaned[i])-1]
			cleaned[i+1] = cleaned[i+1][1:]
		}
	}

	out := strings.Join(cleaned, " ")
	toks := strings.Fields(out)
	if fieldName == "Last_name_ru" {
		for i, tok := range toks {
			if isOooWithZero(tok) {
				toks[i] = "ООО"
			}
		}
	} else if fieldName == "Special_marks" {
		for i, tok := range toks {
			if isOooWithZero(tok) && i+1 < len(toks) && strings.HasPrefix(toks[i+1], `"`) {
				toks[i] = "ООО"
			}
		}
	}
	return strings.Join(toks, " ")
}
