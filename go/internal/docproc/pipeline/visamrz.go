package pipeline

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Machine-readable zone of the Russian visa sticker (VISA-1 .. VISA-6).
// Port of document_processing/validation/visa_mrz.py.
//
// Two lines of 44 characters, NOT the ICAO MRV-A layout:
//   - line 1: 'V', then surname<<given<names (positions 1..42), then a check digit at 43
//     over the name area. Names are the Russian spelling encoded with the order No. 279
//     table (cyrillicToZone / ZONE_LETTERS), not the Latin name printed on the sticker;
//   - line 2: passport number (0..12) + digit (12), nationality (13..16), birth date
//     DDMMYY (16..22) + digit (22), sex (23), invitation number (24..33) + digit (33),
//     visa ID (34..43) + digit (43).

var visaLine2Fields = []mrzField{
	{"passport_number", 0, 12, 12},
	{"birth_date", 16, 22, 22},
	{"invitation_number", 24, 33, 33},
	{"visa_id", 34, 43, 43},
}

const (
	visaNameLo    = 1
	visaNameHi    = 43
	visaNameDigit = 43
)

// zoneToCyrillic maps order No. 279 zone characters back to Cyrillic (one-to-one).
var zoneToCyrillic = func() map[rune]rune {
	out := make(map[rune]rune, len(cyrillicToZone))
	for cyr, zone := range cyrillicToZone {
		out[zone] = cyr
	}
	return out
}()

// shortVisaDateRe matches two-digit-year stay dates on the "24" series blank ("24.05.25").
var shortVisaDateRe = regexp.MustCompile(`^([0-9]{2}\.[0-9]{2}\.)([0-9]{2})$`)

// VisaMrzFields are the field values carried by a Russian visa MRZ.
// Missing or malformed parts are "".
type VisaMrzFields struct {
	DocumentType     string
	Surname          string
	GivenNames       string
	SurnameRu        string
	GivenNamesRu     string
	PassportNumber   string
	Nationality      string
	BirthDate        string
	Sex              string
	InvitationNumber string
	VisaID           string
}

// VisaMrzResult is the result of ValidateVisaMrz (validation/visa_mrz.py::validate_visa_mrz).
// Checks reflect the zone AS READ: a name area that passes only after 0/1 -> O/I is still
// "failed" in Checks, while NameRepaired is true and Fields carries the repaired names.
type VisaMrzResult struct {
	OK           bool
	Checks       map[string]string
	Lines        int
	Error        string
	NameRepaired bool
	Fields       VisaMrzFields
}

// VisaAgreement is one entry of VisaPageAgreement (page_agreement).
type VisaAgreement struct {
	Field     string
	Agrees    bool
	Reference string
	// Part names the check digit covering Reference, or "" for sex (which has none).
	Part string
}

// IsVisaZone reports whether mrzText is a Russian visa MRZ rather than an ICAO zone.
//
// ICAO visas also start with 'V'. They either continue with a filler ("V<") or, with a
// subtype letter, still have the birth date at positions 13-18 of line 2, where this
// layout has the 3-letter nationality.
func IsVisaZone(mrzText string) bool {
	lines := mrzSplitLines(mrzText)
	if len(lines) == 0 || len(lines[0]) < 1 || lines[0][0] != 'V' {
		return false
	}
	if len(lines[0]) >= 2 && lines[0][1] == mrzFiller {
		return false
	}
	return !(len(lines) > 1 && len(lines[1]) == mrzLineLen && lines[1][13] >= '0' && lines[1][13] <= '9')
}

func visaDigitOK(payload []rune, digit rune) bool {
	expected, ok := checkDigit(payload)
	return ok && strconv.Itoa(expected) == string(digit)
}

// visaNameArea returns the name area and whether 0/1 -> O/I repair was needed and proved
// by the check digit. A repair is accepted ONLY when the check digit proves it.
func visaNameArea(line1 []rune) (area []rune, repaired bool) {
	area = line1[visaNameLo:visaNameHi]
	digit := line1[visaNameDigit]
	if !visaDigitOK(area, digit) {
		cand := make([]rune, len(area))
		changed := false
		for i, r := range area {
			switch r {
			case '0':
				cand[i] = 'O'
				changed = true
			case '1':
				cand[i] = 'I'
				changed = true
			default:
				cand[i] = r
			}
		}
		if changed && visaDigitOK(cand, digit) {
			return cand, true
		}
	}
	return area, false
}

func isValidVisaLine(line []rune) bool {
	if len(line) != mrzLineLen {
		return false
	}
	for _, r := range line {
		if !isMrzChar(r) {
			return false
		}
	}
	return true
}

// ValidateVisaMrz verifies the five check digits of a Russian visa MRZ.
// Zero today uses the local clock.
func ValidateVisaMrz(mrzText string, today time.Time) VisaMrzResult {
	if today.IsZero() {
		today = clock()
	}
	return validateVisaMrzAt(mrzText, dateOf(today))
}

func validateVisaMrzAt(mrzText string, today calDate) VisaMrzResult {
	lines := mrzSplitLines(mrzText)
	res := VisaMrzResult{
		OK:     false,
		Checks: map[string]string{},
		Lines:  len(lines),
	}
	if len(lines) != 2 {
		res.Error = "expected 2 lines"
		return res
	}
	for i, line := range lines {
		if !isValidVisaLine(line) {
			res.Error = fmt.Sprintf("line %d malformed (len=%d)", i+1, len(line))
			return res
		}
	}

	line1, line2 := lines[0], lines[1]
	res.Checks["name"] = verdictOf(visaDigitOK(line1[visaNameLo:visaNameHi], line1[visaNameDigit]))
	for _, f := range visaLine2Fields {
		res.Checks[f.name] = verdictOf(visaDigitOK(line2[f.lo:f.hi], line2[f.digit]))
	}
	_, res.NameRepaired = visaNameArea(line1)
	allOK := true
	for _, v := range res.Checks {
		if v != "ok" {
			allOK = false
			break
		}
	}
	res.OK = allOK
	res.Fields = parseVisaMrzAt(mrzText, today)
	return res
}

func visaStrip(text string) string {
	return pyStrip(strings.ReplaceAll(text, "<", " "))
}

func decodeVisaCyrillic(text string) string {
	if text == "" {
		return ""
	}
	var b strings.Builder
	b.Grow(len(text) * 2)
	for _, r := range text {
		if cyr, ok := zoneToCyrillic[r]; ok {
			b.WriteRune(cyr)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// ParseVisaMrz extracts field values carried by a Russian visa MRZ.
// Missing or malformed parts come back empty. Zero today uses the local clock.
func ParseVisaMrz(mrzText string, today time.Time) VisaMrzFields {
	if today.IsZero() {
		today = clock()
	}
	return parseVisaMrzAt(mrzText, dateOf(today))
}

func parseVisaMrzAt(mrzText string, today calDate) VisaMrzFields {
	var f VisaMrzFields
	lines := mrzSplitLines(mrzText)
	if len(lines) > 0 && len(lines[0]) == mrzLineLen {
		area, _ := visaNameArea(lines[0])
		surnameRaw, givenRaw, _ := strings.Cut(string(area), "<<")
		f.DocumentType = string(lines[0][0])
		f.Surname = visaStrip(surnameRaw)
		f.GivenNames = visaStrip(givenRaw)
		f.SurnameRu = decodeVisaCyrillic(f.Surname)
		f.GivenNamesRu = decodeVisaCyrillic(f.GivenNames)
	}
	if len(lines) > 1 && len(lines[1]) == mrzLineLen {
		line2 := lines[1]
		birth := line2[16:22]
		f.PassportNumber = strings.ReplaceAll(string(line2[0:12]), "<", "")
		f.Nationality = strings.ReplaceAll(string(line2[13:16]), "<", "")
		// DDMMYY here, YYMMDD in every ICAO zone.
		yymmdd := []rune{birth[4], birth[5], birth[2], birth[3], birth[0], birth[1]}
		f.BirthDate = mrzDate(yymmdd, false, today.y)
		if line2[23] == 'M' || line2[23] == 'F' {
			f.Sex = string(line2[23])
		}
		f.InvitationNumber = strings.ReplaceAll(string(line2[24:33]), "<", "")
		f.VisaID = strings.ReplaceAll(string(line2[34:43]), "<", "")
	}
	return f
}

// VisaDate expands a 2-digit year on Stay_from / Stay_to ("24.05.25" -> "24.05.2025")
// for the "24" series Russian visa blank; all other fields and formats are unchanged.
func VisaDate(field, text string) string {
	if field == "Stay_from" || field == "Stay_to" {
		if m := shortVisaDateRe.FindStringSubmatch(pyStrip(text)); m != nil {
			return m[1] + "20" + m[2]
		}
	}
	return text
}

func visaAlnum(text string) string {
	var b strings.Builder
	for _, r := range strings.ToUpper(text) {
		if (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// visaLastDigits returns the trailing ASCII digit run after stripping spaces and '<'.
// Used to compare the numeric tail of Visa_number against the MRZ visa_id while ignoring
// office prefix letters that are not transliterated (e.g. "ГНЧ 000123" vs "CAN000123").
func visaLastDigits(text string) string {
	var b strings.Builder
	for _, r := range text {
		if pyIsSpace(r) || r == mrzFiller {
			continue
		}
		b.WriteRune(r)
	}
	s := b.String()
	end := len(s)
	i := end
	for i > 0 && s[i-1] >= '0' && s[i-1] <= '9' {
		i--
	}
	return s[i:end]
}

// VisaPageAgreement compares parsed visa MRZ fields against OCR page readings.
// Only fields present on both sides are returned, in deterministic order.
func VisaPageAgreement(fields VisaMrzFields, ocr map[string]string) []VisaAgreement {
	page := func(name string) string {
		if ocr == nil {
			return ""
		}
		return pyStrip(ocr[name])
	}
	var out []VisaAgreement
	if fields.PassportNumber != "" {
		if text := page("Licence_number"); text != "" {
			out = append(out, VisaAgreement{
				Field:     "Licence_number",
				Agrees:    visaAlnum(text) == fields.PassportNumber,
				Reference: fields.PassportNumber,
				Part:      "passport_number",
			})
		}
	}
	if fields.BirthDate != "" {
		if text := page("Birth_date"); text != "" {
			out = append(out, VisaAgreement{
				Field:     "Birth_date",
				Agrees:    CanonicalDate("Birth_date", text) == fields.BirthDate,
				Reference: fields.BirthDate,
				Part:      "birth_date",
			})
		}
	}
	if fields.VisaID != "" && visaLastDigits(fields.VisaID) != "" {
		if text := page("Visa_number"); text != "" {
			out = append(out, VisaAgreement{
				Field:     "Visa_number",
				Agrees:    visaLastDigits(text) == visaLastDigits(fields.VisaID),
				Reference: fields.VisaID,
				Part:      "visa_id",
			})
		}
	}
	if fields.Sex != "" {
		for _, name := range []string{"Sex_en", "Sex_ru"} {
			if text := page(name); text != "" {
				out = append(out, VisaAgreement{
					Field:     name,
					Agrees:    zoneSex[strings.ToUpper(text)] == fields.Sex,
					Reference: fields.Sex,
					Part:      "",
				})
			}
		}
	}
	return out
}

// CrossCheckVisa compares a Russian visa MRZ against the printed OCR fields.
// Last_name_en / First_name_en are not compared: the zone holds the Russian spelling.
func CrossCheckVisa(mrzText string, ocr map[string]string, today time.Time) CrossCheckResult {
	fields := ParseVisaMrz(mrzText, today)
	agreement := VisaPageAgreement(fields, ocr)
	checks := make(map[string]string, len(agreement))
	allOK := true
	for _, item := range agreement {
		if item.Agrees {
			checks[item.Field] = "ok"
		} else {
			checks[item.Field] = "mismatch"
			allOK = false
		}
	}
	var okPtr *bool
	if len(checks) > 0 {
		okPtr = &allOK
	}
	return CrossCheckResult{OK: okPtr, Checks: checks}
}
