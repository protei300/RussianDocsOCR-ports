package registration

import (
	"fmt"
	"math"
	"regexp"
	"strings"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
)

// StampTextBox is one detected and recognised field box in input stamp coordinates.
type StampTextBox struct {
	Field string
	Conf  float64
	Quad  []imaging.Point
	Text  string
}

// StampReading is the result of reading one registration stamp crop.
type StampReading struct {
	// Fields holds joined per-field text (date, addr_line, house, korp, flat, code, issuer_line).
	Fields        map[string]string
	Boxes         []StampTextBox
	AlignAngleDeg float64
}

// StampReader reads 7-class printed and handwritten stamp fields via StampFields + OCR/stamp_v4.
// Port of service/ml/registration/stamp.py.
type StampReader struct {
	ModelsRoot string
	Device     inference.Device
	Threads    int
	Deskew     bool
	Staged     bool

	det *StampFieldsDetector
	ocr *StampOcr
}

var (
	horizontalFields  = map[string]bool{"house": true, "korp": true, "flat": true, "code": true}
	reDateYearSuffix  = regexp.MustCompile(`\s*[Гг]\.?\s*$`)
)

// NewStampReader constructs a lazy StampReader. Models are opened on first Read call.
func NewStampReader(modelsRoot string, device inference.Device, threads int, deskew, staged bool) *StampReader {
	return &StampReader{
		ModelsRoot: modelsRoot,
		Device:     device,
		Threads:    threads,
		Deskew:     deskew,
		Staged:     staged,
	}
}

// StampReaderAvailable reports whether both StampFields and StampOCR weights exist under modelsRoot.
func StampReaderAvailable(modelsRoot string) bool {
	return StampFieldsAvailable(modelsRoot) && StampOcrAvailable(modelsRoot)
}

// CleanDateText strips trailing Russian year markers ("г.", "Г") from stamp dates.
func CleanDateText(text string) string {
	return strings.TrimSpace(reDateYearSuffix.ReplaceAllString(strings.TrimSpace(text), ""))
}

func (r *StampReader) detector() (*StampFieldsDetector, error) {
	if r.det != nil {
		return r.det, nil
	}
	d, err := OpenStampFields(DefaultStampFieldsModelPath(r.ModelsRoot), r.Device, r.Threads)
	if err != nil {
		return nil, err
	}
	r.det = d
	return d, nil
}

func (r *StampReader) ocrEngine() (*StampOcr, error) {
	if r.ocr != nil {
		return r.ocr, nil
	}
	dir := ResolveStampOcrDir(r.ModelsRoot)
	if dir == "" {
		return nil, fmt.Errorf("registration: StampOCR weights not found under %s", r.ModelsRoot)
	}
	o, err := OpenStampOcr(dir, r.Threads)
	if err != nil {
		return nil, err
	}
	r.ocr = o
	return o, nil
}

// Close releases any pinned sessions.
func (r *StampReader) Close() error {
	var firstErr error
	if r.det != nil {
		if err := r.det.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		r.det = nil
	}
	if r.ocr != nil {
		if err := r.ocr.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		r.ocr = nil
	}
	return firstErr
}

// Read aligns (if Deskew is true) and reads one upright BGR stamp crop.
// All intermediate crops are zeroed and closed before returning.
func (r *StampReader) Read(stampBgr imaging.Image) (StampReading, error) {
	var aligned AlignedStamp
	if r.Deskew {
		aligned = AlignStamp(stampBgr)
	} else {
		aligned = AlignedStamp{
			Image:      stampBgr,
			ToInput:    imaging.Identity3(),
			AngleDeg:   0,
			IsNewImage: false,
		}
	}
	if aligned.IsNewImage {
		defer aligned.Image.ZeroAndClose()
	}
	return r.readAligned(aligned.Image, aligned.ToInput, aligned.AngleDeg)
}

func (r *StampReader) readAligned(alignedBgr imaging.Image, toInput [3][3]float64, alignAngle float64) (StampReading, error) {
	var detected []StampFieldBox
	var err error
	if r.Staged {
		det, openErr := OpenStampFields(DefaultStampFieldsModelPath(r.ModelsRoot), r.Device, r.Threads)
		if openErr != nil {
			return StampReading{}, openErr
		}
		detected, err = det.Predict(alignedBgr)
		_ = det.Close()
	} else {
		det, openErr := r.detector()
		if openErr != nil {
			return StampReading{}, openErr
		}
		detected, err = det.Predict(alignedBgr)
	}
	if err != nil {
		return StampReading{}, err
	}
	if len(detected) == 0 {
		return StampReading{
			Fields:        map[string]string{},
			Boxes:         nil,
			AlignAngleDeg: alignAngle,
		}, nil
	}

	type pendingCrop struct {
		field     string
		conf      float64
		quadInput []imaging.Point
		patch     imaging.Image
	}

	pending := make([]pendingCrop, 0, len(detected))
	defer func() {
		for _, p := range pending {
			p.patch.ZeroAndClose()
		}
	}()

	for _, b := range detected {
		horiz := horizontalFields[b.Field]
		patch, ok, cropErr := CropField(alignedBgr, b.Quad, 0.3, 0.15, horiz)
		if cropErr != nil {
			return StampReading{}, cropErr
		}
		if !ok {
			continue
		}
		mapped := make([]imaging.Point, len(b.Quad))
		for i, pt := range b.Quad {
			mapped[i] = applyH(toInput, pt)
		}
		pending = append(pending, pendingCrop{
			field:     b.Field,
			conf:      roundDecimal(b.Conf, 4),
			quadInput: mapped,
			patch:     patch,
		})
	}

	texts := make([]string, len(pending))
	if len(pending) > 0 {
		runOcr := func(ocr *StampOcr) error {
			for i, p := range pending {
				raw, ocrErr := ocr.ReadLine(p.patch)
				if ocrErr != nil {
					return ocrErr
				}
				if p.field == "date" {
					texts[i] = CleanDateText(raw)
				} else {
					texts[i] = raw
				}
			}
			return nil
		}
		if r.Staged {
			dir := ResolveStampOcrDir(r.ModelsRoot)
			if dir == "" {
				return StampReading{}, fmt.Errorf("registration: StampOCR weights not found under %s", r.ModelsRoot)
			}
			ocr, openErr := OpenStampOcr(dir, r.Threads)
			if openErr != nil {
				return StampReading{}, openErr
			}
			ocrErr := runOcr(ocr)
			_ = ocr.Close()
			if ocrErr != nil {
				return StampReading{}, ocrErr
			}
		} else {
			ocr, openErr := r.ocrEngine()
			if openErr != nil {
				return StampReading{}, openErr
			}
			if ocrErr := runOcr(ocr); ocrErr != nil {
				return StampReading{}, ocrErr
			}
		}
	}

	grouped := make(map[string][]string)
	boxes := make([]StampTextBox, len(pending))
	for i, p := range pending {
		t := texts[i]
		if t != "" {
			grouped[p.field] = append(grouped[p.field], t)
		}
		boxes[i] = StampTextBox{
			Field: p.field,
			Conf:  p.conf,
			Quad:  p.quadInput,
			Text:  t,
		}
	}

	fields := make(map[string]string)
	for _, f := range StampFieldClasses {
		if parts := grouped[f]; len(parts) > 0 {
			fields[f] = strings.Join(parts, "\n")
		}
	}
	return StampReading{
		Fields:        fields,
		Boxes:         boxes,
		AlignAngleDeg: alignAngle,
	}, nil
}

func roundDecimal(v float64, digits int) float64 {
	scale := math.Pow10(digits)
	return math.RoundToEven(v*scale) / scale
}

func applyH(h [3][3]float64, pt imaging.Point) imaging.Point {
	denom := h[2][0]*pt.X + h[2][1]*pt.Y + h[2][2]
	inv := 1.0
	if math.Abs(denom) > 1e-12 {
		inv = 1.0 / denom
	}
	x := (h[0][0]*pt.X + h[0][1]*pt.Y + h[0][2]) * inv
	y := (h[1][0]*pt.X + h[1][1]*pt.Y + h[1][2]) * inv
	return imaging.Point{X: roundDecimal(x, 1), Y: roundDecimal(y, 1)}
}
