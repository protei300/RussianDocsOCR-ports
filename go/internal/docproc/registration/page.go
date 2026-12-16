package registration

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/config"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/geometry"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/pipeline"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
)

// StampConfFallback is the minimum RegistrationStamps confidence to treat a NONE frame/page as a stamp fragment.
const StampConfFallback = 0.92

// ReadStampEntry is one read stamp on a registration page.
type ReadStampEntry struct {
	// Index is the 1-based spatial index (left page first, top to bottom).
	Index int
	// Kind is "registered", "deregistered", or "unclear".
	Kind          string
	Confidence    float64
	Fields        map[string]string
	CanonicalDate string
	// Cancels is the 1-based Index of the registration stamp cancelled by this deregistered stamp, or 0 if none.
	Cancels int
	// Current is true on the latest uncancelled registered stamp.
	Current bool
	Quad    []imaging.Point
}

// RegistrationPageReading holds all read stamps on a canvas, ordered freshest first.
type RegistrationPageReading struct {
	Stamps  []ReadStampEntry
	OrderBy string // "date", "position", or "" when no stamps found
}

// RegistrationPageReader detects, cuts, reads, orders and links all registration stamps on a rectified RGB canvas.
// Port of service/ml/registration/page.py.
type RegistrationPageReader struct {
	ModelsRoot   string
	Device       inference.Device
	Threads      int
	Staged       bool
	SpreadAspect float64

	stampDet *modules.RegistrationStamps
	reader   *StampReader
}

// NewRegistrationPageReader constructs a lazy RegistrationPageReader.
func NewRegistrationPageReader(modelsRoot string, device inference.Device, threads int, staged bool) *RegistrationPageReader {
	return &RegistrationPageReader{
		ModelsRoot:   modelsRoot,
		Device:       device,
		Threads:      threads,
		Staged:       staged,
		SpreadAspect: 1.2,
	}
}

// RegistrationPageReaderAvailable reports whether RegistrationStamps + StampFields + StampOCR weights are present.
func RegistrationPageReaderAvailable(modelsRoot string) bool {
	paths, err := config.LoadModelPaths(modelsRoot)
	if err != nil {
		return false
	}
	return modules.RegistrationStampsAvailable(paths, "ONNX") && StampReaderAvailable(modelsRoot)
}

func (p *RegistrationPageReader) detectStamps(canvasRgb imaging.Image) ([]postprocess.ObbBox, error) {
	paths, err := config.LoadModelPaths(p.ModelsRoot)
	if err != nil {
		return nil, err
	}
	if !modules.RegistrationStampsAvailable(paths, "ONNX") {
		return nil, nil
	}
	if p.Staged {
		det, err := modules.NewRegistrationStamps(p.ModelsRoot, paths, "ONNX", p.Device, p.Threads)
		if err != nil {
			return nil, err
		}
		defer det.Close()
		return det.Predict(canvasRgb)
	}
	if p.stampDet == nil {
		det, err := modules.NewRegistrationStamps(p.ModelsRoot, paths, "ONNX", p.Device, p.Threads)
		if err != nil {
			return nil, err
		}
		p.stampDet = det
	}
	return p.stampDet.Predict(canvasRgb)
}

func (p *RegistrationPageReader) stampReader() *StampReader {
	if p.reader == nil {
		p.reader = NewStampReader(p.ModelsRoot, p.Device, p.Threads, true, p.Staged)
	}
	return p.reader
}

// BestStampConfidence returns the maximum stamp detection confidence on an RGB image.
func (p *RegistrationPageReader) BestStampConfidence(rgb imaging.Image) (float64, error) {
	obbs, err := p.detectStamps(rgb)
	if err != nil {
		return 0, err
	}
	best := 0.0
	for _, ob := range obbs {
		if ob.Conf > best {
			best = ob.Conf
		}
	}
	return best, nil
}

// ReadCanvas detects and reads every registration stamp on canvasRgb, ordering freshest-first
// and linking deregistered -> cancels + current.
// toInput is optional; when non-nil it maps canvas quad points to original photo coordinates.
func (p *RegistrationPageReader) ReadCanvas(
	canvasRgb imaging.Image,
	toInput func([]imaging.Point) []imaging.Point,
) (RegistrationPageReading, error) {
	obbs, err := p.detectStamps(canvasRgb)
	if err != nil {
		return RegistrationPageReading{}, err
	}
	if len(obbs) == 0 {
		return RegistrationPageReading{}, nil
	}

	h, w := canvasRgb.Height(), canvasRgb.Width()
	isSpread := float64(w) > p.SpreadAspect*float64(h)

	sortedObbs := slices.Clone(obbs)
	sort.SliceStable(sortedObbs, func(i, j int) bool {
		pi, pj := 0, 0
		if isSpread && sortedObbs[i].Cx >= float64(w)/2.0 {
			pi = 1
		}
		if isSpread && sortedObbs[j].Cx >= float64(w)/2.0 {
			pj = 1
		}
		if pi != pj {
			return pi < pj
		}
		if sortedObbs[i].Cy != sortedObbs[j].Cy {
			return sortedObbs[i].Cy < sortedObbs[j].Cy
		}
		return sortedObbs[i].Cx < sortedObbs[j].Cx
	})

	type cutStamp struct {
		index   int
		kind    string
		conf    float64
		cropBgr imaging.Image
		quad    []imaging.Point
	}

	cuts := make([]cutStamp, 0, len(sortedObbs))
	defer func() {
		for _, c := range cuts {
			c.cropBgr.ZeroAndClose()
		}
	}()

	for idx0, ob := range sortedObbs {
		cropRgb, cropErr := modules.CropRotated(canvasRgb, ob)
		if cropErr != nil {
			return RegistrationPageReading{}, fmt.Errorf("registration: crop stamp %d: %w", idx0+1, cropErr)
		}
		if cropRgb.Empty() {
			_ = cropRgb.Close()
			continue
		}
		cropBgr := imaging.ToBGR(cropRgb)
		cropRgb.ZeroAndClose()

		cw, ch := float64(cropBgr.Width()), float64(cropBgr.Height())
		cropMap := modules.CropGeometry(ob)
		mapped, ok := cropMap.ToInput([]geometry.Point{
			{X: 0, Y: 0},
			{X: cw, Y: 0},
			{X: cw, Y: ch},
			{X: 0, Y: ch},
		})
		var quad []imaging.Point
		if ok && len(mapped) == 4 {
			quad = make([]imaging.Point, 4)
			for i, gp := range mapped {
				quad[i] = imaging.Point{X: gp.X, Y: gp.Y}
			}
			if toInput != nil {
				quad = toInput(quad)
			}
		}

		kind, found := modules.StampKinds[ob.Label]
		if !found {
			kind = "unclear"
		}
		cuts = append(cuts, cutStamp{
			index:   idx0 + 1,
			kind:    kind,
			conf:    roundDecimal(ob.Conf, 4),
			cropBgr: cropBgr,
			quad:    quad,
		})
	}

	rdr := p.stampReader()
	entries := make([]ReadStampEntry, 0, len(cuts))
	for _, cut := range cuts {
		reading, readErr := rdr.Read(cut.cropBgr)
		if readErr != nil {
			return RegistrationPageReading{}, readErr
		}
		canonDate := ""
		if d, ok := reading.Fields["date"]; ok && d != "" {
			canonDate = pipeline.CanonicalDate("Issue_date", d)
		}
		entries = append(entries, ReadStampEntry{
			Index:         cut.index,
			Kind:          cut.kind,
			Confidence:    cut.conf,
			Fields:        reading.Fields,
			CanonicalDate: canonDate,
			Quad:          cut.quad,
		})
	}

	ordered, orderBy := orderAndLink(entries)
	return RegistrationPageReading{
		Stamps:  ordered,
		OrderBy: orderBy,
	}, nil
}

// orderAndLink sorts stamps chronologically (by date when all have valid dates, else by spatial position),
// links deregistered -> cancels, marks current on the latest open registration, and returns freshest first.
func orderAndLink(stamps []ReadStampEntry) ([]ReadStampEntry, string) {
	if len(stamps) == 0 {
		return nil, ""
	}
	byPos := slices.Clone(stamps)
	sort.SliceStable(byPos, func(i, j int) bool {
		return byPos[i].Index < byPos[j].Index
	})

	dateKeys := make([]string, len(byPos))
	allHaveDates := true
	for i, s := range byPos {
		parts := strings.Split(s.CanonicalDate, ".")
		if len(parts) == 3 {
			dateKeys[i] = parts[2] + "-" + parts[1] + "-" + parts[0]
		} else {
			allHaveDates = false
		}
	}

	orderBy := "position"
	chrono := make([]ReadStampEntry, len(byPos))
	if allHaveDates {
		orderBy = "date"
		idxs := make([]int, len(byPos))
		for i := range idxs {
			idxs[i] = i
		}
		sort.SliceStable(idxs, func(i, j int) bool {
			if dateKeys[idxs[i]] != dateKeys[idxs[j]] {
				return dateKeys[idxs[i]] < dateKeys[idxs[j]]
			}
			return byPos[idxs[i]].Index < byPos[idxs[j]].Index
		})
		for i, k := range idxs {
			chrono[i] = byPos[k]
		}
	} else {
		copy(chrono, byPos)
	}

	var openRegs []int // indices into chrono
	for i := range chrono {
		chrono[i].Cancels = 0
		chrono[i].Current = false
		switch chrono[i].Kind {
		case "registered":
			openRegs = append(openRegs, i)
		case "deregistered":
			if len(openRegs) > 0 {
				top := openRegs[len(openRegs)-1]
				openRegs = openRegs[:len(openRegs)-1]
				chrono[i].Cancels = chrono[top].Index
			}
		}
	}
	if len(openRegs) > 0 {
		chrono[openRegs[len(openRegs)-1]].Current = true
	}

	// Freshest first
	slices.Reverse(chrono)
	return chrono, orderBy
}

// Close releases any pinned sessions.
func (p *RegistrationPageReader) Close() error {
	var firstErr error
	if p.stampDet != nil {
		if err := p.stampDet.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		p.stampDet = nil
	}
	if p.reader != nil {
		if err := p.reader.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		p.reader = nil
	}
	return firstErr
}
