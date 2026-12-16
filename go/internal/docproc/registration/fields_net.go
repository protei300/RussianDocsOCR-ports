package registration

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/tensor"
)

// StampFieldClasses is the canonical 7-class label list for StampFields.
var StampFieldClasses = []string{"date", "addr_line", "house", "korp", "flat", "code", "issuer_line"}

// StampFieldLegacyClasses is the legacy 5-class label list supported for backward compatibility.
var StampFieldLegacyClasses = []string{"date", "addr_line", "house", "korp", "flat"}

// StampFieldBox is one oriented field detection inside an upright stamp crop.
type StampFieldBox struct {
	Field string
	Conf  float64
	Quad  []imaging.Point
}

// StampFieldsDetector is the YOLO-OBB detector for 7-class printed and handwritten stamp fields.
// Port of service/ml/registration/fields_net.py.
type StampFieldsDetector struct {
	Classes   []string
	Conf      float64
	Overlap   float64
	InputSize int
	session   *inference.Session
}

type stampFieldsModelJSON struct {
	Inputs []struct {
		Shape []int `json:"Shape"`
	} `json:"Inputs"`
	Outputs []struct {
		Labels     []string `json:"Labels"`
		Confidence *float64 `json:"Confidence"`
		CLS        *float64 `json:"CLS"`
		Overlap    *float64 `json:"Overlap"`
		IOU        *float64 `json:"IOU"`
	} `json:"Outputs"`
}

// DefaultStampFieldsModelPath returns the standard model.onnx path under modelsRoot.
func DefaultStampFieldsModelPath(modelsRoot string) string {
	return filepath.Join(modelsRoot, "document_processing", "models", "StampFields", "ONNX", "model.onnx")
}

// StampFieldsAvailable reports whether StampFields model.onnx and model.json are present.
func StampFieldsAvailable(modelsRoot string) bool {
	p := DefaultStampFieldsModelPath(modelsRoot)
	for _, f := range []string{p, filepath.Join(filepath.Dir(p), "model.json")} {
		info, err := os.Stat(f)
		if err != nil || info.IsDir() {
			return false
		}
	}
	return true
}

// OpenStampFields opens a StampFieldsDetector session from an explicit model.onnx path.
func OpenStampFields(modelPath string, device inference.Device, threads int) (*StampFieldsDetector, error) {
	cfgClasses := slices.Clone(StampFieldClasses)
	cfgSize := 640
	cfgConf := 0.4
	cfgOverlap := 0.7

	cfgPath := filepath.Join(filepath.Dir(modelPath), "model.json")
	if data, err := os.ReadFile(cfgPath); err == nil {
		var meta stampFieldsModelJSON
		if err := json.Unmarshal(data, &meta); err != nil {
			return nil, fmt.Errorf("registration: parse %s: %w", cfgPath, err)
		}
		if len(meta.Outputs) > 0 && len(meta.Outputs[0].Labels) > 0 {
			labels := meta.Outputs[0].Labels
			if !slices.Equal(labels, StampFieldClasses) && !slices.Equal(labels, StampFieldLegacyClasses) {
				return nil, fmt.Errorf("registration: unexpected StampFields labels %v", labels)
			}
			cfgClasses = labels
			if meta.Outputs[0].Confidence != nil {
				cfgConf = *meta.Outputs[0].Confidence
			} else if meta.Outputs[0].CLS != nil {
				cfgConf = *meta.Outputs[0].CLS
			}
			if meta.Outputs[0].Overlap != nil {
				cfgOverlap = *meta.Outputs[0].Overlap
			} else if meta.Outputs[0].IOU != nil {
				cfgOverlap = *meta.Outputs[0].IOU
			}
		}
		if len(meta.Inputs) > 0 && len(meta.Inputs[0].Shape) > 0 && meta.Inputs[0].Shape[0] > 0 {
			cfgSize = meta.Inputs[0].Shape[0]
		}
	}

	sess, err := inference.Open(modelPath, device, threads)
	if err != nil {
		return nil, fmt.Errorf("registration: open StampFields: %w", err)
	}
	return &StampFieldsDetector{
		Classes:   cfgClasses,
		Conf:      cfgConf,
		Overlap:   cfgOverlap,
		InputSize: cfgSize,
		session:   sess,
	}, nil
}

// Close releases the underlying ONNX Runtime session.
func (d *StampFieldsDetector) Close() error {
	if d == nil || d.session == nil {
		return nil
	}
	return d.session.Close()
}

// Predict detects oriented stamp fields on an upright BGR stamp crop, sorted in reading order.
func (d *StampFieldsDetector) Predict(bgr imaging.Image) ([]StampFieldBox, error) {
	inp, ratio, padLeft, padTop, err := d.prepare(bgr)
	if err != nil {
		return nil, err
	}
	outs, err := d.session.Run([]*tensor.Array{inp})
	if err != nil {
		return nil, fmt.Errorf("registration: StampFields run: %w", err)
	}
	raw := outs[0]
	nClasses := len(d.Classes)
	if len(raw.Shape) != 3 || raw.Shape[0] != 1 || raw.Shape[1] != 4+nClasses+1 {
		return nil, fmt.Errorf("registration: expected [1, %d, A] OBB output, got %v", 4+nClasses+1, raw.Shape)
	}
	anchors := raw.Shape[2]
	data := raw.F32

	perClassIdx := make([][]int, nClasses)
	perClassScore := make([][]float64, nClasses)
	for a := 0; a < anchors; a++ {
		bestCls := 0
		bestScore := float64(data[4*anchors+a])
		for c := 1; c < nClasses; c++ {
			s := float64(data[(4+c)*anchors+a])
			if s > bestScore {
				bestScore = s
				bestCls = c
			}
		}
		if bestScore > d.Conf {
			perClassIdx[bestCls] = append(perClassIdx[bestCls], a)
			perClassScore[bestCls] = append(perClassScore[bestCls], bestScore)
		}
	}

	var out []StampFieldBox
	angleRow := (4 + nClasses) * anchors
	for cls := 0; cls < nClasses; cls++ {
		idxs := perClassIdx[cls]
		if len(idxs) == 0 {
			continue
		}
		boxes := make([][5]float64, len(idxs))
		for k, a := range idxs {
			boxes[k] = [5]float64{
				float64(data[0*anchors+a]),
				float64(data[1*anchors+a]),
				float64(data[2*anchors+a]),
				float64(data[3*anchors+a]),
				float64(data[angleRow+a]),
			}
		}
		scores := perClassScore[cls]
		kept := rotatedNMS(boxes, scores, d.Overlap)
		for _, k := range kept {
			b := boxes[k]
			cx := (b[0] - float64(padLeft)) / ratio
			cy := (b[1] - float64(padTop)) / ratio
			bw := b[2] / ratio
			bh := b[3] / ratio
			out = append(out, StampFieldBox{
				Field: d.Classes[cls],
				Conf:  scores[k],
				Quad:  xywhrToCorners(cx, cy, bw, bh, b[4]),
			})
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		yi, xi := quadMean(out[i].Quad)
		yj, xj := quadMean(out[j].Quad)
		if yi != yj {
			return yi < yj
		}
		return xi < xj
	})
	return out, nil
}

func quadMean(q []imaging.Point) (meanY, meanX float64) {
	if len(q) == 0 {
		return 0, 0
	}
	for _, p := range q {
		meanX += p.X
		meanY += p.Y
	}
	n := float64(len(q))
	return meanY / n, meanX / n
}

// prepare builds the RGB NCHW float32 tensor, capping the longest side at InputSize without upscaling.
func (d *StampFieldsDetector) prepare(bgr imaging.Image) (*tensor.Array, float64, int, int, error) {
	h, w := bgr.Height(), bgr.Width()
	ratio := min(1.0, float64(d.InputSize)/float64(max(h, w)))
	nw := int(math.RoundToEven(float64(w) * ratio))
	nh := int(math.RoundToEven(float64(h) * ratio))

	rgb := imaging.BGRToRGB(bgr)
	var resized imaging.Image
	if nw != w || nh != h {
		resized = imaging.Resize(rgb, nw, nh, imaging.InterLinear)
		_ = rgb.Close()
	} else {
		resized = rgb
	}
	defer resized.Close()

	left := int(math.RoundToEven(float64(d.InputSize-nw)/2.0 - 0.1))
	top := int(math.RoundToEven(float64(d.InputSize-nh)/2.0 - 0.1))
	right := d.InputSize - nw - left
	bottom := d.InputSize - nh - top

	padded := imaging.CopyMakeBorderConstant(resized, top, bottom, left, right, 114, 114, 114)
	defer padded.Close()

	pixels, err := padded.Bytes()
	if err != nil {
		return nil, 0, 0, 0, fmt.Errorf("registration: StampFields pixels: %w", err)
	}
	plane := d.InputSize * d.InputSize
	floats := make([]float32, 3*plane)
	const inv255 = float32(1.0 / 255.0)
	for i := 0; i < plane; i++ {
		p := i * 3
		floats[i] = float32(pixels[p]) * inv255
		floats[plane+i] = float32(pixels[p+1]) * inv255
		floats[2*plane+i] = float32(pixels[p+2]) * inv255
	}
	arr := &tensor.Array{
		Dtype: tensor.Float32,
		Shape: []int{1, 3, d.InputSize, d.InputSize},
		F32:   floats,
	}
	return arr, ratio, left, top, nil
}

func probIoU(b1, b2 [5]float64) float64 {
	const eps = 1e-7
	a1 := b1[2] * b1[2] / 12.0
	bb1 := b1[3] * b1[3] / 12.0
	c1, s1 := math.Cos(b1[4]), math.Sin(b1[4])
	aa1 := a1*c1*c1 + bb1*s1*s1
	b11 := a1*s1*s1 + bb1*c1*c1
	cc1 := (a1 - bb1) * c1 * s1

	a2 := b2[2] * b2[2] / 12.0
	bb2 := b2[3] * b2[3] / 12.0
	c2, s2 := math.Cos(b2[4]), math.Sin(b2[4])
	aa2 := a2*c2*c2 + bb2*s2*s2
	b22 := a2*s2*s2 + bb2*c2*c2
	cc2 := (a2 - bb2) * c2 * s2

	aSum := aa1 + aa2
	bSum := b11 + b22
	cSum := cc1 + cc2
	dx := b1[0] - b2[0]
	dy := b1[1] - b2[1]
	det := aSum*bSum - cSum*cSum
	t1 := (aSum*dy*dy + bSum*dx*dx) / (det + eps) * 0.25
	t2 := -cSum * dx * dy / (det + eps) * 0.5
	det1 := max(aa1*b11-cc1*cc1, 0.0)
	det2 := max(aa2*b22-cc2*cc2, 0.0)
	t3 := math.Log(det/(4.0*math.Sqrt(det1*det2)+eps)+eps) * 0.5
	dist := t1 + t2 + t3
	if dist < eps {
		dist = eps
	} else if dist > 100.0 {
		dist = 100.0
	}
	return 1.0 - math.Sqrt(1.0-math.Exp(-dist)+eps)
}

func rotatedNMS(boxes [][5]float64, scores []float64, threshold float64) []int {
	order := make([]int, len(boxes))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		if scores[order[i]] != scores[order[j]] {
			return scores[order[i]] > scores[order[j]]
		}
		return order[i] < order[j]
	})
	kept := make([]int, 0, len(order))
	for pos, cur := range order {
		suppressed := false
		for prevPos := 0; prevPos < pos; prevPos++ {
			if probIoU(boxes[order[prevPos]], boxes[cur]) >= threshold {
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cur)
		}
	}
	return kept
}

func xywhrToCorners(cx, cy, w, h, r float64) []imaging.Point {
	c, s := math.Cos(r), math.Sin(r)
	v1x, v1y := w/2.0*c, w/2.0*s
	v2x, v2y := -h/2.0*s, h/2.0*c
	return []imaging.Point{
		{X: cx + v1x + v2x, Y: cy + v1y + v2y},
		{X: cx + v1x - v2x, Y: cy + v1y - v2y},
		{X: cx - v1x - v2x, Y: cy - v1y - v2y},
		{X: cx - v1x + v2x, Y: cy - v1y + v2y},
	}
}
