package registration

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/tensor"
)

// StampOcr reads a 32-px-high BGR stamp line crop via OCR/stamp_v4 (or fallback stamp_v3).
// Port of service/ml/registration/ocr.py.
type StampOcr struct {
	Alphabet string
	runes    []rune
	session  *inference.Session
}

type stampOcrModelJSON struct {
	Outputs []struct {
		Alphabet string `json:"Alphabet"`
	} `json:"Outputs"`
}

// ResolveStampOcrDir prefers OCR/stamp_v4/ONNX, falling back to OCR/stamp_v3/ONNX.
func ResolveStampOcrDir(modelsRoot string) string {
	for _, sub := range []string{"stamp_v4", "stamp_v3"} {
		dir := filepath.Join(modelsRoot, "document_processing", "models", "OCR", sub, "ONNX")
		hasOnnx := fileExists(filepath.Join(dir, "model.onnx"))
		hasJSON := fileExists(filepath.Join(dir, "model.json"))
		if hasOnnx && hasJSON {
			return dir
		}
	}
	return ""
}

// StampOcrAvailable reports whether StampOCR v4 or v3 weights are present.
func StampOcrAvailable(modelsRoot string) bool {
	return ResolveStampOcrDir(modelsRoot) != ""
}

func fileExists(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir()
}

// OpenStampOcr opens a StampOcr ONNX session from modelDir (containing model.onnx and model.json).
func OpenStampOcr(modelDir string, threads int) (*StampOcr, error) {
	cfgPath := filepath.Join(modelDir, "model.json")
	data, err := os.ReadFile(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("registration: read %s: %w", cfgPath, err)
	}
	var meta stampOcrModelJSON
	if err := json.Unmarshal(data, &meta); err != nil {
		return nil, fmt.Errorf("registration: parse %s: %w", cfgPath, err)
	}
	if len(meta.Outputs) == 0 || meta.Outputs[0].Alphabet == "" {
		return nil, fmt.Errorf("registration: %s missing Outputs[0].Alphabet", cfgPath)
	}
	alphabet := meta.Outputs[0].Alphabet
	sess, err := inference.Open(filepath.Join(modelDir, "model.onnx"), inference.CPU, threads)
	if err != nil {
		return nil, fmt.Errorf("registration: open StampOcr: %w", err)
	}
	return &StampOcr{
		Alphabet: alphabet,
		runes:    []rune(alphabet),
		session:  sess,
	}, nil
}

// Close releases the underlying ONNX Runtime session.
func (o *StampOcr) Close() error {
	if o == nil || o.session == nil {
		return nil
	}
	return o.session.Close()
}

// Probs resizes a BGR line patch using PIL-exact separable bilinear resampling to height 32
// (width <= 1024) and returns the [T, C] float32 CTC probability matrix.
func (o *StampOcr) Probs(patch imaging.Image) (*tensor.Array, error) {
	h, w := patch.Height(), patch.Width()
	targetW := min(1024, max(1, (w*32)/max(1, h)))
	raw, err := patch.Bytes()
	if err != nil {
		return nil, fmt.Errorf("registration: StampOcr patch bytes: %w", err)
	}
	resized := pilBilinearResizeU8(raw, w, h, targetW, 32)
	inp := &tensor.Array{
		Dtype: tensor.Uint8,
		Shape: []int{1, 32, targetW, 3},
		U8:    resized,
	}
	outs, err := o.session.Run([]*tensor.Array{inp})
	if err != nil {
		return nil, fmt.Errorf("registration: StampOcr run: %w", err)
	}
	out := outs[0]
	if len(out.Shape) == 3 && out.Shape[0] == 1 {
		return &tensor.Array{
			Dtype: tensor.Float32,
			Shape: []int{out.Shape[1], out.Shape[2]},
			F32:   out.F32,
		}, nil
	}
	return out, nil
}

// GreedyDecode decodes a [T, C] CTC probability matrix (column 0 is blank).
func (o *StampOcr) GreedyDecode(probs *tensor.Array) string {
	if probs == nil || len(probs.Shape) != 2 {
		return ""
	}
	tSteps, classes := probs.Shape[0], probs.Shape[1]
	data := probs.F32
	var sb strings.Builder
	prev := -1
	for t := 0; t < tSteps; t++ {
		base := t * classes
		bestIdx := 0
		bestVal := data[base]
		for c := 1; c < classes; c++ {
			if v := data[base+c]; v > bestVal {
				bestVal = v
				bestIdx = c
			}
		}
		if bestIdx != prev && bestIdx != 0 && bestIdx-1 < len(o.runes) {
			sb.WriteRune(o.runes[bestIdx-1])
		}
		prev = bestIdx
	}
	return sb.String()
}

// ReadLine decodes one upright BGR line patch directly to text.
func (o *StampOcr) ReadLine(patch imaging.Image) (string, error) {
	probs, err := o.Probs(patch)
	if err != nil {
		return "", err
	}
	return o.GreedyDecode(probs), nil
}

// LineOrder orders corners as top-left, top-right, bottom-right, bottom-left of the line.
// Port of service/ml/registration/ocr.py::line_order.
func LineOrder(quad []imaging.Point, horizontal bool) []imaging.Point {
	q := []imaging.Point{quad[0], quad[1], quad[2], quad[3]}
	fdx, fdy := q[1].X-q[0].X, q[1].Y-q[0].Y
	sdx, sdy := q[2].X-q[1].X, q[2].Y-q[1].Y
	fLen := math.Hypot(fdx, fdy)
	sLen := math.Hypot(sdx, sdy)
	var swap bool
	if horizontal {
		swap = math.Abs(fdx)/max(1e-12, fLen) < math.Abs(sdx)/max(1e-12, sLen)
	} else {
		swap = fLen < sLen
	}
	if swap {
		q = []imaging.Point{q[1], q[2], q[3], q[0]}
	}
	if q[1].X < q[0].X {
		q = []imaging.Point{q[2], q[3], q[0], q[1]}
	}
	return q
}

// CropField extracts an upright patch of a field box, grown by px of height along the line and py across it.
// Port of service/ml/registration/ocr.py::crop.
func CropField(bgr imaging.Image, quad []imaging.Point, px, py float64, horizontal bool) (imaging.Image, bool, error) {
	q := LineOrder(quad, horizontal)
	w := math.Hypot(q[1].X-q[0].X, q[1].Y-q[0].Y)
	h := math.Hypot(q[3].X-q[0].X, q[3].Y-q[0].Y)
	if w < 2.0 || h < 2.0 {
		return imaging.Image{}, false, nil
	}
	ang := math.Atan2(q[1].Y-q[0].Y, q[1].X-q[0].X)
	cx := (q[0].X + q[1].X + q[2].X + q[3].X) * 0.25
	cy := (q[0].Y + q[1].Y + q[2].Y + q[3].Y) * 0.25
	box := postprocess.ObbBox{
		Cx:    cx,
		Cy:    cy,
		W:     w + 2.0*px*h,
		H:     h * (1.0 + 2.0*py),
		Angle: ang,
		Conf:  1.0,
	}
	patch, err := modules.CropRotated(bgr, box)
	if err != nil {
		return imaging.Image{}, false, err
	}
	if patch.Empty() {
		_ = patch.Close()
		return imaging.Image{}, false, nil
	}
	return patch, true, nil
}

// pilBilinearResizeU8 implements Pillow's separable triangle filter (support = max(1, scale))
// on a 3-channel uint8 HxWx3 buffer. Matches PIL.Image.resize(..., Image.BILINEAR) within <= 1 LSB.
func pilBilinearResizeU8(raw []byte, srcW, srcH, dstW, dstH int) []byte {
	const c = 3
	tmp := make([]float32, srcH*dstW*c)
	scaleX := float64(srcW) / float64(dstW)
	filterScaleX := max(1.0, scaleX)
	supportX := filterScaleX

	xBounds := make([]int, dstW*2)
	xWeights := make([][]float32, dstW)
	for x := 0; x < dstW; x++ {
		center := (float64(x) + 0.5) * scaleX
		xmin := max(0, int(math.Floor(center-supportX)))
		xmax := min(srcW, int(math.Ceil(center+supportX)))
		xBounds[x*2] = xmin
		xBounds[x*2+1] = xmax
		count := max(1, xmax-xmin)
		w := make([]float32, count)
		var sum float64
		for i := 0; i < count; i++ {
			dist := math.Abs((float64(xmin+i) + 0.5 - center) / filterScaleX)
			wt := 0.0
			if dist < 1.0 {
				wt = 1.0 - dist
			}
			w[i] = float32(wt)
			sum += wt
		}
		if sum > 0 {
			inv := float32(1.0 / sum)
			for i := 0; i < count; i++ {
				w[i] *= inv
			}
		}
		xWeights[x] = w
	}

	for y := 0; y < srcH; y++ {
		srcRow := y * srcW * c
		dstRow := y * dstW * c
		for x := 0; x < dstW; x++ {
			xmin := xBounds[x*2]
			xmax := xBounds[x*2+1]
			w := xWeights[x]
			var r0, r1, r2 float32
			k := 0
			for sx := xmin; sx < xmax; sx++ {
				wt := w[k]
				k++
				off := srcRow + sx*c
				r0 += float32(raw[off]) * wt
				r1 += float32(raw[off+1]) * wt
				r2 += float32(raw[off+2]) * wt
			}
			doff := dstRow + x*c
			tmp[doff] = r0
			tmp[doff+1] = r1
			tmp[doff+2] = r2
		}
	}

	out := make([]byte, dstH*dstW*c)
	scaleY := float64(srcH) / float64(dstH)
	filterScaleY := max(1.0, scaleY)
	supportY := filterScaleY
	for y := 0; y < dstH; y++ {
		center := (float64(y) + 0.5) * scaleY
		ymin := max(0, int(math.Floor(center-supportY)))
		ymax := min(srcH, int(math.Ceil(center+supportY)))
		count := max(1, ymax-ymin)
		wy := make([]float32, count)
		var sum float64
		for i := 0; i < count; i++ {
			dist := math.Abs((float64(ymin+i) + 0.5 - center) / filterScaleY)
			wt := 0.0
			if dist < 1.0 {
				wt = 1.0 - dist
			}
			wy[i] = float32(wt)
			sum += wt
		}
		if sum > 0 {
			inv := float32(1.0 / sum)
			for i := 0; i < count; i++ {
				wy[i] *= inv
			}
		}
		outRow := y * dstW * c
		for x := 0; x < dstW; x++ {
			var r0, r1, r2 float32
			k := 0
			for sy := ymin; sy < ymax; sy++ {
				wt := wy[k]
				k++
				off := (sy*dstW + x) * c
				r0 += tmp[off] * wt
				r1 += tmp[off+1] * wt
				r2 += tmp[off+2] * wt
			}
			doff := outRow + x*c
			out[doff] = clampU8(r0 + 0.5)
			out[doff+1] = clampU8(r1 + 0.5)
			out[doff+2] = clampU8(r2 + 0.5)
		}
	}
	return out
}

func clampU8(v float32) byte {
	iv := int(v)
	if iv < 0 {
		return 0
	}
	if iv > 255 {
		return 255
	}
	return byte(iv)
}
