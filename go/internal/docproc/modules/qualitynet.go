package modules

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/config"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/tensor"
)

// QualityNet v2 contract constants (shared identically with Python, .NET, Kotlin/JVM, Android).
const (
	QualityNetInputSize   = 512
	QualityNetGridSize    = 32
	QualityNetInfoCellMin = 0.18
)

// QualityNetResult holds the calibrated scalar outputs of QualityNet v2.
// Mirrors pipeline_modules/quality_net/quality_net.py::summarize_quality_net_outputs.
type QualityNetResult struct {
	Valid     bool      `json:"valid"`
	BlurRisk  float64   `json:"blur_risk"`
	GlareRisk float64   `json:"glare_risk"`
	BlurP50   float64   `json:"blur_p50"`
	BlurP90   float64   `json:"blur_p90"`
	GlareMax  float64   `json:"glare_max"`
	GlareP95  float64   `json:"glare_p95"`
	InfoCells int       `json:"info_cells"`
	GlareMap  []float32 `json:"-"`
}

// QualityNet wraps the compact aspect-preserving multi-head QualityNet v2 ONNX model
// (0.82 MB FP32, static input [1, 3, 512, 512] RGB in [0, 1]).
//
// Evaluates the cropped/rectified document image for optical blur and specular glare
// without upscaling small documents or squashing aspect ratios.
type QualityNet struct {
	modelPath  string
	session    *inference.Session
	spatialIdx int
	globalIdx  int
}

// resolveQualityNetModelPath locates QualityNet/<format>/model.onnx, checking
// paths["QualityNet"] first and falling back to
// <root>/document_processing/models/QualityNet/<format>/model.onnx when QualityNet is
// absent from models_path.yaml.
func resolveQualityNetModelPath(root string, paths *config.ModelPaths, format string) (string, bool) {
	if format == "" {
		format = "ONNX"
	}
	if paths != nil {
		if dir, err := paths.Dir("QualityNet", format); err == nil {
			candidate := filepath.Join(dir, "model.onnx")
			if isRegularFile(candidate) {
				return candidate, true
			}
		}
	}
	if root != "" {
		fallback := filepath.Join(root, "document_processing", "models", "QualityNet", format, "model.onnx")
		if isRegularFile(fallback) {
			return fallback, true
		}
	}
	return "", false
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// QualityNetAvailable reports whether QualityNet/ONNX/model.onnx is present on disk.
func QualityNetAvailable(root string, paths *config.ModelPaths, format string) bool {
	_, ok := resolveQualityNetModelPath(root, paths, format)
	return ok
}

// OpenQualityNetOrNull loads QualityNet v2 when model.onnx exists on disk, or returns
// (nil, nil) when it is absent so older weight sets (e.g. models-v19) continue working
// with the deterministic Reblur physics fallback.
func OpenQualityNetOrNull(root string, paths *config.ModelPaths, format string,
	device inference.Device, threads int) (*QualityNet, error) {
	modelPath, ok := resolveQualityNetModelPath(root, paths, format)
	if !ok {
		return nil, nil
	}
	return NewQualityNet(modelPath, device, threads)
}

// NewQualityNet loads QualityNet v2 from an explicit model.onnx path.
func NewQualityNet(modelPath string, device inference.Device, threads int) (*QualityNet, error) {
	if !isRegularFile(modelPath) {
		return nil, fmt.Errorf("modules: QualityNet: model file not found: %s", modelPath)
	}
	sess, err := inference.Open(modelPath, device, threads)
	if err != nil {
		return nil, fmt.Errorf("modules: QualityNet: %w", err)
	}
	outs := sess.Outputs()
	if len(outs) < 2 {
		_ = sess.Close()
		return nil, fmt.Errorf("modules: QualityNet: expected 2 outputs, got %d", len(outs))
	}
	spatialIdx, globalIdx := 0, 1
	for i, o := range outs {
		switch o.Name {
		case "spatial_map":
			spatialIdx = i
		case "global_risk":
			globalIdx = i
		}
	}
	return &QualityNet{
		modelPath:  modelPath,
		session:    sess,
		spatialIdx: spatialIdx,
		globalIdx:  globalIdx,
	}, nil
}

// ModelPath returns the resolved path to model.onnx.
func (q *QualityNet) ModelPath() string {
	if q == nil {
		return ""
	}
	return q.modelPath
}

// Close releases the underlying ONNX Runtime session. Safe on nil receiver.
func (q *QualityNet) Close() error {
	if q == nil || q.session == nil {
		return nil
	}
	return q.session.Close()
}

// Predict evaluates a rectified RGB (or single-channel grayscale) document image.
func (q *QualityNet) Predict(img imaging.Image) (QualityNetResult, error) {
	if q == nil || q.session == nil || img.Empty() || img.Width() <= 0 || img.Height() <= 0 {
		return QualityNetResult{Valid: false}, nil
	}
	input, valid, err := PreprocessQualityNet(img)
	if err != nil {
		return QualityNetResult{Valid: false}, err
	}
	outputs, err := q.session.Run([]*tensor.Array{input})
	if err != nil {
		return QualityNetResult{Valid: false}, err
	}
	if q.spatialIdx >= len(outputs) || q.globalIdx >= len(outputs) {
		return QualityNetResult{Valid: false}, fmt.Errorf(
			"modules: QualityNet: unexpected output count %d", len(outputs))
	}
	spatial, err := outputs[q.spatialIdx].AsFloat32()
	if err != nil {
		return QualityNetResult{Valid: false}, fmt.Errorf("modules: QualityNet: spatial_map: %w", err)
	}
	global, err := outputs[q.globalIdx].AsFloat32()
	if err != nil {
		return QualityNetResult{Valid: false}, fmt.Errorf("modules: QualityNet: global_risk: %w", err)
	}
	return SummarizeQualityNetOutputs(spatial, global, valid), nil
}

// PreprocessQualityNet performs aspect-preserving 512x512 preprocessing without upscaling:
//   - Downscales with InterArea ONLY when max(h, w) > 512 (never upscales).
//   - Places the image at top-left [0:nh, 0:nw] of a zero-filled 512x512 canvas.
//   - Converts HWC uint8 to contiguous NCHW float32 [1, 3, 512, 512] scaled to [0, 1].
//   - Builds the boolean valid_grid[:vh, :vw] on the 32x32 feature grid.
func PreprocessQualityNet(img imaging.Image) (*tensor.Array, [QualityNetGridSize][QualityNetGridSize]bool, error) {
	var valid [QualityNetGridSize][QualityNetGridSize]bool
	if img.Empty() || img.Width() <= 0 || img.Height() <= 0 {
		return nil, valid, fmt.Errorf("modules: QualityNet: empty image")
	}

	rgb := img
	ownsRGB := false
	switch img.Channels() {
	case 3:
		// Already 3-channel RGB.
	case 1:
		rgb = imaging.GrayToRGB(img)
		ownsRGB = true
	default:
		return nil, valid, fmt.Errorf("modules: QualityNet: unsupported channel count %d", img.Channels())
	}
	if ownsRGB {
		defer rgb.Close()
	}

	h, w := rgb.Height(), rgb.Width()
	m := h
	if w > m {
		m = w
	}

	src := rgb
	ownsSrc := false
	nh, nw := h, w
	if m > QualityNetInputSize {
		scale := float64(QualityNetInputSize) / float64(m)
		nw = int(math.RoundToEven(float64(w) * scale))
		if nw < 2 {
			nw = 2
		}
		if nw > QualityNetInputSize {
			nw = QualityNetInputSize
		}
		nh = int(math.RoundToEven(float64(h) * scale))
		if nh < 2 {
			nh = 2
		}
		if nh > QualityNetInputSize {
			nh = QualityNetInputSize
		}
		src = imaging.Resize(rgb, nw, nh, imaging.InterArea)
		ownsSrc = true
	}
	if ownsSrc {
		defer src.Close()
	}

	buf, err := src.Bytes()
	if err != nil {
		return nil, valid, err
	}

	const plane = QualityNetInputSize * QualityNetInputSize
	data := make([]float32, 3*plane)
	for y := 0; y < nh; y++ {
		srcRow := y * nw * 3
		dstRow := y * QualityNetInputSize
		for x := 0; x < nw; x++ {
			si := srcRow + x*3
			di := dstRow + x
			data[di] = float32(buf[si]) / 255.0
			data[plane+di] = float32(buf[si+1]) / 255.0
			data[2*plane+di] = float32(buf[si+2]) / 255.0
		}
	}

	vh := (nh + 8) / 16
	if vh < 1 {
		vh = 1
	} else if vh > QualityNetGridSize {
		vh = QualityNetGridSize
	}
	vw := (nw + 8) / 16
	if vw < 1 {
		vw = 1
	} else if vw > QualityNetGridSize {
		vw = QualityNetGridSize
	}
	for y := 0; y < vh; y++ {
		for x := 0; x < vw; x++ {
			valid[y][x] = true
		}
	}

	arr, err := tensor.Float32Of([]int{1, 3, QualityNetInputSize, QualityNetInputSize}, data)
	if err != nil {
		return nil, valid, err
	}
	return arr, valid, nil
}

// SummarizeQualityNetOutputs reduces raw spatial_map [1, 3, 32, 32] and global_risk [1, 2]
// tensors into calibrated scalar quality metrics.
func SummarizeQualityNetOutputs(spatialMap, globalRisk []float32,
	valid [QualityNetGridSize][QualityNetGridSize]bool) QualityNetResult {
	const plane = QualityNetGridSize * QualityNetGridSize
	if len(spatialMap) < 3*plane || len(globalRisk) < 2 {
		return QualityNetResult{Valid: false}
	}
	info := spatialMap[:plane]
	bmap := spatialMap[plane : 2*plane]
	gmap := spatialMap[2*plane : 3*plane]

	infoCount := 0
	for y := 0; y < QualityNetGridSize; y++ {
		for x := 0; x < QualityNetGridSize; x++ {
			if valid[y][x] && info[y*QualityNetGridSize+x] >= QualityNetInfoCellMin {
				infoCount++
			}
		}
	}
	useInfo := infoCount >= 4

	bVals := make([]float64, 0, plane)
	gVals := make([]float64, 0, plane)
	for y := 0; y < QualityNetGridSize; y++ {
		for x := 0; x < QualityNetGridSize; x++ {
			if !valid[y][x] {
				continue
			}
			idx := y*QualityNetGridSize + x
			if useInfo && info[idx] < QualityNetInfoCellMin {
				continue
			}
			bVals = append(bVals, float64(bmap[idx]))
			gVals = append(gVals, float64(gmap[idx]))
		}
	}
	if len(bVals) == 0 {
		return QualityNetResult{Valid: false}
	}
	sort.Float64s(bVals)
	sort.Float64s(gVals)

	glareMapCopy := make([]float32, plane)
	copy(glareMapCopy, gmap)

	return QualityNetResult{
		Valid:     true,
		BlurRisk:  tensor.RoundHalfEven(float64(globalRisk[0]), 4),
		GlareRisk: tensor.RoundHalfEven(float64(globalRisk[1]), 4),
		BlurP50:   tensor.RoundHalfEven(percentileLinearSorted(bVals, 50.0), 4),
		BlurP90:   tensor.RoundHalfEven(percentileLinearSorted(bVals, 90.0), 4),
		GlareMax:  tensor.RoundHalfEven(gVals[len(gVals)-1], 4),
		GlareP95:  tensor.RoundHalfEven(percentileLinearSorted(gVals, 95.0), 4),
		InfoCells: len(bVals),
		GlareMap:  glareMapCopy,
	}
}

// percentileLinearSorted matches numpy.percentile(..., method="linear") on a non-empty
// ascending slice.
func percentileLinearSorted(sorted []float64, q float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	pos := (q / 100.0) * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo < 0 {
		lo = 0
	}
	if hi >= n {
		hi = n - 1
	}
	if hi == lo {
		return sorted[lo]
	}
	return sorted[lo] + (pos-float64(lo))*(sorted[hi]-sorted[lo])
}
