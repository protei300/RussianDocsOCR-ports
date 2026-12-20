package pipeline

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/geometry"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/tensor"
)

// Quality gate mode constants. Mirrors pipeline/quality_gate.py.
const (
	DefaultQualityGateMode = "warn"
	QualityGateModeOff     = "off"
	QualityGateModeWarn    = "warn"
	QualityGateModeReject  = "reject"
)

// QualityGateThresholds holds empirically calibrated thresholds for Layer B document
// suitability evaluation. Defaults match pipeline/quality_gate.py::QualityGateThresholds.
type QualityGateThresholds struct {
	// Document size in original-frame pixels (before pipeline resize)
	DocMinSideReject float64
	DocMaxSideReject float64
	DocMinSideWarn   float64
	DocMaxSideWarn   float64

	// QualityNet v2 primary blur & glare thresholds
	QnBlurReject   float64
	QnBlurWarn     float64
	QnBlurP90Warn  float64
	QnGlareWarn    float64
	QnGlareMaxWarn float64
	// Localized field-aware & specular-spot glare thresholds (calibrated on samples/ + Passports_Damir)
	QnFieldGlareWarn               float64
	FieldClip248Warn               float64
	FieldClipWhitePaperMedianGuard float64
	SpecularSpotMinGray            float64
	SpecularSpotMedianDelta        float64
	SpecularSpotFracWarn           float64
	SpecularSpotDiffWarn           float64
	SpecularSpotQnWarn             float64
	MissingFieldSpotFracWarn       float64
	MissingFieldSpotDiffWarn       float64
	MissingFieldInnerQnWarn        float64

	// Deterministic 12-cell Reblur physics + Laplacian fallback thresholds
	ReblurMedianReject     float64
	ReblurMedianWarn       float64
	ReblurWorst2Warn       float64
	ReblurWorst2MinSupport int
	ReblurDirGapReject     float64
	ReblurDirGapWarn       float64
	ReblurMinSupportReject int
	BlurLapReject          float64
	BlurLapWarn            float64
	BlurLapMinStd          float64

	// Legacy thresholds retained for parity / diagnostics
	BlurCoefReject float64
	BlurCoefWarn   float64

	// Photometry on inner 94% of rectified document grayscale (0..255)
	DarkMedianReject float64
	DarkP95Reject    float64
	DarkMedianWarn   float64
	DarkP95Warn      float64

	Bright250FracReject  float64
	BrightDynRangeReject float64
	Bright250FracWarn    float64
	BrightDynRangeWarn   float64

	LowContrastDynReject float64
	LowContrastStdReject float64
	LowContrastDynWarn   float64
	LowContrastStdWarn   float64

	// Document type confidence
	DocConfReject float64
	DocConfWarn   float64

	// Glare physics fallback (warn-only; white-paper median guard protects clean scans)
	GlareCellClipWarn          float64
	GlareWhitePaperMedianGuard float64
	GlareBrightLossWarn        float64
	GlareCoefWarn              float64

	// Perspective distortion of Borders quad (warn-only)
	PerspAngleDevWarn     float64
	PerspOppEdgeRatioWarn float64

	// Edge clipping tolerance on original frame (info-only)
	ClippedTolPx float64
}

// DefaultQualityGateThresholds returns the calibrated default thresholds.
func DefaultQualityGateThresholds() QualityGateThresholds {
	return QualityGateThresholds{
		DocMinSideReject: 250.0,
		DocMaxSideReject: 350.0,
		DocMinSideWarn:   380.0,
		DocMaxSideWarn:   550.0,

		QnBlurReject:   0.58,
		QnBlurWarn:     0.22,
		QnBlurP90Warn:  0.32,
		QnGlareWarn:    0.72,
		QnGlareMaxWarn: 0.82,

		QnFieldGlareWarn:               0.48,
		FieldClip248Warn:               0.25,
		FieldClipWhitePaperMedianGuard: 215.0,
		SpecularSpotMinGray:            235.0,
		SpecularSpotMedianDelta:        35.0,
		SpecularSpotFracWarn:           0.003,
		SpecularSpotDiffWarn:           45.0,
		SpecularSpotQnWarn:             0.45,
		MissingFieldSpotFracWarn:       0.002,
		MissingFieldSpotDiffWarn:       30.0,
		MissingFieldInnerQnWarn:        0.45,

		ReblurMedianReject:     0.28,
		ReblurMedianWarn:       0.37,
		ReblurWorst2Warn:       0.25,
		ReblurWorst2MinSupport: 4,
		ReblurDirGapReject:     0.20,
		ReblurDirGapWarn:       0.145,
		ReblurMinSupportReject: 2,
		BlurLapReject:          10.0,
		BlurLapWarn:            25.0,
		BlurLapMinStd:          12.0,
		BlurCoefReject:         0.20,
		BlurCoefWarn:           0.50,

		DarkMedianReject: 40.0,
		DarkP95Reject:    65.0,
		DarkMedianWarn:   85.0,
		DarkP95Warn:      110.0,

		Bright250FracReject:  0.75,
		BrightDynRangeReject: 40.0,
		Bright250FracWarn:    0.65,
		BrightDynRangeWarn:   65.0,

		LowContrastDynReject: 35.0,
		LowContrastStdReject: 12.0,
		LowContrastDynWarn:   50.0,
		LowContrastStdWarn:   16.0,

		DocConfReject: 0.35,
		DocConfWarn:   0.75,

		GlareCellClipWarn:          0.38,
		GlareWhitePaperMedianGuard: 215.0,
		GlareBrightLossWarn:        0.15,
		GlareCoefWarn:              0.07,

		PerspAngleDevWarn:     15.0,
		PerspOppEdgeRatioWarn: 1.35,

		ClippedTolPx: 2.0,
	}
}

// QualityGateReason describes one triggered suitability signal.
type QualityGateReason struct {
	Code      string  `json:"code"`
	Severity  string  `json:"severity"`
	Value     float64 `json:"value"`
	Threshold float64 `json:"threshold"`
}

// QualityGateResult is the structured verdict produced by Layer B evaluation.
type QualityGateResult struct {
	Status  string              `json:"status"`
	Mode    string              `json:"mode"`
	Stopped bool                `json:"stopped"`
	Reasons []QualityGateReason `json:"reasons"`
	Metrics map[string]any      `json:"metrics"`
}

// QualityGateInput collects all signals needed to evaluate Layer B suitability.
type QualityGateInput struct {
	DocImg        imaging.Image
	FrameH        int
	FrameW        int
	DocumentBox   *[4]float64 // [x1, y1, x2, y2] in input-frame pixels; nil for whole-frame fallback
	Segments      [][]imaging.Point
	PreBordersGeo geometry.Geometry
	DocConf       *float64
	QualityScores map[string]float64
	QualityNet    *modules.QualityNetResult
	Mode          string
	Thresholds    *QualityGateThresholds // nil uses DefaultQualityGateThresholds()
}

// NormalizeQualityGateMode validates and normalizes a quality-gate mode string.
// Empty string defaults to "warn".
func NormalizeQualityGateMode(mode string) (string, error) {
	norm := strings.ToLower(strings.TrimSpace(mode))
	if norm == "" {
		return DefaultQualityGateMode, nil
	}
	switch norm {
	case QualityGateModeOff, QualityGateModeWarn, QualityGateModeReject:
		return norm, nil
	default:
		return "", fmt.Errorf("quality_gate must be one of (off, warn, reject), got %q", mode)
	}
}

type docPhotometry struct {
	valid            bool
	median           float64
	p5               float64
	p95              float64
	dynRange         float64
	std              float64
	bright250Frac    float64
	lapVarNorm1000   float64
}

type earlyQualityPhysics struct {
	valid             bool
	totalCells        int
	supportCells      int
	lowEnergyCells    int
	lowContrastCells  int
	clippedCells      int
	globalEnergyPerPx float64
	hasGlobalQReblur  bool
	globalQReblur     float64
	hasQReblurMedian  bool
	qReblurMedian     float64
	hasQReblurP25     bool
	qReblurP25        float64
	hasQReblurWorst2  bool
	qReblurWorst2     float64
	hasQReblurMin     bool
	qReblurMin        float64
	hasQDirGap        bool
	qDirGap           float64
	hasQMinAxis       bool
	qMinAxis          float64
	maxCellClip250    float64
	maxCellBrightLoss float64
}

// u8HistStats computes exact (p5, p50, p95, std, bright250Frac, bright235Frac) from a single
// 256-bin histogram, matching numpy linear-interpolated percentiles on uint8 arrays.
func u8HistStats(gray []byte) (p5, p50, p95, stdV, bright250, bright235 float64) {
	n := len(gray)
	if n == 0 {
		return 0, 0, 0, 0, 0, 0
	}
	var hist [256]int64
	for _, b := range gray {
		hist[b]++
	}
	var cdf [256]int64
	var running int64
	for i := 0; i < 256; i++ {
		running += hist[i]
		cdf[i] = running
	}

	pct := func(q float64) float64 {
		pos := (q / 100.0) * float64(n-1)
		lo := int(math.Floor(pos))
		hi := int(math.Ceil(pos))
		vLo := searchSortedLeft(cdf[:], int64(lo+1))
		if hi == lo {
			return float64(vLo)
		}
		vHi := searchSortedLeft(cdf[:], int64(hi+1))
		return float64(vLo) + (pos-float64(lo))*float64(vHi-vLo)
	}

	p5, p50, p95 = pct(5.0), pct(50.0), pct(95.0)

	var sum, sumSq float64
	for i := 0; i < 256; i++ {
		c := float64(hist[i])
		v := float64(i)
		sum += c * v
		sumSq += c * v * v
	}
	nf := float64(n)
	meanV := sum / nf
	varV := sumSq/nf - meanV*meanV
	if varV < 0 {
		varV = 0
	}
	stdV = math.Sqrt(varV)

	var b250, b235 int64
	for i := 250; i < 256; i++ {
		b250 += hist[i]
	}
	for i := 235; i < 256; i++ {
		b235 += hist[i]
	}
	bright250 = float64(b250) / nf
	bright235 = float64(b235) / nf
	return p5, p50, p95, stdV, bright250, bright235
}

func searchSortedLeft(cdf []int64, target int64) int {
	lo, hi := 0, len(cdf)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if cdf[mid] < target {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo >= len(cdf) {
		return len(cdf) - 1
	}
	return lo
}

// extractInnerGray crops the outer 3% border margin on each side when h > 40 && w > 40.
func extractInnerGray(gray []byte, w, h int) (inner []byte, iw, ih int) {
	if h > 40 && w > 40 {
		mh := int(float64(h) * 0.03)
		mw := int(float64(w) * 0.03)
		if mh > 0 && mw > 0 && h-2*mh > 0 && w-2*mw > 0 {
			ih = h - 2*mh
			iw = w - 2*mw
			out := make([]byte, ih*iw)
			for y := 0; y < ih; y++ {
				srcOff := (y+mh)*w + mw
				copy(out[y*iw:(y+1)*iw], gray[srcOff:srcOff+iw])
			}
			return out, iw, ih
		}
	}
	return gray, w, h
}

func reflect101(idx, n int) int {
	if n <= 1 {
		return 0
	}
	if idx < 0 {
		return -idx
	}
	if idx >= n {
		return 2*(n-1) - idx
	}
	return idx
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// laplacianVar3x3Reflect101 computes cv2.Laplacian(gray, cv2.CV_64F).var() with default
// ksize=1 (kernel [0,1,0; 1,-4,1; 0,1,0]) and BORDER_DEFAULT (REFLECT_101).
func laplacianVar3x3Reflect101(gray []byte, w, h int) float64 {
	n := w * h
	if n == 0 || len(gray) < n {
		return 0
	}
	vals := make([]float64, n)
	var sum float64
	for y := 0; y < h; y++ {
		ym := reflect101(y-1, h) * w
		y0 := y * w
		yp := reflect101(y+1, h) * w
		for x := 0; x < w; x++ {
			xm := reflect101(x-1, w)
			xp := reflect101(x+1, w)
			l := float64(gray[ym+x]) + float64(gray[yp+x]) +
				float64(gray[y0+xm]) + float64(gray[y0+xp]) -
				4.0*float64(gray[y0+x])
			vals[y0+x] = l
			sum += l
		}
	}
	mean := sum / float64(n)
	var acc float64
	for _, v := range vals {
		d := v - mean
		acc += d * d
	}
	return acc / float64(n)
}

// toGrayBytes converts a 1- or 3-channel (RGB) imaging.Image to contiguous uint8 grayscale bytes.
func toGrayBytes(img imaging.Image) (data []byte, w, h int, ok bool) {
	if img.Empty() || img.Width() <= 0 || img.Height() <= 0 {
		return nil, 0, 0, false
	}
	w, h = img.Width(), img.Height()
	switch img.Channels() {
	case 1:
		b, err := img.Bytes()
		if err != nil {
			return nil, 0, 0, false
		}
		return b, w, h, true
	case 3:
		gray := imaging.ToGray(img)
		defer gray.Close()
		b, err := gray.Bytes()
		if err != nil {
			return nil, 0, 0, false
		}
		return b, w, h, true
	default:
		return nil, 0, 0, false
	}
}

func computeDocumentPhotometry(docImg imaging.Image) docPhotometry {
	gray, w, h, ok := toGrayBytes(docImg)
	if !ok {
		return docPhotometry{}
	}
	inner, iw, ih := extractInnerGray(gray, w, h)
	if len(inner) == 0 {
		return docPhotometry{}
	}

	p5, p50, p95, stdV, bright250, _ := u8HistStats(inner)

	longest := ih
	if iw > longest {
		longest = iw
	}
	if longest < 1 {
		longest = 1
	}
	scale1000 := 1000.0 / float64(longest)
	nw := int(math.RoundToEven(float64(iw) * scale1000))
	if nw < 2 {
		nw = 2
	}
	nh := int(math.RoundToEven(float64(ih) * scale1000))
	if nh < 2 {
		nh = 2
	}
	interp := imaging.InterLinear
	if scale1000 < 1.0 {
		interp = imaging.InterArea
	}

	var lapNorm1000 float64
	if innerImg, err := imaging.NewGrayFromBytes(inner, iw, ih); err == nil {
		defer innerImg.Close()
		g1000 := imaging.Resize(innerImg, nw, nh, interp)
		defer g1000.Close()
		if gBytes, berr := g1000.Bytes(); berr == nil {
			lapNorm1000 = laplacianVar3x3Reflect101(gBytes, g1000.Width(), g1000.Height())
		}
	}

	return docPhotometry{
		valid:          true,
		median:         tensor.RoundHalfEven(p50, 2),
		p5:             tensor.RoundHalfEven(p5, 2),
		p95:            tensor.RoundHalfEven(p95, 2),
		dynRange:       tensor.RoundHalfEven(p95-p5, 2),
		std:            tensor.RoundHalfEven(stdV, 2),
		bright250Frac:  tensor.RoundHalfEven(bright250, 4),
		lapVarNorm1000: tensor.RoundHalfEven(lapNorm1000, 2),
	}
}

// binomialBlur5x5U8 implements the separable 5x5 binomial filter [1, 4, 6, 4, 1] / 16
// with BORDER_REPLICATE, bit-exact to cv2.sepFilter2D(gray, CV_8U, K, K, BORDER_REPLICATE).
func binomialBlur5x5U8(gray []byte, w, h int) []byte {
	out := make([]byte, w*h)
	if h < 3 || w < 3 {
		copy(out, gray)
		return out
	}
	// Exact integer weights (sum = 16 per axis, 256 total); 255*256 = 65280 fits int32 easily.
	tmp := make([]int32, w*h)
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			x0 := clampInt(x-2, 0, w-1)
			x1 := clampInt(x-1, 0, w-1)
			x3 := clampInt(x+1, 0, w-1)
			x4 := clampInt(x+2, 0, w-1)
			tmp[row+x] = int32(gray[row+x0]) +
				4*int32(gray[row+x1]) +
				6*int32(gray[row+x]) +
				4*int32(gray[row+x3]) +
				int32(gray[row+x4])
		}
	}
	for y := 0; y < h; y++ {
		y0 := clampInt(y-2, 0, h-1) * w
		y1 := clampInt(y-1, 0, h-1) * w
		y2 := y * w
		y3 := clampInt(y+1, 0, h-1) * w
		y4 := clampInt(y+2, 0, h-1) * w
		for x := 0; x < w; x++ {
			sum := tmp[y0+x] + 4*tmp[y1+x] + 6*tmp[y2+x] + 4*tmp[y3+x] + tmp[y4+x]
			v := int(math.RoundToEven(float64(sum) / 256.0))
			if v < 0 {
				v = 0
			} else if v > 255 {
				v = 255
			}
			out[y2+x] = byte(v)
		}
	}
	return out
}

// sobel3x3I32 computes exact 3x3 signed Sobel gradients (gx, gy) with BORDER_REPLICATE.
func sobel3x3I32(gray []byte, w, h int) (gx, gy []int32) {
	gx = make([]int32, w*h)
	gy = make([]int32, w*h)
	if h < 3 || w < 3 {
		return gx, gy
	}
	for y := 0; y < h; y++ {
		ym := clampInt(y-1, 0, h-1) * w
		y0 := y * w
		yp := clampInt(y+1, 0, h-1) * w
		for x := 0; x < w; x++ {
			xm := clampInt(x-1, 0, w-1)
			xp := clampInt(x+1, 0, w-1)
			p00 := int32(gray[ym+xm])
			p01 := int32(gray[ym+x])
			p02 := int32(gray[ym+xp])
			p10 := int32(gray[y0+xm])
			p12 := int32(gray[y0+xp])
			p20 := int32(gray[yp+xm])
			p21 := int32(gray[yp+x])
			p22 := int32(gray[yp+xp])
			gx[y0+x] = (p02 - p00) + 2*(p12-p10) + (p22 - p20)
			gy[y0+x] = (p20 + 2*p21 + p22) - (p00 + 2*p01 + p02)
		}
	}
	return gx, gy
}

func computeEarlyQualityPhysics(docImg imaging.Image, maxSide int, minEnergyPerPx float64) earlyQualityPhysics {
	gray0, w0, h0, ok := toGrayBytes(docImg)
	if !ok || h0 < 16 || w0 < 16 {
		return earlyQualityPhysics{}
	}
	inner, iw, ih := extractInnerGray(gray0, w0, h0)
	gray, w, h := inner, iw, ih
	longest := ih
	if iw > longest {
		longest = iw
	}
	if maxSide > 0 && longest > maxSide {
		scale := float64(maxSide) / float64(longest)
		nw := int(math.RoundToEven(float64(iw) * scale))
		if nw < 2 {
			nw = 2
		}
		nh := int(math.RoundToEven(float64(ih) * scale))
		if nh < 2 {
			nh = 2
		}
		if innerImg, err := imaging.NewGrayFromBytes(inner, iw, ih); err == nil {
			defer innerImg.Close()
			resized := imaging.Resize(innerImg, nw, nh, imaging.InterArea)
			defer resized.Close()
			if b, berr := resized.Bytes(); berr == nil {
				gray, w, h = b, resized.Width(), resized.Height()
			}
		}
	}
	return computeEarlyQualityPhysicsGray(gray, w, h, minEnergyPerPx)
}

// computeEarlyQualityPhysicsGray runs the deterministic 12-cell Reblur physics kernel on
// an already-normalized uint8 grayscale buffer. Mirrors pipeline/quality_physics.py.
func computeEarlyQualityPhysicsGray(gray []byte, w, h int, minEnergyPerPx float64) earlyQualityPhysics {
	if h < 16 || w < 16 || len(gray) < w*h {
		return earlyQualityPhysics{}
	}
	soft := binomialBlur5x5U8(gray, w, h)
	gx, gy := sobel3x3I32(gray, w, h)
	sx, sy := sobel3x3I32(soft, w, h)

	var e0Global, e1Global int64
	n := w * h
	for i := 0; i < n; i++ {
		e0Global += int64(gx[i]*gx[i] + gy[i]*gy[i])
		e1Global += int64(sx[i]*sx[i] + sy[i]*sy[i])
	}
	areaGlobal := max(1, n)
	globalEnergyPerPx := float64(e0Global) / float64(areaGlobal)
	res := earlyQualityPhysics{
		valid:             true,
		globalEnergyPerPx: tensor.RoundHalfEven(globalEnergyPerPx, 1),
	}
	if e0Global > 0 && globalEnergyPerPx >= minEnergyPerPx {
		res.hasGlobalQReblur = true
		res.globalQReblur = tensor.RoundHalfEven(1.0-float64(e1Global)/float64(e0Global), 4)
	}

	cols, rows := 4, 3
	if h >= w {
		cols, rows = 3, 4
	}
	res.totalCells = cols * rows

	xs := make([]int, cols+1)
	for i := 0; i <= cols; i++ {
		xs[i] = (i * w) / cols
	}
	ys := make([]int, rows+1)
	for j := 0; j <= rows; j++ {
		ys[j] = (j * h) / rows
	}

	qSupported := make([]float64, 0, res.totalCells)
	qXSupported := make([]float64, 0, res.totalCells)
	qYSupported := make([]float64, 0, res.totalCells)
	patchBuf := make([]byte, 0, ((h+rows-1)/rows)*((w+cols-1)/cols))

	for r := 0; r < rows; r++ {
		y1, y2 := ys[r], ys[r+1]
		for c := 0; c < cols; c++ {
			x1, x2 := xs[c], xs[c+1]
			area := (y2 - y1) * (x2 - x1)
			if area < 1 {
				area = 1
			}

			var e0x, e1x, e0y, e1y int64
			patchBuf = patchBuf[:0]
			for y := y1; y < y2; y++ {
				row := y * w
				for x := x1; x < x2; x++ {
					idx := row + x
					e0x += int64(gx[idx] * gx[idx])
					e0y += int64(gy[idx] * gy[idx])
					e1x += int64(sx[idx] * sx[idx])
					e1y += int64(sy[idx] * sy[idx])
					patchBuf = append(patchBuf, gray[idx])
				}
			}
			e0 := e0x + e0y
			e1 := e1x + e1y
			epp := float64(e0) / float64(area)

			p05, _, p95, _, clip250, bright235 := u8HistStats(patchBuf)
			contrast := p95 - p05

			if epp >= minEnergyPerPx && e0 > 0 {
				qSupported = append(qSupported, 1.0-float64(e1)/float64(e0))
			} else {
				res.lowEnergyCells++
			}
			if float64(e0x)/float64(area) >= minEnergyPerPx*0.4 && e0x > 0 {
				qXSupported = append(qXSupported, 1.0-float64(e1x)/float64(e0x))
			}
			if float64(e0y)/float64(area) >= minEnergyPerPx*0.4 && e0y > 0 {
				qYSupported = append(qYSupported, 1.0-float64(e1y)/float64(e0y))
			}

			if contrast < 35.0 {
				res.lowContrastCells++
			}
			if clip250 >= 0.08 {
				res.clippedCells++
			}
			if clip250 > res.maxCellClip250 {
				res.maxCellClip250 = clip250
			}

			denom := globalEnergyPerPx
			if denom < 1.0 {
				denom = 1.0
			}
			relE := epp / denom
			ratio := relE / 0.35
			if ratio > 1.0 {
				ratio = 1.0
			}
			brightLoss := bright235 * math.Max(0.0, 1.0-ratio)
			if brightLoss > res.maxCellBrightLoss {
				res.maxCellBrightLoss = brightLoss
			}
		}
	}

	sort.Float64s(qSupported)
	support := len(qSupported)
	res.supportCells = support
	if support > 0 {
		res.hasQReblurMedian = true
		res.qReblurMedian = tensor.RoundHalfEven(percentileLinear(qSupported, 50.0), 4)
		res.hasQReblurP25 = true
		res.qReblurP25 = tensor.RoundHalfEven(percentileLinear(qSupported, 25.0), 4)
		res.hasQReblurMin = true
		res.qReblurMin = tensor.RoundHalfEven(qSupported[0], 4)
		res.hasQReblurWorst2 = true
		if support >= 2 {
			res.qReblurWorst2 = tensor.RoundHalfEven((qSupported[0]+qSupported[1])*0.5, 4)
		} else {
			res.qReblurWorst2 = res.qReblurMin
		}
	}

	if len(qXSupported) > 0 && len(qYSupported) > 0 {
		sort.Float64s(qXSupported)
		sort.Float64s(qYSupported)
		medX := percentileLinear(qXSupported, 50.0)
		medY := percentileLinear(qYSupported, 50.0)
		res.hasQDirGap = true
		res.qDirGap = tensor.RoundHalfEven(math.Abs(medX-medY), 4)
		res.hasQMinAxis = true
		res.qMinAxis = tensor.RoundHalfEven(math.Min(medX, medY), 4)
	}

	res.maxCellClip250 = tensor.RoundHalfEven(res.maxCellClip250, 4)
	res.maxCellBrightLoss = tensor.RoundHalfEven(res.maxCellBrightLoss, 4)
	return res
}

func percentileLinear(sorted []float64, q float64) float64 {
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

func quadPerspectiveMetrics(quad []imaging.Point) (maxAngleDevDeg, oppEdgeRatio float64) {
	q := imaging.OrderPoints(quad)
	if len(q) != 4 {
		return 0, 1
	}
	var edges [4]float64
	for i := 0; i < 4; i++ {
		a := q[i]
		b := q[(i+1)%4]
		edges[i] = math.Hypot(b.X-a.X, b.Y-a.Y)
	}
	const eps = 1e-6
	r02 := math.Max(edges[0]/math.Max(edges[2], eps), edges[2]/math.Max(edges[0], eps))
	r13 := math.Max(edges[1]/math.Max(edges[3], eps), edges[3]/math.Max(edges[1], eps))
	oppEdgeRatio = math.Max(r02, r13)

	for i := 0; i < 4; i++ {
		prev := q[(i+3)%4]
		cur := q[i]
		next := q[(i+1)%4]
		ux, uy := prev.X-cur.X, prev.Y-cur.Y
		vx, vy := next.X-cur.X, next.Y-cur.Y
		nu := math.Hypot(ux, uy)
		nv := math.Hypot(vx, vy)
		var angle float64
		if nu >= eps && nv >= eps {
			cosA := (ux*vx + uy*vy) / (nu * nv)
			if cosA < -1.0 {
				cosA = -1.0
			} else if cosA > 1.0 {
				cosA = 1.0
			}
			angle = math.Acos(cosA) * 180.0 / math.Pi
		}
		dev := math.Abs(angle - 90.0)
		if dev > maxAngleDevDeg {
			maxAngleDevDeg = dev
		}
	}
	return maxAngleDevDeg, oppEdgeRatio
}

func clippedEdgesCount(quad []imaging.Point, fw, fh int, tolPx float64) int {
	if len(quad) != 4 {
		return 0
	}
	nEdges := 0
	fwf, fhf := float64(fw), float64(fh)
	for i := 0; i < 4; i++ {
		x1, y1 := quad[i].X, quad[i].Y
		x2, y2 := quad[(i+1)%4].X, quad[(i+1)%4].Y
		sameBorder := (x1 <= tolPx && x2 <= tolPx) ||
			(y1 <= tolPx && y2 <= tolPx) ||
			((fwf-x1) <= tolPx && (fwf-x2) <= tolPx) ||
			((fhf-y1) <= tolPx && (fhf-y2) <= tolPx)
		if sameBorder {
			nEdges++
		}
	}
	return nEdges
}

func extractQuads(segm [][]imaging.Point, preBordersGeo geometry.Geometry) (quadsRot, quadsOrig [][]imaging.Point) {
	for _, contour := range segm {
		if len(contour) < 4 {
			continue
		}
		q := imaging.ExtractQuad(contour)
		if len(q) != 4 {
			continue
		}
		qOrd := imaging.OrderPoints(q)
		quadsRot = append(quadsRot, qOrd)
		if preBordersGeo != nil {
			pts := make([]geometry.Point, len(qOrd))
			for i, p := range qOrd {
				pts[i] = geometry.Point{X: p.X, Y: p.Y}
			}
			if mapped, ok := preBordersGeo.ToInput(pts); ok && len(mapped) == 4 {
				qo := make([]imaging.Point, 4)
				for i, p := range mapped {
					qo[i] = imaging.Point{X: p.X, Y: p.Y}
				}
				quadsOrig = append(quadsOrig, imaging.OrderPoints(qo))
			}
		}
	}
	return quadsRot, quadsOrig
}

func makeReason(code, severity string, value, threshold float64) QualityGateReason {
	return QualityGateReason{
		Code:      code,
		Severity:  severity,
		Value:     tensor.RoundHalfEven(value, 4),
		Threshold: tensor.RoundHalfEven(threshold, 4),
	}
}

// EvaluateQualityGate evaluates Layer B suitability signals for one document.
// Mirrors pipeline/quality_gate.py::evaluate_quality_gate.
func EvaluateQualityGate(in QualityGateInput) (*QualityGateResult, error) {
	normMode, err := NormalizeQualityGateMode(in.Mode)
	if err != nil {
		return nil, err
	}
	thr := DefaultQualityGateThresholds()
	if in.Thresholds != nil {
		thr = *in.Thresholds
	}
	quadsRot, quadsOrig := extractQuads(in.Segments, in.PreBordersGeo)
	photo := computeDocumentPhotometry(in.DocImg)
	useQn := in.QualityNet != nil && in.QualityNet.Valid
	var phys earlyQualityPhysics
	if !useQn {
		phys = computeEarlyQualityPhysics(in.DocImg, 1000, 200.0)
	}
	return evaluateQualityGateCore(in, normMode, thr, quadsRot, quadsOrig, photo, phys, useQn), nil
}

func evaluateQualityGateCore(
	in QualityGateInput,
	normMode string,
	thr QualityGateThresholds,
	quadsRot, quadsOrig [][]imaging.Point,
	photo docPhotometry,
	phys earlyQualityPhysics,
	useQn bool,
) *QualityGateResult {
	// 1. Effective document dimensions in original-frame pixels (before resize)
	var docW, docH float64
	hasDims := false
	if in.DocumentBox != nil {
		docW = math.Max(0, in.DocumentBox[2]-in.DocumentBox[0])
		docH = math.Max(0, in.DocumentBox[3]-in.DocumentBox[1])
		hasDims = true
	} else if len(quadsOrig) > 0 {
		minX, maxX := quadsOrig[0][0].X, quadsOrig[0][0].X
		minY, maxY := quadsOrig[0][0].Y, quadsOrig[0][0].Y
		for _, q := range quadsOrig {
			for _, p := range q {
				if p.X < minX {
					minX = p.X
				}
				if p.X > maxX {
					maxX = p.X
				}
				if p.Y < minY {
					minY = p.Y
				}
				if p.Y > maxY {
					maxY = p.Y
				}
			}
		}
		docW = maxX - minX
		docH = maxY - minY
		hasDims = true
	} else if in.FrameH > 0 && in.FrameW > 0 {
		docH = float64(in.FrameH)
		docW = float64(in.FrameW)
		hasDims = true
	} else if !in.DocImg.Empty() && in.DocImg.Width() > 0 && in.DocImg.Height() > 0 {
		docH = float64(in.DocImg.Height())
		docW = float64(in.DocImg.Width())
		hasDims = true
	}

	var docMinSide, docMaxSide any
	var docMinF, docMaxF float64
	if hasDims {
		docMinF = tensor.RoundHalfEven(math.Min(docW, docH), 1)
		docMaxF = tensor.RoundHalfEven(math.Max(docW, docH), 1)
		docMinSide = docMinF
		docMaxSide = docMaxF
	}

	// 2. Perspective metrics from Borders quads
	perspQuads := quadsOrig
	if len(perspQuads) == 0 {
		perspQuads = quadsRot
	}
	var perspAngleAny, perspRatioAny any
	var perspMaxAngleDev, perspOppEdgeRatio float64
	hasPersp := len(perspQuads) > 0
	if hasPersp {
		for _, q := range perspQuads {
			a, r := quadPerspectiveMetrics(q)
			if a > perspMaxAngleDev {
				perspMaxAngleDev = a
			}
			if r > perspOppEdgeRatio {
				perspOppEdgeRatio = r
			}
		}
		perspMaxAngleDev = tensor.RoundHalfEven(perspMaxAngleDev, 2)
		perspOppEdgeRatio = tensor.RoundHalfEven(perspOppEdgeRatio, 4)
		perspAngleAny = perspMaxAngleDev
		perspRatioAny = perspOppEdgeRatio
	}

	// 3. Clipped edges on original frame (info-only)
	var clippedAny any
	clippedEdges := 0
	hasClipped := false
	if len(quadsOrig) > 0 && in.FrameH > 0 && in.FrameW > 0 {
		for _, q := range quadsOrig {
			clippedEdges += clippedEdgesCount(q, in.FrameW, in.FrameH, thr.ClippedTolPx)
		}
		hasClipped = true
		clippedAny = clippedEdges
	}

	var blurCoefAny, glareCoefAny any
	if in.QualityScores != nil {
		if v, ok := in.QualityScores["Blur"]; ok {
			blurCoefAny = tensor.RoundHalfEven(v, 4)
		}
		if v, ok := in.QualityScores["Glare"]; ok {
			glareCoefAny = tensor.RoundHalfEven(v, 4)
		}
	}

	var docConfAny any
	if in.DocConf != nil {
		docConfAny = tensor.RoundHalfEven(*in.DocConf, 4)
	}

	blurSource := "physics"
	var qnBlurRiskAny, qnBlurP90Any, qnGlareRiskAny, qnGlareMaxAny, qnInfoCellsAny any
	if useQn {
		blurSource = "quality_net"
		qnBlurRiskAny = in.QualityNet.BlurRisk
		qnBlurP90Any = in.QualityNet.BlurP90
		qnGlareRiskAny = in.QualityNet.GlareRisk
		qnGlareMaxAny = in.QualityNet.GlareMax
		qnInfoCellsAny = in.QualityNet.InfoCells
	}

	var lapAny, photoMedAny, photoP95Any, photoStdAny, photoDynAny, photoB250Any any
	if photo.valid {
		lapAny = photo.lapVarNorm1000
		photoMedAny = photo.median
		photoP95Any = photo.p95
		photoStdAny = photo.std
		photoDynAny = photo.dynRange
		photoB250Any = photo.bright250Frac
	}

	var qMedAny, qW2Any, qDirAny, supAny, lowEAny, maxClipAny, maxBLossAny any
	if phys.valid {
		if phys.hasQReblurMedian {
			qMedAny = phys.qReblurMedian
		}
		if phys.hasQReblurWorst2 {
			qW2Any = phys.qReblurWorst2
		}
		if phys.hasQDirGap {
			qDirAny = phys.qDirGap
		}
		supAny = phys.supportCells
		lowEAny = phys.lowEnergyCells
		maxClipAny = phys.maxCellClip250
		maxBLossAny = phys.maxCellBrightLoss
	}

	metrics := map[string]any{
		"doc_min_side":         docMinSide,
		"doc_max_side":         docMaxSide,
		"doc_conf":             docConfAny,
		"blur_source":          blurSource,
		"qn_blur_risk":         qnBlurRiskAny,
		"qn_blur_p90":          qnBlurP90Any,
		"qn_glare_risk":        qnGlareRiskAny,
		"qn_glare_max":         qnGlareMaxAny,
		"qn_info_cells":        qnInfoCellsAny,
		"blur_coef":            blurCoefAny,
		"glare_coef":           glareCoefAny,
		"lap_var_norm1000":     lapAny,
		"q_reblur_median":      qMedAny,
		"q_reblur_worst2":      qW2Any,
		"q_dir_gap":            qDirAny,
		"support_cells":        supAny,
		"low_energy_cells":     lowEAny,
		"max_cell_clip250":     maxClipAny,
		"max_cell_bright_loss": maxBLossAny,
		"photo_median":         photoMedAny,
		"photo_p95":            photoP95Any,
		"photo_std":            photoStdAny,
		"photo_dyn_range":      photoDynAny,
		"photo_bright250_frac": photoB250Any,
		"persp_max_angle_dev":  perspAngleAny,
		"persp_opp_edge_ratio": perspRatioAny,
		"quad_clipped_edges":   clippedAny,
	}

	reasons := []QualityGateReason{}

	// --- Rule 1: doc_too_small ---
	if hasDims {
		if docMinF < thr.DocMinSideReject {
			reasons = append(reasons, makeReason("doc_too_small", "reject", docMinF, thr.DocMinSideReject))
		} else if docMaxF < thr.DocMaxSideReject {
			reasons = append(reasons, makeReason("doc_too_small", "reject", docMaxF, thr.DocMaxSideReject))
		} else if docMinF < thr.DocMinSideWarn {
			reasons = append(reasons, makeReason("doc_too_small", "warn", docMinF, thr.DocMinSideWarn))
		} else if docMaxF < thr.DocMaxSideWarn {
			reasons = append(reasons, makeReason("doc_too_small", "warn", docMaxF, thr.DocMaxSideWarn))
		}
	}

	// --- Rule 2: blur (QualityNet v2 primary; 12-cell Reblur + Laplacian fallback) ---
	if useQn {
		br := in.QualityNet.BlurRisk
		bp90 := in.QualityNet.BlurP90
		if br >= thr.QnBlurReject {
			reasons = append(reasons, makeReason("blur", "reject", br, thr.QnBlurReject))
		} else if br >= thr.QnBlurWarn {
			reasons = append(reasons, makeReason("blur", "warn", br, thr.QnBlurWarn))
		} else if bp90 >= thr.QnBlurP90Warn {
			reasons = append(reasons, makeReason("blur", "warn", bp90, thr.QnBlurP90Warn))
		}
	} else {
		lapReliable := photo.valid && photo.std >= thr.BlurLapMinStd
		if phys.hasQReblurMedian && phys.qReblurMedian < thr.ReblurMedianReject {
			reasons = append(reasons, makeReason("blur", "reject", phys.qReblurMedian, thr.ReblurMedianReject))
		} else if phys.hasQDirGap && phys.qDirGap >= thr.ReblurDirGapReject {
			reasons = append(reasons, makeReason("blur", "reject", phys.qDirGap, thr.ReblurDirGapReject))
		} else if lapReliable && photo.lapVarNorm1000 < thr.BlurLapReject {
			reasons = append(reasons, makeReason("blur", "reject", photo.lapVarNorm1000, thr.BlurLapReject))
		} else if phys.valid && phys.supportCells <= thr.ReblurMinSupportReject {
			reasons = append(reasons, makeReason("blur", "reject", float64(phys.supportCells), float64(thr.ReblurMinSupportReject)))
		} else if phys.hasQReblurMedian && phys.qReblurMedian < thr.ReblurMedianWarn {
			reasons = append(reasons, makeReason("blur", "warn", phys.qReblurMedian, thr.ReblurMedianWarn))
		} else if phys.hasQReblurWorst2 && phys.supportCells >= thr.ReblurWorst2MinSupport && phys.qReblurWorst2 < thr.ReblurWorst2Warn {
			reasons = append(reasons, makeReason("blur", "warn", phys.qReblurWorst2, thr.ReblurWorst2Warn))
		} else if phys.hasQDirGap && phys.qDirGap >= thr.ReblurDirGapWarn {
			reasons = append(reasons, makeReason("blur", "warn", phys.qDirGap, thr.ReblurDirGapWarn))
		} else if lapReliable && photo.lapVarNorm1000 < thr.BlurLapWarn {
			reasons = append(reasons, makeReason("blur", "warn", photo.lapVarNorm1000, thr.BlurLapWarn))
		}
	}

	// --- Rule 3: too_dark ---
	if photo.valid {
		if photo.median < thr.DarkMedianReject && photo.p95 < thr.DarkP95Reject {
			reasons = append(reasons, makeReason("too_dark", "reject", photo.median, thr.DarkMedianReject))
		} else if photo.median < thr.DarkMedianWarn {
			reasons = append(reasons, makeReason("too_dark", "warn", photo.median, thr.DarkMedianWarn))
		} else if photo.p95 < thr.DarkP95Warn {
			reasons = append(reasons, makeReason("too_dark", "warn", photo.p95, thr.DarkP95Warn))
		}
	}

	// --- Rule 4: too_bright (gated by dynamic range to protect white-paper scans) ---
	if photo.valid {
		if photo.bright250Frac > thr.Bright250FracReject && photo.dynRange < thr.BrightDynRangeReject {
			reasons = append(reasons, makeReason("too_bright", "reject", photo.bright250Frac, thr.Bright250FracReject))
		} else if photo.bright250Frac > thr.Bright250FracWarn && photo.dynRange < thr.BrightDynRangeWarn {
			reasons = append(reasons, makeReason("too_bright", "warn", photo.bright250Frac, thr.Bright250FracWarn))
		}
	}

	// --- Rule 5: low_contrast ---
	if photo.valid {
		if photo.dynRange < thr.LowContrastDynReject {
			reasons = append(reasons, makeReason("low_contrast", "reject", photo.dynRange, thr.LowContrastDynReject))
		} else if photo.std < thr.LowContrastStdReject {
			reasons = append(reasons, makeReason("low_contrast", "reject", photo.std, thr.LowContrastStdReject))
		} else if photo.dynRange < thr.LowContrastDynWarn {
			reasons = append(reasons, makeReason("low_contrast", "warn", photo.dynRange, thr.LowContrastDynWarn))
		} else if photo.std < thr.LowContrastStdWarn {
			reasons = append(reasons, makeReason("low_contrast", "warn", photo.std, thr.LowContrastStdWarn))
		}
	}

	// --- Rule 6: low_doc_conf (reject < 0.35, warn < 0.75) ---
	if in.DocConf != nil {
		conf := *in.DocConf
		if conf < thr.DocConfReject {
			reasons = append(reasons, makeReason("low_doc_conf", "reject", conf, thr.DocConfReject))
		} else if conf < thr.DocConfWarn {
			reasons = append(reasons, makeReason("low_doc_conf", "warn", conf, thr.DocConfWarn))
		}
	}

	// --- Rule 7: glare (warn-only; QualityNet v2 primary, localized clipping fallback) ---
	if useQn {
		gr := in.QualityNet.GlareRisk
		gmax := in.QualityNet.GlareMax
		if gr >= thr.QnGlareWarn {
			reasons = append(reasons, makeReason("glare", "warn", gr, thr.QnGlareWarn))
		} else if gmax >= thr.QnGlareMaxWarn {
			reasons = append(reasons, makeReason("glare", "warn", gmax, thr.QnGlareMaxWarn))
		}
	} else if phys.valid {
		if photo.valid && photo.median < thr.GlareWhitePaperMedianGuard && phys.maxCellClip250 >= thr.GlareCellClipWarn {
			reasons = append(reasons, makeReason("glare", "warn", phys.maxCellClip250, thr.GlareCellClipWarn))
		} else if phys.maxCellBrightLoss >= thr.GlareBrightLossWarn {
			reasons = append(reasons, makeReason("glare", "warn", phys.maxCellBrightLoss, thr.GlareBrightLossWarn))
		}
	}

	// --- Rule 8: extreme_perspective (warn-only) ---
	if hasPersp {
		if perspMaxAngleDev > thr.PerspAngleDevWarn {
			reasons = append(reasons, makeReason("extreme_perspective", "warn", perspMaxAngleDev, thr.PerspAngleDevWarn))
		} else if perspOppEdgeRatio > thr.PerspOppEdgeRatioWarn {
			reasons = append(reasons, makeReason("extreme_perspective", "warn", perspOppEdgeRatio, thr.PerspOppEdgeRatioWarn))
		}
	}

	// --- Rule 9: doc_clipped (info-only, never elevates status to warn/reject) ---
	if hasClipped && clippedEdges > 0 {
		reasons = append(reasons, makeReason("doc_clipped", "info", float64(clippedEdges), 1.0))
	}

	status := "pass"
	hasReject, hasWarn := false, false
	for _, r := range reasons {
		switch r.Severity {
		case "reject":
			hasReject = true
		case "warn":
			hasWarn = true
		}
	}
	if hasReject {
		status = "reject"
	} else if hasWarn {
		status = "warn"
	}

	return &QualityGateResult{
		Status:  status,
		Mode:    normMode,
		Stopped: normMode == QualityGateModeReject && status == "reject",
		Reasons: reasons,
		Metrics: metrics,
	}
}

var nonTextFieldLabels = map[string]bool{
	"Face":       true,
	"Signature":  true,
	"Stamp":      true,
	"CoatOfArms": true,
}

var specularExcludeLabels = map[string]bool{
	"Face":       true,
	"CoatOfArms": true,
	"Stamp":      true,
}

type requiredFieldsPrefix struct {
	prefix string
	fields []string
}

// Core identifying fields expected on clean full-document scans. If one disappears
// alongside a localized specular hotspot or inner QualityNet glare peak, it is a
// strong indicator that glare erased the field before TextFieldsDetector could see it.
var requiredFieldsByPrefix = []requiredFieldsPrefix{
	{"INTPASSPORT_", []string{"Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"}},
	{"EXTPASSPORT", []string{"Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"}},
	{"DL_", []string{"Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"}},
	{"SNILS_", []string{"Last_name_ru", "First_name_ru", "Licence_number"}},
	{"STS_", []string{"Licence_number", "Reg_number"}},
}

func requiredFieldsForDocType(docType string) []string {
	if docType == "" || strings.HasPrefix(docType, "INTPASSPORTADDR") {
		return nil
	}
	for _, entry := range requiredFieldsByPrefix {
		if strings.HasPrefix(docType, entry.prefix) {
			return entry.fields
		}
	}
	return nil
}

// histMedianU8 computes the exact median from a 256-bin uint8 histogram (O(256), zero sort).
func histMedianU8(hist *[256]int, n int) float64 {
	if n <= 0 {
		return 0.0
	}
	halfLo := (n - 1) / 2
	halfHi := n / 2
	acc := 0
	vLo, vHi := 0, 0
	foundLo := false
	for b := 0; b < 256; b++ {
		acc += hist[b]
		if !foundLo && acc > halfLo {
			vLo = b
			foundLo = true
		}
		if acc > halfHi {
			vHi = b
			break
		}
	}
	return 0.5 * float64(vLo+vHi)
}

func metricFloat64(metrics map[string]any, key string) (float64, bool) {
	v, ok := metrics[key]
	if !ok || v == nil {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}

// ApplyFieldGlareCheck projects localized glare signals onto text fields and detects
// field-erasing specular hotspots. Mirrors pipeline/quality_gate.py::apply_field_glare_check.
//
// Runs after TextFieldsDetector without extra model calls:
//  1. Projects the 32x32 QualityNet glare map (>= QnFieldGlareWarn) and full-res saturation
//     (gray >= 248, >= FieldClip248Warn when photo_median < FieldClipWhitePaperMedianGuard)
//     onto detected text boxes.
//  2. Detects 8-connected specular hotspots (gray >= max(SpecularSpotMinGray, photo_median +
//     SpecularSpotMedianDelta)) inside the inner document area (excluding outer 5% border and
//     Face/CoatOfArms/Stamp):
//     - Strong hotspot confirmed by QualityNet warns even when glare erased a field completely
//       so no text box was detected.
//     - Missing required field for docType combined with either a localized hotspot or inner
//       QualityNet glare peak warns and reports the missing field(s) in glare_missing_fields.
func ApplyFieldGlareCheck(
	gate *QualityGateResult,
	docImg imaging.Image,
	boxes []postprocess.Box,
	glareMap []float32,
	docType string,
	thr QualityGateThresholds,
) *QualityGateResult {
	if gate == nil || docImg.Empty() {
		return gate
	}
	h, w := docImg.Height(), docImg.Width()
	if h <= 0 || w <= 0 {
		return gate
	}

	if gate.Metrics == nil {
		gate.Metrics = map[string]any{}
	}
	pMed, hasPMed := metricFloat64(gate.Metrics, "photo_median")
	allowClip := hasPMed && pMed < thr.FieldClipWhitePaperMedianGuard

	var gray []byte
	hasGray := false
	if allowClip {
		gBytes, gw, gh, ok := toGrayBytes(docImg)
		if ok && gw == w && gh == h && len(gBytes) >= w*h {
			gray = gBytes
			hasGray = true
		}
	}

	const grid = modules.QualityNetGridSize
	const gridPlane = grid * grid
	hasGmap := len(glareMap) == gridPlane

	maxSide := h
	if w > maxSide {
		maxSide = w
	}
	scale := math.Min(1.0, float64(modules.QualityNetInputSize)/float64(maxSide))

	type rectInt struct {
		x1, y1, x2, y2 int
	}

	maxFieldQn := 0.0
	maxFieldClip := 0.0
	glaredFields := []string{}
	seenFields := map[string]bool{}
	detectedLabels := map[string]bool{}
	var excludedRects []rectInt

	for _, b := range boxes {
		label := b.Label
		if label == "" {
			continue
		}
		detectedLabels[label] = true

		if b.X2 <= b.X1 || b.Y2 <= b.Y1 {
			continue
		}

		if specularExcludeLabels[label] {
			ex1 := clampInt(int(math.RoundToEven(b.X1)), 0, w-1)
			ey1 := clampInt(int(math.RoundToEven(b.Y1)), 0, h-1)
			ex2 := clampInt(int(math.RoundToEven(b.X2)), ex1+1, w)
			ey2 := clampInt(int(math.RoundToEven(b.Y2)), ey1+1, h)
			excludedRects = append(excludedRects, rectInt{ex1, ey1, ex2, ey2})
		}

		if nonTextFieldLabels[label] {
			continue
		}

		qnVal := 0.0
		if hasGmap {
			gx1 := clampInt(int(math.Floor(b.X1*scale/16.0)), 0, grid-1)
			gy1 := clampInt(int(math.Floor(b.Y1*scale/16.0)), 0, grid-1)
			x2Adj := math.Max(b.X1, b.X2-1e-3)
			y2Adj := math.Max(b.Y1, b.Y2-1e-3)
			gx2 := clampInt(int(math.Floor(x2Adj*scale/16.0)), gx1, grid-1)
			gy2 := clampInt(int(math.Floor(y2Adj*scale/16.0)), gy1, grid-1)

			qnVal = float64(glareMap[gy1*grid+gx1])
			for gy := gy1; gy <= gy2; gy++ {
				row := gy * grid
				for gx := gx1; gx <= gx2; gx++ {
					if v := float64(glareMap[row+gx]); v > qnVal {
						qnVal = v
					}
				}
			}
			if qnVal > maxFieldQn {
				maxFieldQn = qnVal
			}
		}

		clipVal := 0.0
		if hasGray {
			ix1 := clampInt(int(math.RoundToEven(b.X1)), 0, w-1)
			iy1 := clampInt(int(math.RoundToEven(b.Y1)), 0, h-1)
			ix2 := clampInt(int(math.RoundToEven(b.X2)), ix1+1, w)
			iy2 := clampInt(int(math.RoundToEven(b.Y2)), iy1+1, h)
			total := 0
			satCount := 0
			for y := iy1; y < iy2; y++ {
				row := y * w
				for x := ix1; x < ix2; x++ {
					total++
					if gray[row+x] >= 248 {
						satCount++
					}
				}
			}
			if total > 0 {
				clipVal = float64(satCount) / float64(total)
				if clipVal > maxFieldClip {
					maxFieldClip = clipVal
				}
			}
		}

		if qnVal >= thr.QnFieldGlareWarn || clipVal >= thr.FieldClip248Warn {
			if !seenFields[label] {
				seenFields[label] = true
				glaredFields = append(glaredFields, label)
			}
		}
	}

	// --- Step 2: Box-independent specular hotspot & inner QualityNet glare peak ---
	spotFrac := 0.0
	spotQn := 0.0
	spotDiff := 0.0
	if hasGray && hasPMed {
		my := int(math.RoundToEven(float64(h) * 0.05))
		if my < 1 {
			my = 1
		}
		mx := int(math.RoundToEven(float64(w) * 0.05))
		if mx < 1 {
			mx = 1
		}
		if h > 2*my && w > 2*mx {
			satThr := math.Max(thr.SpecularSpotMinGray, pMed+thr.SpecularSpotMedianDelta)
			satThrInt := int(math.Ceil(satThr))

			// 0 = background, 1 = unvisited foreground, 2 = visited foreground.
			// After BFS finishes, sat == 0 is background and sat > 0 is foreground.
			sat := make([]byte, w*h)
			for y := my; y < h-my; y++ {
				row := y * w
				for x := mx; x < w-mx; x++ {
					if int(gray[row+x]) >= satThrInt {
						sat[row+x] = 1
					}
				}
			}
			for _, r := range excludedRects {
				for y := r.y1; y < r.y2; y++ {
					row := y * w
					for x := r.x1; x < r.x2; x++ {
						sat[row+x] = 0
					}
				}
			}

			bestArea := 0
			bestX, bestY, bestW, bestH := 0, 0, 0, 0
			var queue []int
			for y := my; y < h-my; y++ {
				row := y * w
				for x := mx; x < w-mx; x++ {
					start := row + x
					if sat[start] != 1 {
						continue
					}
					sat[start] = 2
					queue = append(queue[:0], start)
					area := 0
					minX, maxX := x, x
					minY, maxY := y, y
					for head := 0; head < len(queue); head++ {
						cur := queue[head]
						area++
						cy := cur / w
						cx := cur - cy*w
						if cx < minX {
							minX = cx
						}
						if cx > maxX {
							maxX = cx
						}
						if cy < minY {
							minY = cy
						}
						if cy > maxY {
							maxY = cy
						}
						for dy := -1; dy <= 1; dy++ {
							ny := cy + dy
							if ny < my || ny >= h-my {
								continue
							}
							nrow := ny * w
							for dx := -1; dx <= 1; dx++ {
								if dx == 0 && dy == 0 {
									continue
								}
								nx := cx + dx
								if nx < mx || nx >= w-mx {
									continue
								}
								nidx := nrow + nx
								if sat[nidx] == 1 {
									sat[nidx] = 2
									queue = append(queue, nidx)
								}
							}
						}
					}
					if area > bestArea {
						bestArea = area
						bestX = minX
						bestY = minY
						bestW = maxX - minX + 1
						bestH = maxY - minY + 1
					}
				}
			}

			if bestArea > 0 {
				spotFrac = float64(bestArea) / float64(h*w)
				if hasGmap {
					gx1 := clampInt(int(math.Floor(float64(bestX)*scale/16.0)), 0, grid-1)
					gy1 := clampInt(int(math.Floor(float64(bestY)*scale/16.0)), 0, grid-1)
					xEnd := bestX + bestW - 1
					if xEnd < bestX {
						xEnd = bestX
					}
					yEnd := bestY + bestH - 1
					if yEnd < bestY {
						yEnd = bestY
					}
					gx2 := clampInt(int(math.Floor(float64(xEnd)*scale/16.0)), gx1, grid-1)
					gy2 := clampInt(int(math.Floor(float64(yEnd)*scale/16.0)), gy1, grid-1)
					spotQn = float64(glareMap[gy1*grid+gx1])
					for gy := gy1; gy <= gy2; gy++ {
						grow := gy * grid
						for gx := gx1; gx <= gx2; gx++ {
							if v := float64(glareMap[grow+gx]); v > spotQn {
								spotQn = v
							}
						}
					}
				}

				px1 := bestX - bestW
				if px1 < 0 {
					px1 = 0
				}
				py1 := bestY - bestH
				if py1 < 0 {
					py1 = 0
				}
				px2 := bestX + 2*bestW
				if px2 > w {
					px2 = w
				}
				py2 := bestY + 2*bestH
				if py2 > h {
					py2 = h
				}

				var bgHist [256]int
				bgCount := 0
				for y := py1; y < py2; y++ {
					row := y * w
					for x := px1; x < px2; x++ {
						if sat[row+x] == 0 {
							bgHist[gray[row+x]]++
							bgCount++
						}
					}
				}

				var fgSum int64
				fgCount := 0
				for y := bestY; y < bestY+bestH; y++ {
					row := y * w
					for x := bestX; x < bestX+bestW; x++ {
						if sat[row+x] > 0 {
							fgSum += int64(gray[row+x])
							fgCount++
						}
					}
				}

				if bgCount > 0 && fgCount > 0 {
					spotDiff = float64(fgSum)/float64(fgCount) - histMedianU8(&bgHist, bgCount)
				}
			}
		}
	}

	innerQnMax := 0.0
	if hasGmap {
		vh := clampInt(int(math.RoundToEven(float64(h)*scale/16.0)), 1, grid)
		vw := clampInt(int(math.RoundToEven(float64(w)*scale/16.0)), 1, grid)
		y0, y1 := 0, vh
		if vh >= 6 {
			y0, y1 = 1, vh-1
		}
		x0, x1 := 0, vw
		if vw >= 6 {
			x0, x1 = 1, vw-1
		}
		for gy := y0; gy < y1; gy++ {
			cyDoc := (float64(gy) + 0.5) * 16.0 / scale
			grow := gy * grid
			for gx := x0; gx < x1; gx++ {
				cxDoc := (float64(gx) + 0.5) * 16.0 / scale
				excluded := false
				for _, r := range excludedRects {
					if cxDoc >= float64(r.x1) && cxDoc <= float64(r.x2) &&
						cyDoc >= float64(r.y1) && cyDoc <= float64(r.y2) {
						excluded = true
						break
					}
				}
				if excluded {
					continue
				}
				if v := float64(glareMap[grow+gx]); v > innerQnMax {
					innerQnMax = v
				}
			}
		}
	}

	// --- Step 3: Missing required fields check ---
	reqFields := requiredFieldsForDocType(docType)
	var missingReq []string
	for _, f := range reqFields {
		if !detectedLabels[f] {
			missingReq = append(missingReq, f)
		}
	}

	strongSpotWarn := spotFrac >= thr.SpecularSpotFracWarn &&
		spotDiff >= thr.SpecularSpotDiffWarn &&
		spotQn >= thr.SpecularSpotQnWarn
	missingFieldGlareWarn := len(missingReq) > 0 &&
		((spotFrac >= thr.MissingFieldSpotFracWarn && spotDiff >= thr.MissingFieldSpotDiffWarn) ||
			innerQnMax >= thr.MissingFieldInnerQnWarn)

	glareMissingFields := []string{}
	if missingFieldGlareWarn {
		glareMissingFields = missingReq
	}

	if hasGmap {
		gate.Metrics["field_glare_max"] = tensor.RoundHalfEven(maxFieldQn, 4)
	} else {
		gate.Metrics["field_glare_max"] = nil
	}
	if hasGray {
		gate.Metrics["field_clip248_max"] = tensor.RoundHalfEven(maxFieldClip, 4)
	} else {
		gate.Metrics["field_clip248_max"] = nil
	}
	gate.Metrics["glared_fields"] = glaredFields
	if hasGray {
		gate.Metrics["specular_spot_frac"] = tensor.RoundHalfEven(spotFrac, 5)
	} else {
		gate.Metrics["specular_spot_frac"] = nil
	}
	if hasGray && hasGmap {
		gate.Metrics["specular_spot_qn"] = tensor.RoundHalfEven(spotQn, 4)
	} else {
		gate.Metrics["specular_spot_qn"] = nil
	}
	if hasGray {
		gate.Metrics["specular_spot_diff"] = tensor.RoundHalfEven(spotDiff, 1)
	} else {
		gate.Metrics["specular_spot_diff"] = nil
	}
	if hasGmap {
		gate.Metrics["inner_glare_max"] = tensor.RoundHalfEven(innerQnMax, 4)
	} else {
		gate.Metrics["inner_glare_max"] = nil
	}
	gate.Metrics["glare_missing_fields"] = glareMissingFields

	if len(glaredFields) > 0 || strongSpotWarn || missingFieldGlareWarn {
		hasGlare := false
		for _, r := range gate.Reasons {
			if r.Code == "glare" {
				hasGlare = true
				break
			}
		}
		if !hasGlare {
			switch {
			case len(glaredFields) > 0:
				if maxFieldClip >= thr.FieldClip248Warn && maxFieldQn < thr.QnFieldGlareWarn {
					gate.Reasons = append(gate.Reasons, makeReason("glare", "warn", maxFieldClip, thr.FieldClip248Warn))
				} else {
					gate.Reasons = append(gate.Reasons, makeReason("glare", "warn", maxFieldQn, thr.QnFieldGlareWarn))
				}
			case strongSpotWarn:
				gate.Reasons = append(gate.Reasons, makeReason("glare", "warn", spotQn, thr.SpecularSpotQnWarn))
			case innerQnMax >= thr.MissingFieldInnerQnWarn:
				gate.Reasons = append(gate.Reasons, makeReason("glare", "warn", innerQnMax, thr.MissingFieldInnerQnWarn))
			default:
				gate.Reasons = append(gate.Reasons, makeReason("glare", "warn", spotFrac, thr.MissingFieldSpotFracWarn))
			}
		}
		if gate.Status == "pass" {
			gate.Status = "warn"
		}
	}

	return gate
}
