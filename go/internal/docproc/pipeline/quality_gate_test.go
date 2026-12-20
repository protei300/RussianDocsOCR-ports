package pipeline

import (
	"math"
	"os"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
)

func f64ptr(v float64) *float64 { return &v }

func reasonByCode(res *QualityGateResult, code string) (QualityGateReason, bool) {
	for _, r := range res.Reasons {
		if r.Code == code {
			return r, true
		}
	}
	return QualityGateReason{}, false
}

func makeSharpGridImage(t *testing.T, h, w int) imaging.Image {
	t.Helper()
	buf := make([]byte, h*w)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			// High-contrast 4px checkerboard stripes mimicking crisp dark ink on paper
			if ((x/4)+(y/4))%2 == 0 {
				buf[y*w+x] = 240
			} else {
				buf[y*w+x] = 25
			}
		}
	}
	img, err := imaging.NewGrayFromBytes(buf, w, h)
	if err != nil {
		t.Fatalf("NewGrayFromBytes: %v", err)
	}
	return img
}

func makeBlurredBytes(w, h int, sigmaPasses int) []byte {
	buf := make([]byte, h*w)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if ((x/8)+(y/8))%2 == 0 {
				buf[y*w+x] = 230
			} else {
				buf[y*w+x] = 30
			}
		}
	}
	for i := 0; i < sigmaPasses; i++ {
		buf = binomialBlur5x5U8(buf, w, h)
	}
	return buf
}

func TestNormalizeQualityGateMode(t *testing.T) {
	cases := []struct {
		in   string
		want string
		ok   bool
	}{
		{"", "warn", true},
		{"  ", "warn", true},
		{"warn", "warn", true},
		{"WARN", "warn", true},
		{"reject", "reject", true},
		{" ReJeCt ", "reject", true},
		{"off", "off", true},
		{"strict", "", false},
	}
	for _, tc := range cases {
		got, err := NormalizeQualityGateMode(tc.in)
		if tc.ok && err != nil {
			t.Errorf("NormalizeQualityGateMode(%q) unexpected err: %v", tc.in, err)
		}
		if !tc.ok && err == nil {
			t.Errorf("NormalizeQualityGateMode(%q) expected error, got %q", tc.in, got)
		}
		if tc.ok && got != tc.want {
			t.Errorf("NormalizeQualityGateMode(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestDefaultQualityGateThresholds(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	if thr.DocMinSideReject != 250 || thr.DocMaxSideReject != 350 ||
		thr.DocMinSideWarn != 380 || thr.DocMaxSideWarn != 550 {
		t.Fatalf("unexpected doc size thresholds: %+v", thr)
	}
	if thr.QnBlurReject != 0.58 || thr.QnBlurWarn != 0.22 || thr.QnBlurP90Warn != 0.32 ||
		thr.QnGlareWarn != 0.72 || thr.QnGlareMaxWarn != 0.82 {
		t.Fatalf("unexpected QualityNet thresholds: %+v", thr)
	}
	if thr.QnFieldGlareWarn != 0.48 || thr.FieldClip248Warn != 0.25 || thr.FieldClipWhitePaperMedianGuard != 215.0 {
		t.Fatalf("unexpected field glare thresholds: %+v", thr)
	}
	if thr.SpecularSpotMinGray != 235.0 || thr.SpecularSpotMedianDelta != 35.0 ||
		thr.SpecularSpotFracWarn != 0.003 || thr.SpecularSpotDiffWarn != 45.0 ||
		thr.SpecularSpotQnWarn != 0.45 || thr.MissingFieldSpotFracWarn != 0.002 ||
		thr.MissingFieldSpotDiffWarn != 30.0 || thr.MissingFieldInnerQnWarn != 0.45 {
		t.Fatalf("unexpected specular spot thresholds: %+v", thr)
	}
	if thr.DocConfReject != 0.35 || thr.DocConfWarn != 0.75 {
		t.Fatalf("unexpected DocConf thresholds: %+v", thr)
	}
	if thr.PerspAngleDevWarn != 15.0 || thr.PerspOppEdgeRatioWarn != 1.35 || thr.ClippedTolPx != 2.0 {
		t.Fatalf("unexpected geometry thresholds: %+v", thr)
	}
}

func TestU8HistStatsAndLaplacian(t *testing.T) {
	// [0, 10, 20, ..., 100]: 11 values, p5=5, p50=50, p95=95
	vals := make([]byte, 11)
	for i := range vals {
		vals[i] = byte(i * 10)
	}
	p5, p50, p95, stdV, b250, b235 := u8HistStats(vals)
	if math.Abs(p5-5.0) > 1e-9 || math.Abs(p50-50.0) > 1e-9 || math.Abs(p95-95.0) > 1e-9 {
		t.Fatalf("percentiles got (%v, %v, %v), want (5, 50, 95)", p5, p50, p95)
	}
	if b250 != 0 || b235 != 0 {
		t.Fatalf("expected 0 bright fracs, got (%v, %v)", b250, b235)
	}
	// Population std of {0,10,...,100} = 10 * sqrt(10)
	wantStd := 10.0 * math.Sqrt(10.0)
	if math.Abs(stdV-wantStd) > 1e-9 {
		t.Fatalf("std got %v, want %v", stdV, wantStd)
	}

	// Uniform image must have Laplacian variance == 0.
	flat := make([]byte, 16)
	for i := range flat {
		flat[i] = 128
	}
	if v := laplacianVar3x3Reflect101(flat, 4, 4); v != 0 {
		t.Fatalf("flat laplacian var = %v, want 0", v)
	}

	// 3x3 single center impulse 100 with REFLECT_101:
	// edge midpoints reflect the center pixel (2 neighbors = 100 each), so:
	// laplacian grid = [
	//   [  0,  200,   0],
	//   [200, -400, 200],
	//   [  0,  200,   0],
	// ] -> mean=400/9, E[x^2]=320000/9, var = 2720000/81
	imp := []byte{
		0, 0, 0,
		0, 100, 0,
		0, 0, 0,
	}
	gotLap := laplacianVar3x3Reflect101(imp, 3, 3)
	wantLap := 2720000.0 / 81.0
	if math.Abs(gotLap-wantLap) > 1e-9 {
		t.Fatalf("impulse laplacian var = %v, want %v", gotLap, wantLap)
	}
}

func TestGeometryRules(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	goodPhoto := docPhotometry{valid: true, median: 180, p5: 25, p95: 225, dynRange: 200, std: 55, bright250Frac: 0.01, lapVarNorm1000: 250}
	goodQn := &modules.QualityNetResult{Valid: true, BlurRisk: 0.05, BlurP90: 0.08, GlareRisk: 0.1, GlareMax: 0.15, InfoCells: 100}

	// 1. doc_too_small reject (min side < 250)
	boxSmall := [4]float64{0, 0, 200, 600}
	res := evaluateQualityGateCore(QualityGateInput{
		DocumentBox: &boxSmall,
		DocConf:     f64ptr(0.95),
		QualityNet:  goodQn,
	}, "reject", thr, nil, nil, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "doc_too_small"); !ok || r.Severity != "reject" {
		t.Fatalf("expected doc_too_small reject, got %+v", res.Reasons)
	}
	if res.Status != "reject" || !res.Stopped {
		t.Fatalf("expected status=reject stopped=true, got status=%s stopped=%v", res.Status, res.Stopped)
	}

	// 2. doc_too_small warn (max side < 550)
	boxWarn := [4]float64{0, 0, 400, 500}
	res = evaluateQualityGateCore(QualityGateInput{
		DocumentBox: &boxWarn,
		DocConf:     f64ptr(0.95),
		QualityNet:  goodQn,
	}, "warn", thr, nil, nil, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "doc_too_small"); !ok || r.Severity != "warn" {
		t.Fatalf("expected doc_too_small warn, got %+v", res.Reasons)
	}
	if res.Status != "warn" || res.Stopped {
		t.Fatalf("expected status=warn stopped=false, got status=%s stopped=%v", res.Status, res.Stopped)
	}

	// 3. extreme_perspective (warn-only)
	skewed := [][]imaging.Point{{
		{X: 100, Y: 100}, {X: 700, Y: 100}, {X: 850, Y: 500}, {X: 0, Y: 500},
	}}
	boxOk := [4]float64{0, 0, 900, 600}
	res = evaluateQualityGateCore(QualityGateInput{
		DocumentBox: &boxOk,
		DocConf:     f64ptr(0.95),
		QualityNet:  goodQn,
	}, "reject", thr, skewed, skewed, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "extreme_perspective"); !ok || r.Severity != "warn" {
		t.Fatalf("expected extreme_perspective warn, got %+v", res.Reasons)
	}
	if res.Status != "warn" || res.Stopped {
		t.Fatalf("perspective must be warn-only, got status=%s stopped=%v", res.Status, res.Stopped)
	}

	// 4. doc_clipped (info-only: must stay pass)
	clipped := [][]imaging.Point{{
		{X: 0, Y: 100}, {X: 800, Y: 100}, {X: 800, Y: 600}, {X: 0, Y: 600},
	}}
	res = evaluateQualityGateCore(QualityGateInput{
		FrameW:      1000,
		FrameH:      800,
		DocConf:     f64ptr(0.95),
		QualityNet:  goodQn,
	}, "reject", thr, clipped, clipped, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "doc_clipped"); !ok || r.Severity != "info" || r.Value != 1 {
		t.Fatalf("expected doc_clipped info with value=1, got %+v", res.Reasons)
	}
	if res.Status != "pass" || res.Stopped {
		t.Fatalf("doc_clipped must stay pass, got status=%s stopped=%v", res.Status, res.Stopped)
	}
}

func TestPhotometryAndWhitePaperProtection(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	goodQn := &modules.QualityNetResult{Valid: true, BlurRisk: 0.05, BlurP90: 0.05, GlareRisk: 0.05, GlareMax: 0.05, InfoCells: 50}
	boxOk := [4]float64{0, 0, 1000, 700}

	// Too dark reject (median < 40 && p95 < 65)
	dark := docPhotometry{valid: true, median: 25, p5: 5, p95: 55, dynRange: 50, std: 18, bright250Frac: 0.0, lapVarNorm1000: 100}
	res := evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.9), QualityNet: goodQn}, "warn", thr, nil, nil, dark, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "too_dark"); !ok || r.Severity != "reject" {
		t.Fatalf("expected too_dark reject, got %+v", res.Reasons)
	}
	// In warn mode, Stopped must stay false even when status == reject.
	if res.Status != "reject" || res.Stopped {
		t.Fatalf("warn mode must never stop: status=%s stopped=%v", res.Status, res.Stopped)
	}

	// Too bright reject (bright250 > 0.75 && dynRange < 40)
	washed := docPhotometry{valid: true, median: 253, p5: 225, p95: 255, dynRange: 30, std: 10, bright250Frac: 0.85, lapVarNorm1000: 50}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.9), QualityNet: goodQn}, "reject", thr, nil, nil, washed, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "too_bright"); !ok || r.Severity != "reject" {
		t.Fatalf("expected too_bright reject, got %+v", res.Reasons)
	}

	// White-paper scan protection: >75% bright white pixels, BUT dark text gives high dyn_range=220 and std=45!
	whiteScan := docPhotometry{valid: true, median: 252, p5: 35, p95: 255, dynRange: 220, std: 45, bright250Frac: 0.82, lapVarNorm1000: 300}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.9), QualityNet: goodQn}, "reject", thr, nil, nil, whiteScan, earlyQualityPhysics{}, true)
	if _, ok := reasonByCode(res, "too_bright"); ok {
		t.Fatalf("white-paper scan must NOT trigger too_bright: %+v", res.Reasons)
	}
	if res.Status != "pass" {
		t.Fatalf("white-paper scan must pass, got %s (%+v)", res.Status, res.Reasons)
	}

	// Low contrast reject (dynRange < 35)
	flat := docPhotometry{valid: true, median: 130, p5: 115, p95: 145, dynRange: 30, std: 18, bright250Frac: 0.0, lapVarNorm1000: 100}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.9), QualityNet: goodQn}, "warn", thr, nil, nil, flat, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "low_contrast"); !ok || r.Severity != "reject" {
		t.Fatalf("expected low_contrast reject, got %+v", res.Reasons)
	}

	// DocConf reject < 0.35 and warn < 0.75
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.30), QualityNet: goodQn}, "warn", thr, nil, nil, whiteScan, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "low_doc_conf"); !ok || r.Severity != "reject" {
		t.Fatalf("expected low_doc_conf reject, got %+v", res.Reasons)
	}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.60), QualityNet: goodQn}, "warn", thr, nil, nil, whiteScan, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "low_doc_conf"); !ok || r.Severity != "warn" {
		t.Fatalf("expected low_doc_conf warn, got %+v", res.Reasons)
	}
}

func TestQualityNetPrimaryAndFallbackRules(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	goodPhoto := docPhotometry{valid: true, median: 180, p5: 25, p95: 225, dynRange: 200, std: 55, bright250Frac: 0.01, lapVarNorm1000: 250}
	boxOk := [4]float64{0, 0, 1000, 700}

	// QualityNet blur reject (>= 0.58)
	qnBlurRej := &modules.QualityNetResult{Valid: true, BlurRisk: 0.60, BlurP90: 0.70, GlareRisk: 0.1, GlareMax: 0.1, InfoCells: 120}
	res := evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95), QualityNet: qnBlurRej}, "reject", thr, nil, nil, goodPhoto, earlyQualityPhysics{}, true)
	if res.Metrics["blur_source"] != "quality_net" {
		t.Fatalf("blur_source=%v, want quality_net", res.Metrics["blur_source"])
	}
	if r, ok := reasonByCode(res, "blur"); !ok || r.Severity != "reject" {
		t.Fatalf("expected blur reject, got %+v", res.Reasons)
	}
	if !res.Stopped {
		t.Fatalf("reject mode must stop on QualityNet blur reject")
	}

	// QualityNet blur_p90 warn (>= 0.32 while blur_risk < 0.22)
	qnP90 := &modules.QualityNetResult{Valid: true, BlurRisk: 0.10, BlurP90: 0.35, GlareRisk: 0.1, GlareMax: 0.1, InfoCells: 120}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95), QualityNet: qnP90}, "warn", thr, nil, nil, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "blur"); !ok || r.Severity != "warn" {
		t.Fatalf("expected blur p90 warn, got %+v", res.Reasons)
	}

	// QualityNet glare_max warn-only (>= 0.82)
	qnGlare := &modules.QualityNetResult{Valid: true, BlurRisk: 0.05, BlurP90: 0.08, GlareRisk: 0.20, GlareMax: 0.85, InfoCells: 120}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95), QualityNet: qnGlare}, "reject", thr, nil, nil, goodPhoto, earlyQualityPhysics{}, true)
	if r, ok := reasonByCode(res, "glare"); !ok || r.Severity != "warn" {
		t.Fatalf("expected glare warn, got %+v", res.Reasons)
	}
	if res.Status != "warn" || res.Stopped {
		t.Fatalf("glare must be warn-only, got status=%s stopped=%v", res.Status, res.Stopped)
	}

	// Physics fallback: white-paper median guard suppresses max_cell_clip250 glare warn on scans
	physClip := earlyQualityPhysics{valid: true, supportCells: 12, hasQReblurMedian: true, qReblurMedian: 0.65, maxCellClip250: 0.55, maxCellBrightLoss: 0.02}
	whitePhoto := docPhotometry{valid: true, median: 230, p5: 30, p95: 255, dynRange: 225, std: 50, bright250Frac: 0.60, lapVarNorm1000: 300}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95)}, "warn", thr, nil, nil, whitePhoto, physClip, false)
	if res.Metrics["blur_source"] != "physics" {
		t.Fatalf("blur_source=%v, want physics", res.Metrics["blur_source"])
	}
	if _, ok := reasonByCode(res, "glare"); ok {
		t.Fatalf("white-paper median >= 215 should suppress clip glare warn: %+v", res.Reasons)
	}

	// Same clipping on non-white-paper doc (median < 215) triggers glare warn
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95)}, "warn", thr, nil, nil, goodPhoto, physClip, false)
	if r, ok := reasonByCode(res, "glare"); !ok || r.Severity != "warn" {
		t.Fatalf("expected physics glare warn on median<215, got %+v", res.Reasons)
	}

	// Physics blur reject via low support_cells (<= 2)
	physLowSup := earlyQualityPhysics{valid: true, supportCells: 2, hasQReblurMedian: true, qReblurMedian: 0.60}
	res = evaluateQualityGateCore(QualityGateInput{DocumentBox: &boxOk, DocConf: f64ptr(0.95)}, "warn", thr, nil, nil, goodPhoto, physLowSup, false)
	if r, ok := reasonByCode(res, "blur"); !ok || r.Severity != "reject" {
		t.Fatalf("expected blur reject on support_cells<=2, got %+v", res.Reasons)
	}
}

func TestPhysicsKernelDistinguishesSharpFromBlurred(t *testing.T) {
	w, h := 320, 240
	sharp := make([]byte, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if ((x/4)+(y/4))%2 == 0 {
				sharp[y*w+x] = 240
			} else {
				sharp[y*w+x] = 25
			}
		}
	}
	blurred := makeBlurredBytes(w, h, 8)

	pSharp := computeEarlyQualityPhysicsGray(sharp, w, h, 200.0)
	pBlur := computeEarlyQualityPhysicsGray(blurred, w, h, 200.0)
	if !pSharp.valid || !pBlur.valid {
		t.Fatalf("expected valid physics results: sharp=%v blur=%v", pSharp.valid, pBlur.valid)
	}
	if !pSharp.hasQReblurMedian || !pBlur.hasQReblurMedian {
		t.Fatalf("expected q_reblur_median on both images")
	}
	if pSharp.qReblurMedian <= pBlur.qReblurMedian {
		t.Fatalf("expected sharp q_reblur (%v) > blurred q_reblur (%v)", pSharp.qReblurMedian, pBlur.qReblurMedian)
	}
}

func TestSummarizeQualityNetOutputs(t *testing.T) {
	const g = modules.QualityNetGridSize
	const plane = g * g
	spatial := make([]float32, 3*plane)
	var valid [g][g]bool

	// Mark 4x4 top-left grid as valid (16 cells), 5 of them with info >= 0.18
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			valid[y][x] = true
			idx := y*g + x
			spatial[plane+idx] = 0.05   // background blur
			spatial[2*plane+idx] = 0.01 // background glare
		}
	}
	infoVals := []float32{0.1, 0.2, 0.4, 0.6, 0.8}
	for i := 0; i < 5; i++ {
		idx := (i/4)*g + (i % 4)
		spatial[idx] = 0.5
		spatial[plane+idx] = infoVals[i]
		spatial[2*plane+idx] = float32(i) * 0.2
	}
	out := modules.SummarizeQualityNetOutputs(spatial, []float32{0.25, 0.73}, valid)
	if !out.Valid || out.InfoCells != 5 {
		t.Fatalf("unexpected summary: %+v", out)
	}
	if out.BlurP50 != 0.4 || out.BlurP90 != 0.72 || out.GlareMax != 0.8 || out.GlareP95 != 0.76 {
		t.Fatalf("unexpected percentiles: %+v", out)
	}
	if len(out.GlareMap) != plane || out.GlareMap[g] != float32(4)*0.2 {
		t.Fatalf("unexpected GlareMap len=%d cell[1,0]=%v", len(out.GlareMap), out.GlareMap[g])
	}

	// Fewer than 4 info cells -> falls back to all valid cells (16).
	for i := 0; i < 5; i++ {
		idx := (i/4)*g + (i % 4)
		spatial[idx] = 0.0
	}
	spatial[0] = 0.9
	spatial[1] = 0.9
	outFallback := modules.SummarizeQualityNetOutputs(spatial, []float32{0.1, 0.1}, valid)
	if !outFallback.Valid || outFallback.InfoCells != 16 {
		t.Fatalf("expected fallback to all 16 valid cells, got %+v", outFallback)
	}
}

func TestOpenQualityNetOrNullMissingReturnsNil(t *testing.T) {
	qn, err := modules.OpenQualityNetOrNull(t.TempDir(), nil, "ONNX", inference.CPU, 1)
	if err != nil || qn != nil {
		t.Fatalf("expected (nil, nil) for missing model, got (%v, %v)", qn, err)
	}
}

func TestQualityNetRealONNXSmoke(t *testing.T) {
	const modelPath = `C:\Projects\RussianDocs\document_processing\models\QualityNet\ONNX\model.onnx`
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("QualityNet model not present at %s", modelPath)
	}
	if err := inference.InitEnvironment(); err != nil {
		t.Skipf("ONNX Runtime unavailable: %v", err)
	}
	qn, err := modules.NewQualityNet(modelPath, inference.CPU, 1)
	if err != nil {
		t.Fatalf("NewQualityNet: %v", err)
	}
	defer qn.Close()

	sharp := makeSharpGridImage(t, 480, 640)
	defer sharp.Close()
	res, err := qn.Predict(sharp)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if !res.Valid || res.InfoCells <= 0 {
		t.Fatalf("unexpected invalid QualityNet result: %+v", res)
	}
	if res.BlurRisk < 0 || res.BlurRisk > 1 || res.GlareRisk < 0 || res.GlareRisk > 1 {
		t.Fatalf("risks out of [0,1]: %+v", res)
	}

	// End-to-end EvaluateQualityGate using real QualityNet result
	docConf := 0.92
	qg, err := EvaluateQualityGate(QualityGateInput{
		DocImg:     sharp,
		FrameW:     640,
		FrameH:     480,
		DocConf:    &docConf,
		QualityNet: &res,
		Mode:       QualityGateModeWarn,
	})
	if err != nil {
		t.Fatalf("EvaluateQualityGate: %v", err)
	}
	if qg.Metrics["blur_source"] != "quality_net" {
		t.Fatalf("expected blur_source=quality_net, got %v", qg.Metrics["blur_source"])
	}
}

func makeUniformGrayWithSpot(t *testing.T, w, h int, bg byte, x1, y1, x2, y2 int, spot byte) imaging.Image {
	t.Helper()
	buf := make([]byte, w*h)
	for i := range buf {
		buf[i] = bg
	}
	for y := y1; y < y2; y++ {
		for x := x1; x < x2; x++ {
			buf[y*w+x] = spot
		}
	}
	img, err := imaging.NewGrayFromBytes(buf, w, h)
	if err != nil {
		t.Fatalf("NewGrayFromBytes: %v", err)
	}
	return img
}

func assertStringSliceMetric(t *testing.T, gate *QualityGateResult, key string, want []string) {
	t.Helper()
	raw, ok := gate.Metrics[key]
	if !ok {
		t.Fatalf("%s missing from metrics: %+v", key, gate.Metrics)
	}
	got, ok := raw.([]string)
	if !ok {
		t.Fatalf("%s has unexpected type %T: %v", key, raw, raw)
	}
	if got == nil {
		t.Fatalf("%s must be non-nil []string", key)
	}
	if len(got) != len(want) {
		t.Fatalf("%s = %v, want %v", key, got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s = %v, want %v", key, got, want)
		}
	}
}

func assertGlaredFields(t *testing.T, gate *QualityGateResult, want []string) {
	t.Helper()
	assertStringSliceMetric(t, gate, "glared_fields", want)
}

func TestApplyFieldGlareCheck(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	const w, h = 512, 512

	// Positive control 1: localized 255 spot covering >25% of Last_name_ru box on non-white doc.
	spotImg := makeUniformGrayWithSpot(t, w, h, 160, 100, 100, 200, 140, 255)
	defer spotImg.Close()
	gate1 := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 160.0},
	}
	boxes1 := []postprocess.Box{
		{X1: 100, Y1: 100, X2: 200, Y2: 140, Conf: 0.95, Cls: 0, Label: "Last_name_ru"},
	}
	ApplyFieldGlareCheck(gate1, spotImg, boxes1, nil, "", thr)
	if gate1.Status != "warn" {
		t.Fatalf("pos1: status = %q, want warn", gate1.Status)
	}
	assertGlaredFields(t, gate1, []string{"Last_name_ru"})
	if r, ok := reasonByCode(gate1, "glare"); !ok || r.Severity != "warn" {
		t.Fatalf("pos1: expected glare warn reason, got %+v", gate1.Reasons)
	}
	if gate1.Metrics["field_glare_max"] != nil {
		t.Fatalf("pos1: expected field_glare_max=nil without glare map, got %v", gate1.Metrics["field_glare_max"])
	}
	if clip, ok := gate1.Metrics["field_clip248_max"].(float64); !ok || clip < thr.FieldClip248Warn {
		t.Fatalf("pos1: expected field_clip248_max >= %v, got %v", thr.FieldClip248Warn, gate1.Metrics["field_clip248_max"])
	}

	// Negative control 1: identical 255 spot inside Face must be ignored.
	gate2 := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 160.0},
	}
	boxes2 := []postprocess.Box{
		{X1: 100, Y1: 100, X2: 200, Y2: 140, Conf: 0.95, Cls: 1, Label: "Face"},
	}
	ApplyFieldGlareCheck(gate2, spotImg, boxes2, nil, "", thr)
	if gate2.Status != "pass" {
		t.Fatalf("neg1: status = %q, want pass", gate2.Status)
	}
	assertGlaredFields(t, gate2, []string{})
	if _, ok := reasonByCode(gate2, "glare"); ok {
		t.Fatalf("neg1: Face box must not trigger glare reason, got %+v", gate2.Reasons)
	}

	// Negative control 2: bright white-paper scan (photo_median >= 215) suppresses clip check.
	whiteImg := makeUniformGrayWithSpot(t, w, h, 240, 100, 100, 200, 140, 255)
	defer whiteImg.Close()
	gate3 := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 230.0},
	}
	ApplyFieldGlareCheck(gate3, whiteImg, boxes1, nil, "", thr)
	if gate3.Status != "pass" {
		t.Fatalf("neg2: status = %q, want pass", gate3.Status)
	}
	assertGlaredFields(t, gate3, []string{})
	if gate3.Metrics["field_clip248_max"] != nil {
		t.Fatalf("neg2: expected field_clip248_max=nil on white-paper scan, got %v", gate3.Metrics["field_clip248_max"])
	}

	// Positive control 2: QualityNet glareMap cell 0.62 inside Last_name_ru triggers warn even on white paper.
	const g = modules.QualityNetGridSize
	glareMap := make([]float32, g*g)
	// Box [100..200] x [100..140] on 512x512 maps to cells gx in [6..12], gy in [6..8].
	glareMap[7*g+8] = 0.62
	gate4 := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 230.0},
	}
	ApplyFieldGlareCheck(gate4, whiteImg, boxes1, glareMap, "", thr)
	if gate4.Status != "warn" {
		t.Fatalf("pos2: status = %q, want warn", gate4.Status)
	}
	assertGlaredFields(t, gate4, []string{"Last_name_ru"})
	if r, ok := reasonByCode(gate4, "glare"); !ok || r.Severity != "warn" || r.Value != 0.62 || r.Threshold != thr.QnFieldGlareWarn {
		t.Fatalf("pos2: unexpected glare reason: %+v", gate4.Reasons)
	}
	if qnMax, ok := gate4.Metrics["field_glare_max"].(float64); !ok || qnMax != 0.62 {
		t.Fatalf("pos2: field_glare_max = %v, want 0.62", gate4.Metrics["field_glare_max"])
	}
}

func TestFieldErasingGlareCatchesMissingSurnameAndSpecularHotspot(t *testing.T) {
	thr := DefaultQualityGateThresholds()
	const w, h = 1000, 700
	const g = modules.QualityNetGridSize

	faceBox := postprocess.Box{X1: 40, Y1: 120, X2: 240, Y2: 380, Conf: 0.99, Cls: 0, Label: "Face"}
	otherFields := []postprocess.Box{
		faceBox,
		{X1: 420, Y1: 330, X2: 640, Y2: 375, Conf: 0.96, Cls: 2, Label: "First_name_ru"},
		{X1: 420, Y1: 410, X2: 620, Y2: 450, Conf: 0.95, Cls: 3, Label: "Birth_date"},
		{X1: 860, Y1: 140, X2: 910, Y2: 460, Conf: 0.97, Cls: 4, Label: "Licence_number"},
	}
	allFields := append(append([]postprocess.Box{}, otherFields...), postprocess.Box{
		X1: 420, Y1: 260, X2: 660, Y2: 310, Conf: 0.96, Cls: 1, Label: "Last_name_ru",
	})

	lowGmap := make([]float32, g*g)
	for i := range lowGmap {
		lowGmap[i] = 0.15
	}

	// Positive 1: HDR-compressed glare (240, NOT 255) erases Last_name_ru -> box is missing.
	// Spot [440..620) x [255..310) = 9900 px = 1.414% of 700k doc, diff = 240 - 175 = 65.
	wipedImg := makeUniformGrayWithSpot(t, w, h, 175, 440, 255, 620, 310, 240)
	defer wipedImg.Close()
	gateWiped := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 175.0},
	}
	ApplyFieldGlareCheck(gateWiped, wipedImg, otherFields, lowGmap, "INTPASSPORT_2011", thr)
	if gateWiped.Status != "warn" {
		t.Fatalf("pos1(wiped): status = %q, want warn", gateWiped.Status)
	}
	if r, ok := reasonByCode(gateWiped, "glare"); !ok || r.Severity != "warn" {
		t.Fatalf("pos1(wiped): expected glare warn reason, got %+v", gateWiped.Reasons)
	}
	assertGlaredFields(t, gateWiped, []string{})
	assertStringSliceMetric(t, gateWiped, "glare_missing_fields", []string{"Last_name_ru"})
	if frac, ok := gateWiped.Metrics["specular_spot_frac"].(float64); !ok || frac < 0.01 {
		t.Fatalf("pos1(wiped): specular_spot_frac = %v, want >= 0.01", gateWiped.Metrics["specular_spot_frac"])
	}
	if diff, ok := gateWiped.Metrics["specular_spot_diff"].(float64); !ok || diff < 60.0 {
		t.Fatalf("pos1(wiped): specular_spot_diff = %v, want >= 60.0", gateWiped.Metrics["specular_spot_diff"])
	}

	// Positive 2: Strong hotspot confirmed by QualityNet (>= 0.45) warns even when all fields exist
	// (and also works when len(boxes) == 0).
	hotGmap := append([]float32{}, lowGmap...)
	for gy := 8; gy < 11; gy++ {
		for gx := 14; gx < 20; gx++ {
			hotGmap[gy*g+gx] = 0.60
		}
	}
	gateSpot := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 175.0},
	}
	ApplyFieldGlareCheck(gateSpot, wipedImg, allFields, hotGmap, "INTPASSPORT_2011", thr)
	if gateSpot.Status != "warn" {
		t.Fatalf("pos2(spot): status = %q, want warn", gateSpot.Status)
	}
	if r, ok := reasonByCode(gateSpot, "glare"); !ok || r.Severity != "warn" {
		t.Fatalf("pos2(spot): expected glare warn reason, got %+v", gateSpot.Reasons)
	}
	if qn, ok := gateSpot.Metrics["specular_spot_qn"].(float64); !ok || qn < 0.55 {
		t.Fatalf("pos2(spot): specular_spot_qn = %v, want >= 0.55", gateSpot.Metrics["specular_spot_qn"])
	}

	// Verify strong hotspot also triggers with zero boxes (no early return on len(boxes) == 0).
	gateEmptyBoxes := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 175.0},
	}
	ApplyFieldGlareCheck(gateEmptyBoxes, wipedImg, nil, hotGmap, "", thr)
	if gateEmptyBoxes.Status != "warn" {
		t.Fatalf("pos2(emptyBoxes): status = %q, want warn", gateEmptyBoxes.Status)
	}
	if r, ok := reasonByCode(gateEmptyBoxes, "glare"); !ok || r.Severity != "warn" || r.Threshold != thr.SpecularSpotQnWarn {
		t.Fatalf("pos2(emptyBoxes): unexpected glare reason: %+v", gateEmptyBoxes.Reasons)
	}

	// Negative 1: Missing Last_name_ru WITHOUT glare (no spot, low inner glare_map) stays pass.
	baseImg := makeUniformGrayWithSpot(t, w, h, 175, 0, 0, 0, 0, 175)
	defer baseImg.Close()
	gateNoGlare := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 175.0},
	}
	ApplyFieldGlareCheck(gateNoGlare, baseImg, otherFields, lowGmap, "INTPASSPORT_2011", thr)
	if gateNoGlare.Status != "pass" {
		t.Fatalf("neg1(noGlare): status = %q, want pass", gateNoGlare.Status)
	}
	assertStringSliceMetric(t, gateNoGlare, "glare_missing_fields", []string{})
	if _, ok := reasonByCode(gateNoGlare, "glare"); ok {
		t.Fatalf("neg1(noGlare): unexpected glare reason: %+v", gateNoGlare.Reasons)
	}

	// Negative 2: Bright spot + QualityNet peak inside Face + all required fields present stays pass.
	faceGlareImg := makeUniformGrayWithSpot(t, w, h, 175, 80, 150, 190, 260, 255)
	defer faceGlareImg.Close()
	faceGmap := append([]float32{}, lowGmap...)
	for gy := 5; gy < 8; gy++ {
		for gx := 2; gx < 6; gx++ {
			faceGmap[gy*g+gx] = 0.70 // inside Face (x=40..240, y=120..380)
		}
	}
	gateFace := &QualityGateResult{
		Status:  "pass",
		Mode:    QualityGateModeWarn,
		Reasons: []QualityGateReason{},
		Metrics: map[string]any{"photo_median": 175.0},
	}
	ApplyFieldGlareCheck(gateFace, faceGlareImg, allFields, faceGmap, "INTPASSPORT_2011", thr)
	if gateFace.Status != "pass" {
		t.Fatalf("neg2(face): status = %q, want pass", gateFace.Status)
	}
	if frac, ok := gateFace.Metrics["specular_spot_frac"].(float64); !ok || frac != 0.0 {
		t.Fatalf("neg2(face): specular_spot_frac = %v, want 0.0", gateFace.Metrics["specular_spot_frac"])
	}
	if innerMax, ok := gateFace.Metrics["inner_glare_max"].(float64); !ok || innerMax > 0.2 {
		t.Fatalf("neg2(face): inner_glare_max = %v, want <= 0.2", gateFace.Metrics["inner_glare_max"])
	}
}
