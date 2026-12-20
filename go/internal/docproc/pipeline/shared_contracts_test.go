package pipeline

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
)

const laplacianPhotometryContractPath = "../../../../base/contracts/laplacian_photometry.json"

type laplacianPhotometryContract struct {
	SchemaVersion int    `json:"schema_version"`
	Origin        string `json:"origin"`
	Tolerances    struct {
		RawLaplacianVarAbs float64 `json:"raw_laplacian_var_abs"`
		PhotoScalarAbs     float64 `json:"photo_scalar_abs"`
		PhotoBright250Abs  float64 `json:"photo_bright250_abs"`
		LapVarNorm1000Rel  float64 `json:"lap_var_norm1000_rel"`
	} `json:"tolerances"`
	Cases []laplacianPhotometryCase `json:"cases"`
}

type laplacianPhotometryCase struct {
	ID                      string `json:"id"`
	Description             string `json:"description"`
	Height                  int    `json:"height"`
	Width                   int    `json:"width"`
	RGBFlat                 []int  `json:"rgb_flat"`
	ExpectedRawLaplacianVar float64 `json:"expected_raw_laplacian_var"`
	ExpectedPhotometry      struct {
		PhotoMedian        float64 `json:"photo_median"`
		PhotoP5            float64 `json:"photo_p5"`
		PhotoP95           float64 `json:"photo_p95"`
		PhotoDynRange      float64 `json:"photo_dyn_range"`
		PhotoStd           float64 `json:"photo_std"`
		PhotoBright250Frac float64 `json:"photo_bright250_frac"`
		LapVarNorm1000     float64 `json:"lap_var_norm1000"`
	} `json:"expected_photometry"`
	MathProperties struct {
		RawLaplacianVarExact *float64 `json:"raw_laplacian_var_exact"`
		PhotoStdExact        *float64 `json:"photo_std_exact"`
		PhotoDynRangeExact   *float64 `json:"photo_dyn_range_exact"`
	} `json:"math_properties"`
}

func loadLaplacianPhotometryContract(t *testing.T) laplacianPhotometryContract {
	t.Helper()
	raw, err := os.ReadFile(laplacianPhotometryContractPath)
	if err != nil {
		t.Fatalf("failed to read shared contract %s: %v", laplacianPhotometryContractPath, err)
	}
	var contract laplacianPhotometryContract
	if err := json.Unmarshal(raw, &contract); err != nil {
		t.Fatalf("failed to parse shared contract %s: %v", laplacianPhotometryContractPath, err)
	}
	if len(contract.Cases) == 0 {
		t.Fatalf("shared contract %s contains no cases", laplacianPhotometryContractPath)
	}
	return contract
}

func rgbFlatToBytes(t *testing.T, vals []int, w, h int) []byte {
	t.Helper()
	want := w * h * 3
	if len(vals) != want {
		t.Fatalf("rgb_flat length %d != %d (%dx%dx3)", len(vals), want, w, h)
	}
	out := make([]byte, want)
	for i, v := range vals {
		if v < 0 || v > 255 {
			t.Fatalf("rgb_flat[%d]=%d out of [0,255]", i, v)
		}
		out[i] = byte(v)
	}
	return out
}

// rgbImageFromFlat constructs an RGB imaging.Image by passing BGR-ordered bytes to
// imaging.NewBGRFromBytes and flipping via imaging.BGRToRGB so channel order is explicit.
func rgbImageFromFlat(t *testing.T, rgb []byte, w, h int) imaging.Image {
	t.Helper()
	bgr := make([]byte, len(rgb))
	for i := 0; i < len(rgb); i += 3 {
		bgr[i] = rgb[i+2]
		bgr[i+1] = rgb[i+1]
		bgr[i+2] = rgb[i]
	}
	bgrImg, err := imaging.NewBGRFromBytes(bgr, w, h)
	if err != nil {
		t.Fatalf("NewBGRFromBytes(%dx%d): %v", w, h, err)
	}
	defer bgrImg.Close()
	return imaging.BGRToRGB(bgrImg)
}

func assertNearAbs(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %v, want %v (abs tol %v, diff %v)", name, got, want, tol, math.Abs(got-want))
	}
}

func TestSharedLaplacianPhotometryContract(t *testing.T) {
	contract := loadLaplacianPhotometryContract(t)
	tol := contract.Tolerances

	for _, tc := range contract.Cases {
		tc := tc
		t.Run(tc.ID, func(t *testing.T) {
			rgb := rgbFlatToBytes(t, tc.RGBFlat, tc.Width, tc.Height)
			img := rgbImageFromFlat(t, rgb, tc.Width, tc.Height)
			defer img.Close()

			gray, gw, gh, ok := toGrayBytes(img)
			if !ok || gw != tc.Width || gh != tc.Height {
				t.Fatalf("toGrayBytes failed: ok=%v w=%d h=%d (want %dx%d)", ok, gw, gh, tc.Width, tc.Height)
			}
			rawLap := laplacianVar3x3Reflect101(gray, gw, gh)
			assertNearAbs(t, "raw_laplacian_var", rawLap, tc.ExpectedRawLaplacianVar, tol.RawLaplacianVarAbs)

			got := computeDocumentPhotometry(img)
			if !got.valid {
				t.Fatalf("computeDocumentPhotometry returned valid=false for %s", tc.ID)
			}
			want := tc.ExpectedPhotometry
			assertNearAbs(t, "photo_median", got.median, want.PhotoMedian, tol.PhotoScalarAbs)
			assertNearAbs(t, "photo_p5", got.p5, want.PhotoP5, tol.PhotoScalarAbs)
			assertNearAbs(t, "photo_p95", got.p95, want.PhotoP95, tol.PhotoScalarAbs)
			assertNearAbs(t, "photo_dyn_range", got.dynRange, want.PhotoDynRange, tol.PhotoScalarAbs)
			assertNearAbs(t, "photo_std", got.std, want.PhotoStd, tol.PhotoScalarAbs)
			assertNearAbs(t, "photo_bright250_frac", got.bright250Frac, want.PhotoBright250Frac, tol.PhotoBright250Abs)

			if want.LapVarNorm1000 == 0 {
				assertNearAbs(t, "lap_var_norm1000", got.lapVarNorm1000, 0, tol.RawLaplacianVarAbs)
			} else {
				relDiff := math.Abs(got.lapVarNorm1000-want.LapVarNorm1000) / math.Abs(want.LapVarNorm1000)
				if relDiff > tol.LapVarNorm1000Rel {
					t.Errorf("lap_var_norm1000 = %v, want %v (rel diff %v > tol %v)",
						got.lapVarNorm1000, want.LapVarNorm1000, relDiff, tol.LapVarNorm1000Rel)
				}
			}

			mp := tc.MathProperties
			if mp.RawLaplacianVarExact != nil {
				assertNearAbs(t, "math.raw_laplacian_var_exact", rawLap, *mp.RawLaplacianVarExact, tol.RawLaplacianVarAbs)
			}
			if mp.PhotoStdExact != nil {
				assertNearAbs(t, "math.photo_std_exact", got.std, *mp.PhotoStdExact, 1e-9)
			}
			if mp.PhotoDynRangeExact != nil {
				assertNearAbs(t, "math.photo_dyn_range_exact", got.dynRange, *mp.PhotoDynRangeExact, 1e-9)
			}
		})
	}
}

func TestAsymmetricRgbContractCatchesRgbBgrSwap(t *testing.T) {
	contract := loadLaplacianPhotometryContract(t)
	var tc *laplacianPhotometryCase
	for i := range contract.Cases {
		if contract.Cases[i].ID == "asymmetric_rgb_13x17" {
			tc = &contract.Cases[i]
			break
		}
	}
	if tc == nil {
		t.Fatalf("case asymmetric_rgb_13x17 not found in %s", laplacianPhotometryContractPath)
	}

	rgb := rgbFlatToBytes(t, tc.RGBFlat, tc.Width, tc.Height)
	rgbImg := rgbImageFromFlat(t, rgb, tc.Width, tc.Height)
	defer rgbImg.Close()
	bgrImg := imaging.ToBGR(rgbImg)
	defer bgrImg.Close()

	rgbPhoto := computeDocumentPhotometry(rgbImg)
	bgrPhoto := computeDocumentPhotometry(bgrImg)
	if !rgbPhoto.valid || !bgrPhoto.valid {
		t.Fatalf("expected valid photometry: rgb=%v bgr=%v", rgbPhoto.valid, bgrPhoto.valid)
	}
	diff := math.Abs(rgbPhoto.median - bgrPhoto.median)
	if diff <= 5.0 {
		t.Fatalf("expected RGB/BGR swap to shift photo_median by > 5.0, got rgb=%v bgr=%v diff=%v",
			rgbPhoto.median, bgrPhoto.median, diff)
	}
}

func encodePNG(t *testing.T, src image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func assertQualityNetPreprocessValid(t *testing.T, img imaging.Image) {
	t.Helper()
	arr, validGrid, err := modules.PreprocessQualityNet(img)
	if err != nil {
		t.Fatalf("PreprocessQualityNet: %v", err)
	}
	wantShape := []int{1, 3, modules.QualityNetInputSize, modules.QualityNetInputSize}
	if len(arr.Shape) != len(wantShape) {
		t.Fatalf("PreprocessQualityNet shape = %v, want %v", arr.Shape, wantShape)
	}
	for i := range wantShape {
		if arr.Shape[i] != wantShape[i] {
			t.Fatalf("PreprocessQualityNet shape = %v, want %v", arr.Shape, wantShape)
		}
	}
	if arr.Count() != 3*modules.QualityNetInputSize*modules.QualityNetInputSize {
		t.Fatalf("PreprocessQualityNet count = %d, unexpected", arr.Count())
	}
	anyValid := false
	for y := 0; y < modules.QualityNetGridSize && !anyValid; y++ {
		for x := 0; x < modules.QualityNetGridSize; x++ {
			if validGrid[y][x] {
				anyValid = true
				break
			}
		}
	}
	if !anyValid {
		t.Fatalf("PreprocessQualityNet returned empty valid grid")
	}
}

func TestAdversarialImageFormatsAndDimensions(t *testing.T) {
	t.Run("rgba_opaque_matches_rgb", func(t *testing.T) {
		const w, h = 64, 48
		rgba := image.NewRGBA(image.Rect(0, 0, w, h))
		rgbFlat := make([]byte, w*h*3)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r := uint8((x * 4) % 256)
				g := uint8((y * 5) % 256)
				b := uint8(((x + y) * 3) % 256)
				rgba.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
				off := (y*w + x) * 3
				rgbFlat[off] = r
				rgbFlat[off+1] = g
				rgbFlat[off+2] = b
			}
		}
		pngBytes := encodePNG(t, rgba)

		decoded, err := imaging.DecodeRGB(pngBytes)
		if err != nil {
			t.Fatalf("DecodeRGB(opaque RGBA PNG): %v", err)
		}
		defer decoded.Close()
		if decoded.Width() != w || decoded.Height() != h || decoded.Channels() != 3 {
			t.Fatalf("decoded shape = %dx%dx%d, want %dx%dx3",
				decoded.Width(), decoded.Height(), decoded.Channels(), w, h)
		}

		ref := rgbImageFromFlat(t, rgbFlat, w, h)
		defer ref.Close()

		gotPhoto := computeDocumentPhotometry(decoded)
		refPhoto := computeDocumentPhotometry(ref)
		if !gotPhoto.valid || !refPhoto.valid {
			t.Fatalf("expected valid photometry: got=%v ref=%v", gotPhoto.valid, refPhoto.valid)
		}
		assertNearAbs(t, "median", gotPhoto.median, refPhoto.median, 1e-9)
		assertNearAbs(t, "p5", gotPhoto.p5, refPhoto.p5, 1e-9)
		assertNearAbs(t, "p95", gotPhoto.p95, refPhoto.p95, 1e-9)
		assertNearAbs(t, "dynRange", gotPhoto.dynRange, refPhoto.dynRange, 1e-9)
		assertNearAbs(t, "std", gotPhoto.std, refPhoto.std, 1e-9)
		assertNearAbs(t, "bright250Frac", gotPhoto.bright250Frac, refPhoto.bright250Frac, 1e-9)
		assertNearAbs(t, "lapVarNorm1000", gotPhoto.lapVarNorm1000, refPhoto.lapVarNorm1000, 1e-9)

		qg, err := EvaluateQualityGate(QualityGateInput{
			DocImg: decoded,
			FrameW: w,
			FrameH: h,
			Mode:   QualityGateModeWarn,
		})
		if err != nil {
			t.Fatalf("EvaluateQualityGate: %v", err)
		}
		if qg.Metrics["photo_median"] == nil {
			t.Fatalf("expected non-nil photo_median metric, got %+v", qg.Metrics)
		}
		assertQualityNetPreprocessValid(t, decoded)
	})

	t.Run("rgba_semitransparent_alpha128", func(t *testing.T) {
		const w, h = 64, 48
		nrgba := image.NewNRGBA(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := uint8(30)
				if ((x/4)+(y/4))%2 == 0 {
					v = 220
				}
				nrgba.SetNRGBA(x, y, color.NRGBA{R: v, G: v / 2, B: 255 - v, A: 128})
			}
		}
		pngBytes := encodePNG(t, nrgba)

		decoded, err := imaging.DecodeRGB(pngBytes)
		if err != nil {
			t.Fatalf("DecodeRGB(semi-transparent RGBA PNG): %v", err)
		}
		defer decoded.Close()
		if decoded.Width() != w || decoded.Height() != h {
			t.Fatalf("decoded size = %dx%d, want %dx%d", decoded.Width(), decoded.Height(), w, h)
		}
		photo := computeDocumentPhotometry(decoded)
		if !photo.valid {
			t.Fatalf("expected valid photometry for alpha=128 RGBA PNG")
		}
		qg, err := EvaluateQualityGate(QualityGateInput{
			DocImg: decoded,
			FrameW: w,
			FrameH: h,
			Mode:   QualityGateModeWarn,
		})
		if err != nil {
			t.Fatalf("EvaluateQualityGate: %v", err)
		}
		if qg.Status == "" {
			t.Fatalf("expected non-empty quality gate status")
		}
		assertQualityNetPreprocessValid(t, decoded)
	})

	t.Run("grayscale_1ch_png_and_mat", func(t *testing.T) {
		const w, h = 64, 48
		gray := image.NewGray(image.Rect(0, 0, w, h))
		rawGray := make([]byte, w*h)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := uint8(25)
				if ((x/4)+(y/4))%2 == 0 {
					v = 235
				}
				gray.SetGray(x, y, color.Gray{Y: v})
				rawGray[y*w+x] = v
			}
		}
		pngBytes := encodePNG(t, gray)

		decoded, err := imaging.DecodeRGB(pngBytes)
		if err != nil {
			t.Fatalf("DecodeRGB(grayscale PNG): %v", err)
		}
		defer decoded.Close()
		if decoded.Width() != w || decoded.Height() != h {
			t.Fatalf("decoded size = %dx%d, want %dx%d", decoded.Width(), decoded.Height(), w, h)
		}
		if p := computeDocumentPhotometry(decoded); !p.valid {
			t.Fatalf("expected valid photometry for decoded grayscale PNG")
		}
		if _, err := EvaluateQualityGate(QualityGateInput{
			DocImg: decoded,
			FrameW: w,
			FrameH: h,
			Mode:   QualityGateModeWarn,
		}); err != nil {
			t.Fatalf("EvaluateQualityGate(decoded grayscale): %v", err)
		}
		assertQualityNetPreprocessValid(t, decoded)

		// Also exercise true 1-channel imaging.Image through photometry, gate, and QualityNet preprocess.
		grayImg, err := imaging.NewGrayFromBytes(rawGray, w, h)
		if err != nil {
			t.Fatalf("NewGrayFromBytes: %v", err)
		}
		defer grayImg.Close()
		if p := computeDocumentPhotometry(grayImg); !p.valid {
			t.Fatalf("expected valid photometry for 1-ch Gray Mat")
		}
		if _, err := EvaluateQualityGate(QualityGateInput{
			DocImg: grayImg,
			FrameW: w,
			FrameH: h,
			Mode:   QualityGateModeWarn,
		}); err != nil {
			t.Fatalf("EvaluateQualityGate(1-ch Gray Mat): %v", err)
		}
		assertQualityNetPreprocessValid(t, grayImg)
	})

	t.Run("odd_13x17_and_tiny_12x12", func(t *testing.T) {
		dims := []struct{ w, h int }{
			{13, 17},
			{12, 12},
		}
		for _, d := range dims {
			img := image.NewNRGBA(image.Rect(0, 0, d.w, d.h))
			for y := 0; y < d.h; y++ {
				for x := 0; x < d.w; x++ {
					img.SetNRGBA(x, y, color.NRGBA{
						R: uint8((x * 19) % 256),
						G: uint8((y * 15) % 256),
						B: uint8(((x ^ y) * 23) % 256),
						A: 255,
					})
				}
			}
			pngBytes := encodePNG(t, img)
			decoded, err := imaging.DecodeRGB(pngBytes)
			if err != nil {
				t.Fatalf("DecodeRGB(%dx%d): %v", d.w, d.h, err)
			}
			if decoded.Width() != d.w || decoded.Height() != d.h {
				_ = decoded.Close()
				t.Fatalf("decoded size = %dx%d, want %dx%d", decoded.Width(), decoded.Height(), d.w, d.h)
			}
			if p := computeDocumentPhotometry(decoded); !p.valid {
				_ = decoded.Close()
				t.Fatalf("expected valid photometry for %dx%d", d.w, d.h)
			}
			qg, err := EvaluateQualityGate(QualityGateInput{
				DocImg: decoded,
				FrameW: d.w,
				FrameH: d.h,
				Mode:   QualityGateModeWarn,
			})
			if err != nil {
				_ = decoded.Close()
				t.Fatalf("EvaluateQualityGate(%dx%d): %v", d.w, d.h, err)
			}
			if r, ok := reasonByCode(qg, "doc_too_small"); !ok || r.Severity != "reject" {
				_ = decoded.Close()
				t.Fatalf("expected doc_too_small reject for %dx%d, got %+v", d.w, d.h, qg.Reasons)
			}
			assertQualityNetPreprocessValid(t, decoded)
			_ = decoded.Close()
		}
	})

	t.Run("corrupt_jpeg_returns_error", func(t *testing.T) {
		corrupt := []byte{0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0xDE, 0xAD, 0xBE, 0xEF}
		img, err := imaging.DecodeRGB(corrupt)
		if err == nil {
			_ = img.Close()
			t.Fatalf("expected non-nil error for corrupt JPEG bytes")
		}
	})

	t.Run("empty_bytes_returns_error", func(t *testing.T) {
		img, err := imaging.DecodeRGB([]byte{})
		if err == nil {
			_ = img.Close()
			t.Fatalf("expected non-nil error for empty bytes")
		}
	})
}
