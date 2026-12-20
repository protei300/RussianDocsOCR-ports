package pipeline

import (
	"bytes"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"runtime"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/config"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
)

func TestImagingResourceTrackerCatchesLeakAndDoubleClose(t *testing.T) {
	imaging.ResetResourceStats()
	baseLive := imaging.LiveImages()
	baseDouble := imaging.DoubleCloseCount()

	// Normal create + close returns LiveImages to baseline with zero double-closes.
	normal := imaging.NewFilled(24, 32, 10, 20, 30)
	if got := imaging.LiveImages(); got != baseLive+1 {
		_ = normal.Close()
		t.Fatalf("after NewFilled: LiveImages=%d, want %d", got, baseLive+1)
	}
	if err := normal.Close(); err != nil {
		t.Fatalf("normal.Close: %v", err)
	}
	if got := imaging.LiveImages(); got != baseLive {
		t.Fatalf("after Close: LiveImages=%d, want %d", got, baseLive)
	}
	if got := imaging.DoubleCloseCount(); got != baseDouble {
		t.Fatalf("after single Close: DoubleCloseCount=%d, want %d", got, baseDouble)
	}

	// Negative control #1: creating an Image without closing must raise LiveImages by 1.
	leaked := imaging.NewFilled(24, 32, 40, 50, 60)
	if got := imaging.LiveImages(); got != baseLive+1 {
		_ = leaked.Close()
		t.Fatalf("leak control: LiveImages=%d, want %d", got, baseLive+1)
	}
	if err := leaked.Close(); err != nil {
		t.Fatalf("leaked.Close: %v", err)
	}
	if got := imaging.LiveImages(); got != baseLive {
		t.Fatalf("after closing leaked image: LiveImages=%d, want %d", got, baseLive)
	}

	// Negative control #2: calling Close twice (including via a value copy) must increment
	// DoubleCloseCount and must NOT underflow LiveImages.
	dup := imaging.NewFilled(24, 32, 70, 80, 90)
	alias := dup
	if err := dup.Close(); err != nil {
		t.Fatalf("dup.Close: %v", err)
	}
	if err := alias.Close(); err != nil {
		t.Fatalf("alias.Close (double): %v", err)
	}
	if got := imaging.DoubleCloseCount(); got != baseDouble+1 {
		t.Fatalf("after double Close: DoubleCloseCount=%d, want %d", got, baseDouble+1)
	}
	if got := imaging.LiveImages(); got != baseLive {
		t.Fatalf("after double Close: LiveImages=%d, want %d (must not underflow)", got, baseLive)
	}

	// Zero-value Image is unowned and must be safe to close repeatedly without affecting counters.
	var zero imaging.Image
	_ = zero.Close()
	_ = zero.Close()
	if got := imaging.LiveImages(); got != baseLive {
		t.Fatalf("after zero Close: LiveImages=%d, want %d", got, baseLive)
	}
	if got := imaging.DoubleCloseCount(); got != baseDouble+1 {
		t.Fatalf("after zero Close: DoubleCloseCount=%d, want %d", got, baseDouble+1)
	}
}

func makeSyntheticDocumentImage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := color.RGBA{R: 245, G: 245, B: 242, A: 255}
			if (y%32) < 8 && (x%16) < 10 && x > 40 && x < w-40 && y > 40 && y < h-40 {
				c = color.RGBA{R: 30, G: 30, B: 35, A: 255}
			}
			img.SetRGBA(x, y, c)
		}
	}
	return img
}

func TestSequentialDocumentProcessingNoNativeImageLeak(t *testing.T) {
	synth := makeSyntheticDocumentImage(640, 480)
	var pngBuf, jpgBuf bytes.Buffer
	if err := png.Encode(&pngBuf, synth); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	if err := jpeg.Encode(&jpgBuf, synth, &jpeg.Options{Quality: 90}); err != nil {
		t.Fatalf("jpeg.Encode: %v", err)
	}
	pngBytes := pngBuf.Bytes()
	jpgBytes := jpgBuf.Bytes()

	imaging.ResetResourceStats()
	baseLive := imaging.LiveImages()
	baseDouble := imaging.DoubleCloseCount()

	runtime.GC()
	var memBefore runtime.MemStats
	runtime.ReadMemStats(&memBefore)

	const iters = 20
	for i := 0; i < iters; i++ {
		payload := pngBytes
		if i%2 == 1 {
			payload = jpgBytes
		}
		func() {
			img, err := imaging.DecodeRGB(payload)
			if err != nil {
				t.Fatalf("iter %d DecodeRGB: %v", i, err)
			}
			defer img.Close()

			resized := imaging.Resize(img, 320, 240, imaging.InterArea)
			defer resized.Close()

			crop, err := imaging.ClampedCrop(resized, 10, 10, 300, 220)
			if err != nil {
				t.Fatalf("iter %d ClampedCrop: %v", i, err)
			}
			defer crop.Close()

			if photo := computeDocumentPhotometry(crop); !photo.valid {
				t.Fatalf("iter %d expected valid photometry", i)
			}
			if _, err := EvaluateQualityGate(QualityGateInput{
				DocImg: crop,
				FrameW: 640,
				FrameH: 480,
				Mode:   QualityGateModeWarn,
			}); err != nil {
				t.Fatalf("iter %d EvaluateQualityGate: %v", i, err)
			}
		}()
	}

	if got := imaging.LiveImages(); got != baseLive {
		t.Fatalf("after %d sequential decode+gate iterations: LiveImages=%d, want %d", iters, got, baseLive)
	}
	if got := imaging.DoubleCloseCount(); got != baseDouble {
		t.Fatalf("after %d sequential decode+gate iterations: DoubleCloseCount=%d, want %d", iters, got, baseDouble)
	}

	runtime.GC()
	var memAfter runtime.MemStats
	runtime.ReadMemStats(&memAfter)
	t.Logf("20 sequential decode+resize+crop+gate iterations: HeapAlloc before=%d after=%d delta=%d bytes, Sys before=%d after=%d",
		memBefore.HeapAlloc, memAfter.HeapAlloc, int64(memAfter.HeapAlloc)-int64(memBefore.HeapAlloc),
		memBefore.Sys, memAfter.Sys)

	// Optional end-to-end Recognizer leak check when full models are available.
	root, err := config.ModelsRoot()
	if err != nil {
		t.Logf("skipping full Recognizer leak pass: %v", err)
		return
	}
	if err := inference.InitEnvironment(); err != nil {
		t.Logf("skipping full Recognizer leak pass: ONNX Runtime unavailable: %v", err)
		return
	}
	rec, err := NewRecognizer(RecognizerOptions{
		Root:        root,
		ModelFormat: "ONNX",
		Device:      inference.CPU,
		OcrDevice:   inference.CPU,
		Threads:     1,
	})
	if err != nil {
		t.Logf("skipping full Recognizer leak pass: NewRecognizer failed: %v", err)
		return
	}
	defer rec.Close()

	recBaseLive := imaging.LiveImages()
	recBaseDouble := imaging.DoubleCloseCount()
	const recIters = 5
	for i := 0; i < recIters; i++ {
		func() {
			img, derr := imaging.DecodeRGB(pngBytes)
			if derr != nil {
				t.Fatalf("rec iter %d DecodeRGB: %v", i, derr)
			}
			defer img.Close()

			res, rerr := rec.RunImage(img, RunOptions{
				ImgSize:         1500,
				QualityGateMode: QualityGateModeWarn,
			})
			if rerr != nil {
				t.Fatalf("rec iter %d RunImage: %v", i, rerr)
			}
			defer res.Close()
		}()
	}
	if got := imaging.LiveImages(); got != recBaseLive {
		t.Fatalf("after %d sequential RunImage calls: LiveImages=%d, want %d", recIters, got, recBaseLive)
	}
	if got := imaging.DoubleCloseCount(); got != recBaseDouble {
		t.Fatalf("after %d sequential RunImage calls: DoubleCloseCount=%d, want %d", recIters, got, recBaseDouble)
	}
}
