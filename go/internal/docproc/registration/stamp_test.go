package registration

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/config"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/inference"
)

func TestCleanDateText(t *testing.T) {
	cases := map[string]string{
		"14.03.2022 г.":  "14.03.2022",
		"14.03.2022 Г":   "14.03.2022",
		"  14.03.2022  ": "14.03.2022",
	}
	for in, want := range cases {
		if got := CleanDateText(in); got != want {
			t.Errorf("CleanDateText(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestLineOrder(t *testing.T) {
	q := []imaging.Point{{X: 10, Y: 10}, {X: 10, Y: 110}, {X: 30, Y: 110}, {X: 30, Y: 10}}
	ordered := LineOrder(q, false)
	if ordered[1].X < ordered[0].X {
		t.Fatalf("expected ordered[1].X >= ordered[0].X, got %v", ordered)
	}
}

func TestEstimateStampAngleFallbackWithoutChannelCrash(t *testing.T) {
	// Solid light background with dark blocks (no long Hough lines) exercises DocDeskewer fallback.
	w, h := 200, 120
	buf := make([]byte, w*h*3)
	for i := range buf {
		buf[i] = 240
	}
	for y := 45; y < 75; y++ {
		for x := 30; x < 170; x++ {
			if (x/10)%2 == 0 {
				o := (y*w + x) * 3
				buf[o], buf[o+1], buf[o+2] = 20, 20, 20
			}
		}
	}
	bgr, err := imaging.NewBGRFromBytes(buf, w, h)
	if err != nil {
		t.Fatal(err)
	}
	defer bgr.Close()

	angle := EstimateStampAngle(bgr)
	if angle < -10.0 || angle > 10.0 {
		t.Fatalf("EstimateStampAngle out of range: %v", angle)
	}

	// Single-channel input must also succeed cleanly.
	gray := imaging.BGRToGray(bgr)
	defer gray.Close()
	grayAngle := EstimateStampAngle(gray)
	if grayAngle < -10.0 || grayAngle > 10.0 {
		t.Fatalf("EstimateStampAngle(gray) out of range: %v", grayAngle)
	}
}

func TestOrderAndLinkChronologicalAndCancel(t *testing.T) {
	stamps := []ReadStampEntry{
		{Index: 1, Kind: "registered", CanonicalDate: "10.01.2015"},
		{Index: 2, Kind: "deregistered", CanonicalDate: "15.05.2018"},
		{Index: 3, Kind: "registered", CanonicalDate: "20.06.2018"},
	}
	ordered, orderBy := orderAndLink(stamps)
	if orderBy != "date" {
		t.Fatalf("orderBy = %q, want date", orderBy)
	}
	if len(ordered) != 3 {
		t.Fatalf("len = %d, want 3", len(ordered))
	}
	// Freshest first: #3 (current), #2 (cancels #1), #1
	if ordered[0].Index != 3 || !ordered[0].Current || ordered[0].Cancels != 0 {
		t.Errorf("stamp[0] = %+v, want index=3 current=true cancels=0", ordered[0])
	}
	if ordered[1].Index != 2 || ordered[1].Current || ordered[1].Cancels != 1 {
		t.Errorf("stamp[1] = %+v, want index=2 current=false cancels=1", ordered[1])
	}
	if ordered[2].Index != 1 || ordered[2].Current || ordered[2].Cancels != 0 {
		t.Errorf("stamp[2] = %+v, want index=1 current=false cancels=0", ordered[2])
	}
}

func TestEndToEndSyntheticRegistrationPage(t *testing.T) {
	modelsRoot, err := config.ModelsRoot()
	if err != nil || !RegistrationPageReaderAvailable(modelsRoot) {
		t.Skipf("StampOCR/RegistrationStamps models not available locally: %v", err)
	}
	sample := filepath.Join(modelsRoot, "conformance", "material", "INTPASSPORTADDR_ALL", "synth_01_INTPASSPORTADDR_ALL.jpg")
	if _, err := os.Stat(sample); err != nil {
		t.Skipf("synthetic sample not found at %s", sample)
	}

	img, err := imaging.LoadRGB(sample)
	if err != nil {
		t.Fatalf("LoadRGB: %v", err)
	}
	defer img.Close()

	reader := NewRegistrationPageReader(modelsRoot, inference.CPU, 1, false)
	defer reader.Close()

	got, err := reader.ReadCanvas(img, nil)
	if err != nil {
		t.Fatalf("ReadCanvas: %v", err)
	}
	if got.OrderBy != "date" {
		t.Fatalf("OrderBy = %q, want date", got.OrderBy)
	}
	if len(got.Stamps) != 1 {
		t.Fatalf("len(Stamps) = %d, want 1", len(got.Stamps))
	}
	st := got.Stamps[0]
	if st.Kind != "registered" {
		t.Errorf("Kind = %q, want registered", st.Kind)
	}
	if !st.Current {
		t.Errorf("Current = false, want true")
	}
	if st.CanonicalDate != "16.04.2000" {
		t.Errorf("CanonicalDate = %q, want 16.04.2000", st.CanonicalDate)
	}
	wantFields := map[string]string{
		"date":        "16 АПРЕЛЯ 2000",
		"addr_line":   "ОБЛ. ПРИМЕРСКАЯ\nГ. ПРИМЕРСК, Р-Н\nЗАРЕЧНЫЙ\nУЛ. ПОЛЕВАЯ, Д. 19,\nКОРП. 6, КВ. 94",
		"code":        "999-321",
		"issuer_line": "ОМВД РОССИИ\nПО Г. ПРИМЕРСКУ",
	}
	for k, want := range wantFields {
		if gotVal := st.Fields[k]; gotVal != want {
			t.Errorf("Fields[%q] = %q, want %q", k, gotVal, want)
		}
	}
}
