package modules

import (
	"testing"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
)

// Verifies every fast-path guard on PageRegistrar.tryQuadFirst without needing ONNX models:
// wrong page count, wrong quad count, RefitRounds > 0, and clipped quads on any of the four
// image borders must all return nil so Register() falls back to full-frame SIFT.
func TestTryQuadFirstGuards(t *testing.T) {
	gray := imaging.NewGrayFilled(1000, 800, 128)
	defer gray.Close()

	cleanQ1 := []imaging.Point{{X: 50, Y: 50}, {X: 750, Y: 50}, {X: 750, Y: 450}, {X: 50, Y: 450}}
	cleanQ2 := []imaging.Point{{X: 50, Y: 500}, {X: 750, Y: 500}, {X: 750, Y: 950}, {X: 50, Y: 950}}

	// 1. Single-page registrar (e.g. STS card) must skip quad-first.
	reg1 := &PageRegistrar{pages: []registrarPage{{name: "card"}}}
	if got := reg1.tryQuadFirst(gray, [][]imaging.Point{cleanQ1, cleanQ2}); got != nil {
		t.Fatalf("expected nil for 1-page registrar, got %+v", got)
	}

	// 2. Two-page registrar with wrong number of quads.
	reg2 := &PageRegistrar{pages: []registrarPage{{name: "p2"}, {name: "p3"}}}
	if got := reg2.tryQuadFirst(gray, nil); got != nil {
		t.Fatalf("expected nil for 0 quads, got %+v", got)
	}
	if got := reg2.tryQuadFirst(gray, [][]imaging.Point{cleanQ1}); got != nil {
		t.Fatalf("expected nil for 1 quad, got %+v", got)
	}
	if got := reg2.tryQuadFirst(gray, [][]imaging.Point{cleanQ1, cleanQ2, cleanQ1}); got != nil {
		t.Fatalf("expected nil for 3 quads, got %+v", got)
	}

	// 3. RefitRounds > 0 must bypass quad-first.
	regRefit := &PageRegistrar{pages: []registrarPage{{name: "p2"}, {name: "p3"}}, RefitRounds: 1}
	if got := regRefit.tryQuadFirst(gray, [][]imaging.Point{cleanQ1, cleanQ2}); got != nil {
		t.Fatalf("expected nil when RefitRounds > 0, got %+v", got)
	}

	// 4. Clipped quads on any of the four borders (x <= 1, y <= 1, x >= w-2, y >= h-2).
	clippedCases := []struct {
		name string
		q    []imaging.Point
	}{
		{"left_edge", []imaging.Point{{X: 1, Y: 50}, {X: 750, Y: 50}, {X: 750, Y: 450}, {X: 50, Y: 450}}},
		{"top_edge", []imaging.Point{{X: 50, Y: 1}, {X: 750, Y: 50}, {X: 750, Y: 450}, {X: 50, Y: 450}}},
		{"right_edge", []imaging.Point{{X: 50, Y: 50}, {X: 798, Y: 50}, {X: 750, Y: 450}, {X: 50, Y: 450}}},
		{"bottom_edge", []imaging.Point{{X: 50, Y: 50}, {X: 750, Y: 50}, {X: 750, Y: 998}, {X: 50, Y: 450}}},
		{"degenerate_len", []imaging.Point{{X: 50, Y: 50}, {X: 750, Y: 50}, {X: 750, Y: 450}}},
	}
	for _, tc := range clippedCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := reg2.tryQuadFirst(gray, [][]imaging.Point{tc.q, cleanQ2}); got != nil {
				t.Fatalf("expected nil for %s clipped quad, got %+v", tc.name, got)
			}
		})
	}
}

// Verifies PrepareQualityTiles produces a contiguous [28, 128, 128, 3] uint8 batch with
// RGB->BGR channel swap and column-major (xStep, yStep) tile order matching Python's
// prepare_quality_tiles.
func TestPrepareQualityTilesShapeAndChannelSwap(t *testing.T) {
	// Solid RGB(10, 20, 30) -> after RGB->BGR swap, every pixel must be (30, 20, 10).
	img := imaging.NewFilled(512, 896, 10, 20, 30)
	defer img.Close()

	tiles, err := PrepareQualityTiles(img)
	if err != nil {
		t.Fatal(err)
	}
	if tiles.Count != 28 {
		t.Fatalf("Count = %d, want 28", tiles.Count)
	}
	wantShape := []int{28, 128, 128, 3}
	if len(tiles.Batch.Shape) != 4 {
		t.Fatalf("Shape = %v, want %v", tiles.Batch.Shape, wantShape)
	}
	for i := range wantShape {
		if tiles.Batch.Shape[i] != wantShape[i] {
			t.Fatalf("Shape[%d] = %d, want %d (full=%v)", i, tiles.Batch.Shape[i], wantShape[i], tiles.Batch.Shape)
		}
	}
	u8, err := tiles.Batch.AsUint8()
	if err != nil {
		t.Fatal(err)
	}
	if len(u8) != 28*128*128*3 {
		t.Fatalf("len(U8) = %d, want %d", len(u8), 28*128*128*3)
	}
	for _, off := range []int{0, 128 * 128 * 3, len(u8) - 3} {
		if u8[off] != 30 || u8[off+1] != 20 || u8[off+2] != 10 {
			t.Fatalf("pixel at %d = (%d,%d,%d), want (30,20,10)", off, u8[off], u8[off+1], u8[off+2])
		}
	}
}
