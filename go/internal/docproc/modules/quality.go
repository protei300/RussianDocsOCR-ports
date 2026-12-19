package modules

import (
	"fmt"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/models"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/postprocess"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/tensor"
)

// windowSize is the tile edge the quality classifiers were trained on. Fixed at 128 in
// the reference ("window size must be 128").
const windowSize = 128

// qualityCanvas is the 7x4 tile grid shared by Blur and Glare (896x512, 28 tiles).
var qualityCanvas = [2]int{7, 4}

// QualityTiles holds the pre-packed [28, 128, 128, 3] uint8 batch shared between Blur
// and Glare so the 896x512 resize, RGB->BGR swap, and tile packing run once per document.
// Port of prepare_quality_tiles (blur_detector/quality.py).
type QualityTiles struct {
	Batch *tensor.Array
	Count int
}

// PrepareQualityTiles resizes img to 896x512 (7x4 tiles of 128 px), swaps RGB->BGR,
// and packs the 28 tiles in column-major (xStep, yStep) order into one contiguous uint8
// tensor of shape [28, 128, 128, 3].
//
// Safe to share read-only across concurrent Glare and Blur calls.
func PrepareQualityTiles(img imaging.Image) (*QualityTiles, error) {
	return prepareQualityTilesGrid(img, qualityCanvas[0], qualityCanvas[1])
}

func prepareQualityTilesGrid(img imaging.Image, canvasX, canvasY int) (*QualityTiles, error) {
	canvasW, canvasH := canvasX*windowSize, canvasY*windowSize
	canvas := imaging.Resize(img, canvasW, canvasH, imaging.InterLinear)
	defer canvas.Close()

	// The pipeline hands it an RGB image, and Python calls cv2.cvtColor(..., cv2.COLOR_BGR2RGB),
	// which is the same RGB<->BGR channel permutation: the quality classifiers see BGR.
	swapped := imaging.ToBGR(canvas)
	defer swapped.Close()

	src, err := swapped.Bytes()
	if err != nil {
		return nil, fmt.Errorf("modules: prepare quality tiles: %w", err)
	}

	nTiles := canvasX * canvasY
	rowStride := canvasW * 3
	tileRowBytes := windowSize * 3
	tileBytes := windowSize * tileRowBytes
	buf := make([]uint8, nTiles*tileBytes)

	tileIdx := 0
	for xStep := 0; xStep < canvasX; xStep++ {
		xOff := xStep * tileRowBytes
		for yStep := 0; yStep < canvasY; yStep++ {
			yBase := yStep * windowSize
			dstBase := tileIdx * tileBytes
			for r := 0; r < windowSize; r++ {
				srcStart := (yBase+r)*rowStride + xOff
				copy(buf[dstBase+r*tileRowBytes:dstBase+(r+1)*tileRowBytes], src[srcStart:srcStart+tileRowBytes])
			}
			tileIdx++
		}
	}

	arr, err := tensor.Uint8Of([]int{nTiles, windowSize, windowSize, 3}, buf)
	if err != nil {
		return nil, fmt.Errorf("modules: prepare quality tiles: %w", err)
	}
	return &QualityTiles{Batch: arr, Count: nTiles}, nil
}

// tileVerdict is one classified tile.
type tileVerdict struct {
	Label      string
	Confidence float64
}

func canBatchTiles(m *models.Model) bool {
	if m == nil || m.Config == nil || len(m.Config.Inputs) != 1 || len(m.Config.Outputs) != 1 {
		return false
	}
	in := m.Config.Inputs[0]
	if len(in.Shape) < 2 || in.Shape[0] != windowSize || in.Shape[1] != windowSize {
		return false
	}
	if len(in.PaddingSize) >= 2 && (in.PaddingSize[0] != 0 || in.PaddingSize[1] != 0) {
		return false
	}
	return m.Session() != nil && m.Postprocessor(0) != nil
}

// classifyTilesBatch runs one batched inference call over pre-packed 128x128 tiles and
// applies the model's postprocessor to each row independently.
func classifyTilesBatch(m *models.Model, tiles *QualityTiles) ([]tileVerdict, error) {
	raw, err := m.Session().Run([]*tensor.Array{tiles.Batch})
	if err != nil {
		return nil, err
	}
	if len(raw) == 0 {
		return nil, fmt.Errorf("modules: quality batch produced no output")
	}
	data, err := raw[0].AsFloat32()
	if err != nil {
		return nil, err
	}
	n := tiles.Count
	if len(raw[0].Shape) < 1 || raw[0].Shape[0] != n || n <= 0 || len(data)%n != 0 {
		return nil, fmt.Errorf("modules: quality batch output shape %v does not match %d tiles", raw[0].Shape, n)
	}
	stride := len(data) / n
	rowShape := make([]int, len(raw[0].Shape))
	rowShape[0] = 1
	copy(rowShape[1:], raw[0].Shape[1:])

	post := m.Postprocessor(0)
	out := make([]tileVerdict, 0, n)
	for idx := 0; idx < n; idx++ {
		rowArr, err := tensor.Float32Of(rowShape, data[idx*stride:(idx+1)*stride])
		if err != nil {
			return nil, err
		}
		res, err := post.Apply(rowArr, postprocess.Context{})
		if err != nil {
			return nil, err
		}
		cls, ok := res.(postprocess.ClassResult)
		if !ok {
			return nil, fmt.Errorf("modules: quality tile output is %T, want ClassResult", res)
		}
		out = append(out, tileVerdict{Label: cls.Label, Confidence: cls.Confidence})
	}
	return out, nil
}

// classifyTiles resizes the image to a canvas of canvasX x canvasY tiles of 128 px and
// classifies every tile (batched when the model accepts 128x128 without padding).
//
// Port of QualityChecker.perform_image, which exists in TWO near-identical copies in
// the reference (blur_detector/quality.py and glare_detector/quality.py). They are
// unified here because the difference between them is only in how the tile verdicts are
// aggregated, which lives in the callers below.
func classifyTiles(m *models.Model, img imaging.Image, canvasX, canvasY int) ([]tileVerdict, error) {
	if canBatchTiles(m) {
		tiles, err := prepareQualityTilesGrid(img, canvasX, canvasY)
		if err != nil {
			return nil, err
		}
		return classifyTilesBatch(m, tiles)
	}
	return classifyTilesPerTile(m, img, canvasX, canvasY)
}

func classifyTilesPerTile(m *models.Model, img imaging.Image, canvasX, canvasY int) ([]tileVerdict, error) {
	canvas := imaging.Resize(img, canvasX*windowSize, canvasY*windowSize, imaging.InterLinear)
	defer canvas.Close()

	swapped := imaging.ToBGR(canvas)
	defer swapped.Close()

	// x outer, y inner — the reference's loop order. Aggregation is order-independent
	// (a sum), but keeping the order identical means a future per-tile comparison
	// needs no re-derivation.
	out := make([]tileVerdict, 0, canvasX*canvasY)
	for xStep := 0; xStep < canvasX; xStep++ {
		for yStep := 0; yStep < canvasY; yStep++ {
			x, y := windowSize*xStep, windowSize*yStep
			tile, err := imaging.ClampedCrop(swapped, x, y, x+windowSize, y+windowSize)
			if err != nil {
				return nil, err
			}
			res, err := m.Predict(tile)
			_ = tile.Close()
			if err != nil {
				return nil, err
			}
			cls, ok := res[0].(postprocess.ClassResult)
			if !ok {
				return nil, fmt.Errorf("modules: quality tile output is %T, want ClassResult", res[0])
			}
			out = append(out, tileVerdict{Label: cls.Label, Confidence: cls.Confidence})
		}
	}
	return out, nil
}
