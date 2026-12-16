// Package registration ports the 7-class registration stamp reader (StampFields + OCR/stamp_v4 +
// RegistrationStamps) from service/ml/registration/ and document_processing/pipeline_modules/registration_stamps/alignment.py.
package registration

import (
	"math"
	"sort"

	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/imaging"
	"github.com/protei300/RussianDocsOCR/ports/go/internal/docproc/modules"
)

// AlignedStamp holds an upright BGR stamp crop and the 3x3 inverse homography back to input pixels.
type AlignedStamp struct {
	// Image is owned by the caller when IsNewImage is true (release with ZeroAndClose).
	Image      imaging.Image
	ToInput    [3][3]float64
	AngleDeg   float64
	IsNewImage bool
}

func weightedMedian(values, weights []float64) float64 {
	idx := make([]int, len(values))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool {
		return values[idx[i]] < values[idx[j]]
	})
	var total float64
	for _, w := range weights {
		total += w
	}
	half := total / 2.0
	var acc float64
	for _, i := range idx {
		acc += weights[i]
		if acc >= half {
			return values[i]
		}
	}
	return values[idx[len(idx)-1]]
}

// EstimateStampAngle estimates the OpenCV counterclockwise correction angle in degrees,
// returning 0.0 when the estimate is unreliable. Accepts BGR or single-channel greyscale images.
func EstimateStampAngle(img imaging.Image) float64 {
	if img.Empty() {
		return 0
	}
	h, w := img.Height(), img.Width()
	if min(h, w) < 16 {
		return 0
	}

	var gray imaging.Image
	if img.Channels() >= 3 {
		gray = imaging.BGRToGray(img)
		defer gray.Close()
	} else {
		gray = img
	}

	minV, maxV := imaging.MinMaxGray(gray)
	if int(maxV)-int(minV) < 8 {
		return 0
	}

	segs := imaging.CannyHoughLinesP(
		gray,
		50, 130,
		1, float32(math.Pi/1800.0),
		max(30, int(float64(w)*0.1)),
		float32(max(50, int(float64(w)*0.3))),
		12,
	)

	var angles, lengths []float64
	for _, s := range segs {
		angle := math.Atan2(s.Y2-s.Y1, s.X2-s.X1)*(180.0/math.Pi) + 90.0
		angle = math.Mod(math.Mod(angle, 180.0)+180.0, 180.0) - 90.0
		if math.Abs(angle) <= 8.0 {
			angles = append(angles, angle)
			lengths = append(lengths, math.Hypot(s.X2-s.X1, s.Y2-s.Y1))
		}
	}

	if len(angles) > 0 {
		angle := weightedMedian(angles, lengths)
		devs := make([]float64, len(angles))
		var sumLen, supLen, maxLen float64
		for i, a := range angles {
			d := math.Abs(a - angle)
			devs[i] = d
			sumLen += lengths[i]
			if d < 1.0 {
				supLen += lengths[i]
			}
			if lengths[i] > maxLen {
				maxLen = lengths[i]
			}
		}
		mad := weightedMedian(devs, lengths)
		support := 0.0
		if sumLen > 0 {
			support = supLen / sumLen
		}
		if mad < 0.8 && support >= 0.6 && (len(angles) >= 2 || maxLen > 0.65*float64(w)) {
			if math.Abs(angle) >= 0.5 {
				return angle
			}
			return 0
		}
	}

	// Sparse noise and dark/blank patches do not provide a text-line profile.
	binary, _ := imaging.ThresholdOtsu(gray, true)
	defer binary.Close()
	share := float64(imaging.CountNonZero(binary)) / float64(gray.Height()*gray.Width())
	if share < 0.005 || share > 0.6 {
		return 0
	}

	deskewer := modules.NewDocDeskewer(6.0, 121, 0.5, 0.8, 25)
	var angle float64
	var err error
	if img.Channels() >= 3 {
		// DocDeskewer.FindAngle calls imaging.ToGray (COLOR_RGB2GRAY), which requires 3 channels.
		angle, err = deskewer.FindAngle(img)
	} else {
		rgb := imaging.GrayToRGB(gray)
		defer rgb.Close()
		angle, err = deskewer.FindAngle(rgb)
	}
	if err != nil {
		return 0
	}
	if math.Abs(angle) >= 0.5 {
		return angle
	}
	return 0
}

// AlignStamp rotates a BGR stamp crop to remove small residual tilt, expanding the canvas so no ink is cropped.
func AlignStamp(bgr imaging.Image) AlignedStamp {
	angle := EstimateStampAngle(bgr)
	if angle == 0 {
		return AlignedStamp{
			Image:      bgr,
			ToInput:    imaging.Identity3(),
			AngleDeg:   0,
			IsNewImage: false,
		}
	}

	h, w := bgr.Height(), bgr.Width()
	m := imaging.RotationMatrixValues(float64(w-1)/2.0, float64(h-1)/2.0, angle)
	corners := [4]imaging.Point{
		{X: 0, Y: 0},
		{X: float64(w - 1), Y: 0},
		{X: float64(w - 1), Y: float64(h - 1)},
		{X: 0, Y: float64(h - 1)},
	}
	minX, minY := math.Inf(1), math.Inf(1)
	maxX, maxY := math.Inf(-1), math.Inf(-1)
	for _, c := range corners {
		px := m[0][0]*c.X + m[0][1]*c.Y + m[0][2]
		py := m[1][0]*c.X + m[1][1]*c.Y + m[1][2]
		if px < minX {
			minX = px
		}
		if py < minY {
			minY = py
		}
		if px > maxX {
			maxX = px
		}
		if py > maxY {
			maxY = py
		}
	}

	loX := math.Floor(minX) - 2.0
	loY := math.Floor(minY) - 2.0
	hiX := math.Ceil(maxX) + 2.0
	hiY := math.Ceil(maxY) + 2.0

	m[0][2] -= loX
	m[1][2] -= loY

	outW := max(1, int(hiX-loX+1.0))
	outH := max(1, int(hiY-loY+1.0))
	dst := imaging.WarpAffine2x3(bgr, m, outW, outH, imaging.BorderReplicate)
	inv, ok := imaging.InvertH([3][3]float64{m[0], m[1], {0, 0, 1}})
	if !ok {
		inv = imaging.Identity3()
	}
	return AlignedStamp{
		Image:      dst,
		ToInput:    inv,
		AngleDeg:   angle,
		IsNewImage: true,
	}
}
