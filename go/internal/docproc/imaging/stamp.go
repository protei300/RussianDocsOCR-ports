package imaging

import (
	"encoding/binary"
	"fmt"

	"gocv.io/x/gocv"
)

// BGRToGray converts a 3-channel BGR image to single-channel 8-bit greyscale.
func BGRToGray(src Image) Image {
	dst := gocv.NewMat()
	gocv.CvtColor(src.mat, &dst, gocv.ColorBGRToGray)
	return Image{mat: dst}
}

// BGRToRGB flips a 3-channel BGR image to RGB.
func BGRToRGB(src Image) Image {
	dst := gocv.NewMat()
	gocv.CvtColor(src.mat, &dst, gocv.ColorBGRToRGB)
	return Image{mat: dst}
}

// GrayToRGB expands a single-channel 8-bit greyscale image to 3-channel RGB.
func GrayToRGB(src Image) Image {
	dst := gocv.NewMat()
	gocv.CvtColor(src.mat, &dst, gocv.ColorGrayToRGB)
	return Image{mat: dst}
}

// NewBGRFromBytes wraps a row-major h x w x 3 byte buffer as a CV_8UC3 image (a copy).
func NewBGRFromBytes(data []byte, w, h int) (Image, error) {
	m, err := gocv.NewMatFromBytes(h, w, gocv.MatTypeCV8UC3, data)
	if err != nil {
		return Image{}, fmt.Errorf("imaging: NewBGRFromBytes: %w", err)
	}
	return Image{mat: m}, nil
}

// MinMaxGray returns the minimum and maximum intensity of a single-channel image.
func MinMaxGray(gray Image) (minVal, maxVal float32) {
	minV, maxV, _, _ := gocv.MinMaxLoc(gray.mat)
	return minV, maxV
}

// CountNonZero counts non-zero pixels in a single-channel binary/greyscale image.
func CountNonZero(binary Image) int {
	return gocv.CountNonZero(binary.mat)
}

// CannyHoughLinesP runs Canny edge detection followed by probabilistic Hough line detection.
// Used by registration stamp residual tilt estimation (alignment.py).
func CannyHoughLinesP(gray Image, low, high, rho, theta float32, threshold int,
	minLineLen, maxLineGap float32) []Segment {

	edges := gocv.NewMat()
	defer edges.Close()
	gocv.Canny(gray.mat, &edges, low, high)

	lines := gocv.NewMat()
	defer lines.Close()
	gocv.HoughLinesPWithParams(edges, &lines, rho, theta, threshold, minLineLen, maxLineGap)
	if lines.Empty() || lines.Rows() == 0 {
		return nil
	}

	raw := lines.ToBytes()
	n := lines.Rows()
	out := make([]Segment, 0, n)
	for i := 0; i < n && (i+1)*16 <= len(raw); i++ {
		o := i * 16
		x1 := int32(binary.LittleEndian.Uint32(raw[o : o+4]))
		y1 := int32(binary.LittleEndian.Uint32(raw[o+4 : o+8]))
		x2 := int32(binary.LittleEndian.Uint32(raw[o+8 : o+12]))
		y2 := int32(binary.LittleEndian.Uint32(raw[o+12 : o+16]))
		out = append(out, Segment{
			X1: float64(x1), Y1: float64(y1),
			X2: float64(x2), Y2: float64(y2),
		})
	}
	return out
}

// WarpAffine2x3 applies an explicit 2x3 float64 affine transform with linear interpolation.
func WarpAffine2x3(src Image, m [2][3]float64, width, height int, border BorderMode) Image {
	mat := gocv.NewMatWithSize(2, 3, gocv.MatTypeCV64F)
	defer mat.Close()
	for r := 0; r < 2; r++ {
		for c := 0; c < 3; c++ {
			mat.SetDoubleAt(r, c, m[r][c])
		}
	}
	return WarpAffine(src, mat, width, height, false, border)
}
