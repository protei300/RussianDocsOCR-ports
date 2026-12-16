using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;

namespace RussianDocs.DocumentProcessing.Registration;

/// <summary>
/// Residual stamp tilt estimation and alignment, with the inverse 3x3 homography back to input pixels.
/// Port of <c>document_processing/pipeline_modules/registration_stamps/alignment.py</c>.
/// </summary>
public static class StampAlignment
{
    public sealed record AlignedStamp(
        /// <summary>Upright BGR image. Owned by caller when <see cref="IsNewImage"/> is true.</summary>
        Image Image,
        /// <summary>3x3 output-to-input homography matrix.</summary>
        double[,] ToInput,
        /// <summary>Counterclockwise angle applied, in degrees (0.0 when no-op).</summary>
        double AngleDeg,
        /// <summary>True when <see cref="Image"/> is newly allocated and must be zeroed and disposed by caller.</summary>
        bool IsNewImage);

    private static double WeightedMedian(double[] values, double[] weights)
    {
        int[] idx = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        double total = 0.0;
        foreach (double w in weights)
        {
            total += w;
        }
        double half = total / 2.0;
        double acc = 0.0;
        foreach (int i in idx)
        {
            acc += weights[i];
            if (acc >= half)
            {
                return values[i];
            }
        }
        return values[idx[^1]];
    }

    /// <summary>
    /// OpenCV counterclockwise correction angle in degrees; 0.0 when unreliable.
    /// Accepts BGR or single-channel grayscale <see cref="Image"/>.
    /// </summary>
    public static double EstimateStampAngle(Image image)
    {
        if (image.IsEmpty)
        {
            return 0.0;
        }
        int h = image.Height;
        int w = image.Width;
        if (Math.Min(h, w) < 16)
        {
            return 0.0;
        }

        Mat? ownedGray = null;
        Mat gray;
        if (image.Channels >= 3)
        {
            ownedGray = new Mat();
            Cv2.CvtColor(image.Mat, ownedGray, ColorConversionCodes.BGR2GRAY);
            gray = ownedGray;
        }
        else
        {
            gray = image.Mat;
        }

        try
        {
            Cv2.MinMaxLoc(gray, out double minVal, out double maxVal);
            if ((int)maxVal - (int)minVal < 8)
            {
                return 0.0;
            }

            using (var edges = new Mat())
            {
                Cv2.Canny(gray, edges, 50.0, 130.0);
                LineSegmentPoint[] lines = Cv2.HoughLinesP(
                    edges,
                    1.0,
                    Math.PI / 1800.0,
                    Math.Max(30, (int)(w * 0.1)),
                    Math.Max(50, (int)(w * 0.3)),
                    12.0);

                var angles = new List<double>();
                var lengths = new List<double>();
                foreach (LineSegmentPoint seg in lines)
                {
                    double dx = seg.P2.X - seg.P1.X;
                    double dy = seg.P2.Y - seg.P1.Y;
                    double a = Math.Atan2(dy, dx) * (180.0 / Math.PI) + 90.0;
                    a = ((a % 180.0) + 180.0) % 180.0 - 90.0;
                    if (Math.Abs(a) <= 8.0)
                    {
                        angles.Add(a);
                        lengths.Add(Math.Sqrt(dx * dx + dy * dy));
                    }
                }

                if (angles.Count > 0)
                {
                    double[] aArr = angles.ToArray();
                    double[] lArr = lengths.ToArray();
                    double med = WeightedMedian(aArr, lArr);
                    var devs = new double[aArr.Length];
                    double sumLen = 0.0, supLen = 0.0, maxLen = 0.0;
                    for (int i = 0; i < aArr.Length; i++)
                    {
                        double d = Math.Abs(aArr[i] - med);
                        devs[i] = d;
                        sumLen += lArr[i];
                        if (d < 1.0)
                        {
                            supLen += lArr[i];
                        }
                        if (lArr[i] > maxLen)
                        {
                            maxLen = lArr[i];
                        }
                    }
                    double mad = WeightedMedian(devs, lArr);
                    double support = sumLen > 0.0 ? supLen / sumLen : 0.0;
                    if (mad < 0.8 && support >= 0.6 && (aArr.Length >= 2 || maxLen > 0.65 * w))
                    {
                        return Math.Abs(med) >= 0.5 ? med : 0.0;
                    }
                }
            }

            // Sparse noise and dark/blank patches do not provide a text-line profile.
            double share;
            using (var binary = new Mat())
            {
                Cv2.Threshold(gray, binary, 0.0, 255.0, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);
                share = (double)Cv2.CountNonZero(binary) / ((double)gray.Rows * gray.Cols);
            }
            if (share < 0.005 || share > 0.6)
            {
                return 0.0;
            }

            var deskewer = new DocDeskewer(
                angleRange: 6.0,
                angleSteps: 121,
                minAngle: 0.5,
                scale: 0.8,
                coarseSteps: 25);

            // DocDeskewer.FindAngle calls Io.ToGray (RGB2GRAY), which requires a 3-channel Mat.
            double fallbackAngle;
            if (image.Channels >= 3)
            {
                fallbackAngle = deskewer.FindAngle(image);
            }
            else
            {
                var rgb = new Mat();
                Cv2.CvtColor(gray, rgb, ColorConversionCodes.GRAY2RGB);
                using Image rgbImg = Image.Wrap(rgb);
                fallbackAngle = deskewer.FindAngle(rgbImg);
            }
            return Math.Abs(fallbackAngle) >= 0.5 ? fallbackAngle : 0.0;
        }
        finally
        {
            ownedGray?.Dispose();
        }
    }

    /// <summary>
    /// Rotates <paramref name="bgr"/> to remove small residual tilt, expanding the canvas so no ink is cropped.
    /// </summary>
    public static AlignedStamp AlignStamp(Image bgr)
    {
        double angle = EstimateStampAngle(bgr);
        if (angle == 0.0)
        {
            return new AlignedStamp(bgr, Identity3(), 0.0, IsNewImage: false);
        }

        int h = bgr.Height;
        int w = bgr.Width;
        using Mat rot = Cv2.GetRotationMatrix2D(
            new Point2f((float)((w - 1) / 2.0), (float)((h - 1) / 2.0)),
            angle,
            1.0);

        double m00 = rot.At<double>(0, 0);
        double m01 = rot.At<double>(0, 1);
        double m02 = rot.At<double>(0, 2);
        double m10 = rot.At<double>(1, 0);
        double m11 = rot.At<double>(1, 1);
        double m12 = rot.At<double>(1, 2);

        (double X, double Y)[] corners =
        [
            (0.0, 0.0),
            (w - 1.0, 0.0),
            (w - 1.0, h - 1.0),
            (0.0, h - 1.0),
        ];

        double minX = double.PositiveInfinity, minY = double.PositiveInfinity;
        double maxX = double.NegativeInfinity, maxY = double.NegativeInfinity;
        foreach ((double cx, double cy) in corners)
        {
            double px = m00 * cx + m01 * cy + m02;
            double py = m10 * cx + m11 * cy + m12;
            if (px < minX) minX = px;
            if (py < minY) minY = py;
            if (px > maxX) maxX = px;
            if (py > maxY) maxY = py;
        }

        double loX = Math.Floor(minX) - 2.0;
        double loY = Math.Floor(minY) - 2.0;
        double hiX = Math.Ceiling(maxX) + 2.0;
        double hiY = Math.Ceiling(maxY) + 2.0;

        double adj02 = m02 - loX;
        double adj12 = m12 - loY;
        rot.Set(0, 2, adj02);
        rot.Set(1, 2, adj12);

        int outW = Math.Max(1, (int)(hiX - loX + 1.0));
        int outH = Math.Max(1, (int)(hiY - loY + 1.0));
        var dst = new Mat();
        Cv2.WarpAffine(
            bgr.Mat,
            dst,
            rot,
            new Size(outW, outH),
            InterpolationFlags.Linear,
            BorderTypes.Replicate,
            Scalar.All(0));

        double[,] inv = InvertAffine3x3(m00, m01, adj02, m10, m11, adj12);
        return new AlignedStamp(Image.Wrap(dst), inv, angle, IsNewImage: true);
    }

    internal static double[,] Identity3() => new double[,]
    {
        { 1.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0 },
        { 0.0, 0.0, 1.0 },
    };

    private static double[,] InvertAffine3x3(
        double a, double b, double tx,
        double c, double d, double ty)
    {
        double det = a * d - b * c;
        if (Math.Abs(det) < 1e-12)
        {
            return Identity3();
        }
        double ia = d / det;
        double ib = -b / det;
        double ic = -c / det;
        double id = a / det;
        double itx = -(ia * tx + ib * ty);
        double ity = -(ic * tx + id * ty);
        return new double[,]
        {
            { ia, ib, itx },
            { ic, id, ity },
            { 0.0, 0.0, 1.0 },
        };
    }
}
