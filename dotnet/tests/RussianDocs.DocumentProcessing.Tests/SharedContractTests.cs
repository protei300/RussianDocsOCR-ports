using System.Text.Json;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Tensors;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// Cross-language numeric contract tests against <c>base/contracts/laplacian_photometry.json</c>
/// plus adversarial format and EXIF orientation tests through <see cref="Io.DecodeRgb"/>.
/// </summary>
[TestFixture]
public class SharedContractTests
{
    private static string ResolveContractPath()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, "base", "contracts", "laplacian_photometry.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }
            dir = dir.Parent;
        }
        Assert.Fail($"Could not locate base/contracts/laplacian_photometry.json walking up from {AppContext.BaseDirectory}");
        return string.Empty;
    }

    private static Mat BuildRgbMat(int height, int width, byte[] rgbFlat)
    {
        Assert.That(rgbFlat.Length, Is.EqualTo(height * width * 3));
        return Mat.FromPixelData(height, width, MatType.CV_8UC3, rgbFlat).Clone();
    }

    private static double ComputeRawLaplacianVariance(Mat rgb)
    {
        using var gray = new Mat();
        Cv2.CvtColor(rgb, gray, ColorConversionCodes.RGB2GRAY);
        using var lap = new Mat();
        Cv2.Laplacian(gray, lap, MatType.CV_64F, ksize: 1, scale: 1.0, delta: 0.0, borderType: BorderTypes.Reflect101);
        Cv2.MeanStdDev(lap, out _, out Scalar std);
        return std.Val0 * std.Val0;
    }

    private static byte[] EncodePng(Mat mat)
    {
        bool ok = Cv2.ImEncode(".png", mat, out byte[] buf);
        Assert.That(ok, Is.True, "OpenCV PNG encoding failed");
        Assert.That(buf.Length, Is.GreaterThan(0));
        return buf;
    }

    private static byte[] EncodeJpeg(Mat bgr, int quality = 98)
    {
        Cv2.ImEncode(".jpg", bgr, out byte[] buf, new ImageEncodingParam(ImwriteFlags.JpegQuality, quality));
        Assert.That(buf.Length, Is.GreaterThan(2), "OpenCV JPEG encoding returned empty buffer");
        Assert.That(buf[0], Is.EqualTo(0xFF));
        Assert.That(buf[1], Is.EqualTo(0xD8));
        return buf;
    }

    /// <summary>
    /// Injects a minimal valid EXIF APP1 segment containing TIFF Orientation tag (0x0112)
    /// immediately after the JPEG SOI marker (FF D8).
    /// </summary>
    private static byte[] InjectExifOrientation(byte[] jpegBytes, ushort orientation)
    {
        Assert.That(jpegBytes.Length, Is.GreaterThan(2));
        Assert.That(jpegBytes[0], Is.EqualTo(0xFF));
        Assert.That(jpegBytes[1], Is.EqualTo(0xD8));

        // TIFF payload (26 bytes, little-endian "II"):
        //   0..1:   "II" (little-endian)
        //   2..3:   0x002A (TIFF magic)
        //   4..7:   0x00000008 (offset to IFD0)
        //   8..9:   0x0001 (1 directory entry)
        //   10..11: 0x0112 (Orientation tag)
        //   12..13: 0x0003 (SHORT)
        //   14..17: 0x00000001 (count = 1)
        //   18..19: orientation (SHORT value)
        //   20..21: 0x0000 (padding)
        //   22..25: 0x00000000 (next IFD offset = 0)
        // APP1 payload = "Exif\0\0" (6 bytes) + TIFF (26 bytes) = 32 bytes.
        // APP1 length field = 2 + 32 = 34 (0x0022).
        byte[] app1 =
        [
            0xFF, 0xE1, 0x00, 0x22,
            (byte)'E', (byte)'x', (byte)'i', (byte)'f', 0x00, 0x00,
            (byte)'I', (byte)'I', 0x2A, 0x00,
            0x08, 0x00, 0x00, 0x00,
            0x01, 0x00,
            0x12, 0x01, 0x03, 0x00,
            0x01, 0x00, 0x00, 0x00,
            (byte)(orientation & 0xFF), (byte)((orientation >> 8) & 0xFF), 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];

        var result = new byte[2 + app1.Length + (jpegBytes.Length - 2)];
        result[0] = jpegBytes[0];
        result[1] = jpegBytes[1];
        Buffer.BlockCopy(app1, 0, result, 2, app1.Length);
        Buffer.BlockCopy(jpegBytes, 2, result, 2 + app1.Length, jpegBytes.Length - 2);
        return result;
    }

    private static (byte R, byte G, byte B) SampleRgb(Image img, int y, int x)
    {
        Vec3b px = img.Mat.At<Vec3b>(y, x);
        return (px.Item0, px.Item1, px.Item2);
    }

    private static void AssertDominantChannel(string label, (byte R, byte G, byte B) px, string expectedColor)
    {
        switch (expectedColor)
        {
            case "red":
                Assert.That(px.R, Is.GreaterThan(180), $"{label}: expected red, got {px}");
                Assert.That(px.G, Is.LessThan(60), $"{label}: expected red, got {px}");
                Assert.That(px.B, Is.LessThan(60), $"{label}: expected red, got {px}");
                break;
            case "green":
                Assert.That(px.R, Is.LessThan(60), $"{label}: expected green, got {px}");
                Assert.That(px.G, Is.GreaterThan(180), $"{label}: expected green, got {px}");
                Assert.That(px.B, Is.LessThan(60), $"{label}: expected green, got {px}");
                break;
            case "blue":
                Assert.That(px.R, Is.LessThan(60), $"{label}: expected blue, got {px}");
                Assert.That(px.G, Is.LessThan(60), $"{label}: expected blue, got {px}");
                Assert.That(px.B, Is.GreaterThan(180), $"{label}: expected blue, got {px}");
                break;
            case "yellow":
                Assert.That(px.R, Is.GreaterThan(180), $"{label}: expected yellow, got {px}");
                Assert.That(px.G, Is.GreaterThan(180), $"{label}: expected yellow, got {px}");
                Assert.That(px.B, Is.LessThan(60), $"{label}: expected yellow, got {px}");
                break;
            default:
                Assert.Fail($"Unknown expected color: {expectedColor}");
                break;
        }
    }

    private static void AssertTensorFiniteAndValidGrid(NdArray tensor, bool[] validGrid, string label)
    {
        Assert.That(tensor.Shape, Is.EqualTo(new[] { 1, 3, QualityNet.InputSize, QualityNet.InputSize }), $"{label}: tensor shape");
        ReadOnlySpan<float> data = tensor.AsFloat32();
        Assert.That(data.Length, Is.EqualTo(3 * QualityNet.InputSize * QualityNet.InputSize), $"{label}: tensor length");
        for (int i = 0; i < data.Length; i++)
        {
            Assert.That(float.IsFinite(data[i]), Is.True, $"{label}: non-finite float at index {i}");
        }
        Assert.That(validGrid.Length, Is.EqualTo(QualityNet.GridSize * QualityNet.GridSize), $"{label}: validGrid length");
        Assert.That(validGrid.Any(v => v), Is.True, $"{label}: validGrid must be non-empty");
    }

    private static void AssertPhotometryFinite(DocumentPhotometry? photo, string label)
    {
        Assert.That(photo, Is.Not.Null, $"{label}: photometry must not be null");
        Assert.That(double.IsFinite(photo!.PhotoMedian), Is.True, $"{label}: PhotoMedian");
        Assert.That(double.IsFinite(photo.PhotoP5), Is.True, $"{label}: PhotoP5");
        Assert.That(double.IsFinite(photo.PhotoP95), Is.True, $"{label}: PhotoP95");
        Assert.That(double.IsFinite(photo.PhotoDynRange), Is.True, $"{label}: PhotoDynRange");
        Assert.That(double.IsFinite(photo.PhotoStd), Is.True, $"{label}: PhotoStd");
        Assert.That(double.IsFinite(photo.PhotoBright250Frac), Is.True, $"{label}: PhotoBright250Frac");
        Assert.That(double.IsFinite(photo.LapVarNorm1000), Is.True, $"{label}: LapVarNorm1000");
    }

    [Test]
    public void SharedLaplacianAndPhotometryContract_MatchesReferenceJson()
    {
        string contractPath = ResolveContractPath();
        Assert.That(File.Exists(contractPath), Is.True, $"Missing contract file: {contractPath}");

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(contractPath));
        JsonElement root = doc.RootElement;
        JsonElement tol = root.GetProperty("tolerances");
        double rawLapAbsTol = tol.GetProperty("raw_laplacian_var_abs").GetDouble();
        double scalarAbsTol = tol.GetProperty("photo_scalar_abs").GetDouble();
        double bright250AbsTol = tol.GetProperty("photo_bright250_abs").GetDouble();
        double lapNormRelTol = tol.GetProperty("lap_var_norm1000_rel").GetDouble();

        JsonElement cases = root.GetProperty("cases");
        Assert.That(cases.GetArrayLength(), Is.GreaterThan(0), "Contract cases array must be non-empty");

        foreach (JsonElement c in cases.EnumerateArray())
        {
            string id = c.GetProperty("id").GetString()!;
            int h = c.GetProperty("height").GetInt32();
            int w = c.GetProperty("width").GetInt32();
            byte[] rgbFlat = c.GetProperty("rgb_flat").EnumerateArray().Select(v => (byte)v.GetInt32()).ToArray();
            double expectedRawLap = c.GetProperty("expected_raw_laplacian_var").GetDouble();
            JsonElement expPhoto = c.GetProperty("expected_photometry");

            using Mat rgbMat = BuildRgbMat(h, w, rgbFlat);
            double actualRawLap = ComputeRawLaplacianVariance(rgbMat);
            Assert.That(actualRawLap, Is.EqualTo(expectedRawLap).Within(rawLapAbsTol),
                $"[{id}] raw REFLECT_101 Laplacian variance mismatch");

            using Image img = Image.Wrap(rgbMat.Clone());
            DocumentPhotometry? photo = QualityGate.ComputePhotometry(img);
            AssertPhotometryFinite(photo, id);

            double expMedian = expPhoto.GetProperty("photo_median").GetDouble();
            double expP5 = expPhoto.GetProperty("photo_p5").GetDouble();
            double expP95 = expPhoto.GetProperty("photo_p95").GetDouble();
            double expDyn = expPhoto.GetProperty("photo_dyn_range").GetDouble();
            double expStd = expPhoto.GetProperty("photo_std").GetDouble();
            double expBright250 = expPhoto.GetProperty("photo_bright250_frac").GetDouble();
            double expLapNorm = expPhoto.GetProperty("lap_var_norm1000").GetDouble();

            Assert.That(photo!.PhotoMedian, Is.EqualTo(expMedian).Within(scalarAbsTol), $"[{id}] PhotoMedian");
            Assert.That(photo.PhotoP5, Is.EqualTo(expP5).Within(scalarAbsTol), $"[{id}] PhotoP5");
            Assert.That(photo.PhotoP95, Is.EqualTo(expP95).Within(scalarAbsTol), $"[{id}] PhotoP95");
            Assert.That(photo.PhotoDynRange, Is.EqualTo(expDyn).Within(scalarAbsTol), $"[{id}] PhotoDynRange");
            Assert.That(photo.PhotoStd, Is.EqualTo(expStd).Within(scalarAbsTol), $"[{id}] PhotoStd");
            Assert.That(photo.PhotoBright250Frac, Is.EqualTo(expBright250).Within(bright250AbsTol), $"[{id}] PhotoBright250Frac");

            if (expLapNorm == 0.0)
            {
                Assert.That(photo.LapVarNorm1000, Is.EqualTo(0.0).Within(1e-6), $"[{id}] LapVarNorm1000 (zero case)");
            }
            else
            {
                double absTolForRel = Math.Abs(expLapNorm) * lapNormRelTol;
                Assert.That(photo.LapVarNorm1000, Is.EqualTo(expLapNorm).Within(absTolForRel),
                    $"[{id}] LapVarNorm1000 (rel tol {lapNormRelTol})");
            }
        }
    }

    [Test]
    public void AsymmetricRgbContract_CatchesRgbBgrSwap()
    {
        string contractPath = ResolveContractPath();
        Assert.That(File.Exists(contractPath), Is.True, $"Missing contract file: {contractPath}");

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(contractPath));
        JsonElement target = doc.RootElement.GetProperty("cases")
            .EnumerateArray()
            .FirstOrDefault(c => c.GetProperty("id").GetString() == "asymmetric_rgb_13x17");
        Assert.That(target.ValueKind, Is.EqualTo(JsonValueKind.Object), "asymmetric_rgb_13x17 case not found");

        int h = target.GetProperty("height").GetInt32();
        int w = target.GetProperty("width").GetInt32();
        byte[] rgbFlat = target.GetProperty("rgb_flat").EnumerateArray().Select(v => (byte)v.GetInt32()).ToArray();
        var bgrFlat = (byte[])rgbFlat.Clone();
        for (int i = 0; i < bgrFlat.Length; i += 3)
        {
            (bgrFlat[i], bgrFlat[i + 2]) = (bgrFlat[i + 2], bgrFlat[i]);
        }

        using Mat rgbMat = BuildRgbMat(h, w, rgbFlat);
        using Mat bgrMat = BuildRgbMat(h, w, bgrFlat);
        using Image rgbImg = Image.Wrap(rgbMat.Clone());
        using Image bgrImg = Image.Wrap(bgrMat.Clone());

        DocumentPhotometry? rgbPhoto = QualityGate.ComputePhotometry(rgbImg);
        DocumentPhotometry? bgrPhoto = QualityGate.ComputePhotometry(bgrImg);
        Assert.That(rgbPhoto, Is.Not.Null);
        Assert.That(bgrPhoto, Is.Not.Null);
        Assert.That(Math.Abs(rgbPhoto!.PhotoMedian - bgrPhoto!.PhotoMedian), Is.GreaterThan(5.0),
            $"Expected RGB vs BGR swap median delta > 5.0, got rgb={rgbPhoto.PhotoMedian}, bgr={bgrPhoto.PhotoMedian}");
    }

    [Test]
    public void AdversarialImageFormatsAndExif_HandledSafely()
    {
        // 1. Opaque 4-channel RGBA PNG (alpha=255) must match equivalent RGB PNG photometry identically.
        using var rgbBase = new Mat(64, 80, MatType.CV_8UC3);
        using var bgraOpaque = new Mat(64, 80, MatType.CV_8UC4);
        using var bgraSemi = new Mat(64, 80, MatType.CV_8UC4);
        for (int y = 0; y < 64; y++)
        {
            for (int x = 0; x < 80; x++)
            {
                byte r = (byte)((x * 3) % 256);
                byte g = (byte)((y * 4) % 256);
                byte b = (byte)(((x + y) * 2) % 256);
                rgbBase.Set(y, x, new Vec3b(b, g, r)); // BGR for ImEncode
                bgraOpaque.Set(y, x, new Vec4b(b, g, r, 255));
                bgraSemi.Set(y, x, new Vec4b(b, g, r, 128));
            }
        }

        byte[] rgbPng = EncodePng(rgbBase);
        byte[] rgbaOpaquePng = EncodePng(bgraOpaque);
        byte[] rgbaSemiPng = EncodePng(bgraSemi);

        using Image decRgb = Io.DecodeRgb(rgbPng);
        using Image decOpaque = Io.DecodeRgb(rgbaOpaquePng);
        using Image decSemi = Io.DecodeRgb(rgbaSemiPng);

        DocumentPhotometry? pRgb = QualityGate.ComputePhotometry(decRgb);
        DocumentPhotometry? pOpaque = QualityGate.ComputePhotometry(decOpaque);
        DocumentPhotometry? pSemi = QualityGate.ComputePhotometry(decSemi);
        AssertPhotometryFinite(pRgb, "rgb_png");
        AssertPhotometryFinite(pOpaque, "rgba_opaque_png");
        AssertPhotometryFinite(pSemi, "rgba_semi_png");

        Assert.That(pOpaque, Is.EqualTo(pRgb), "Opaque RGBA PNG photometry must match RGB PNG photometry exactly");

        foreach ((string label, Image img) in new[] { ("rgba_opaque_png", decOpaque), ("rgba_semi_png", decSemi) })
        {
            QualityGateResult gate = QualityGate.Evaluate(img, qualityNet: null);
            Assert.That(gate.Status, Is.AnyOf("pass", "warn", "reject"), $"{label}: gate status");
            (NdArray tensor, bool[] valid) = QualityNet.Preprocess(img);
            AssertTensorFiniteAndValidGrid(tensor, valid, label);
        }

        // 2. 1-channel Grayscale PNG, odd 13x17 PNG, tiny 12x12 PNG.
        using var grayMat = new Mat(48, 64, MatType.CV_8UC1, Scalar.All(140));
        Cv2.Rectangle(grayMat, new Rect(10, 10, 20, 20), Scalar.All(30), thickness: -1);
        using var oddMat = new Mat(13, 17, MatType.CV_8UC3, new Scalar(20, 180, 240));
        Cv2.Line(oddMat, new OpenCvSharp.Point(0, 0), new OpenCvSharp.Point(16, 12), new Scalar(250, 30, 30), thickness: 2);
        using var tinyMat = new Mat(12, 12, MatType.CV_8UC3, new Scalar(50, 120, 200));

        var formatCases = new (string Label, byte[] Bytes, int ExpectedW, int ExpectedH)[]
        {
            ("grayscale_png", EncodePng(grayMat), 64, 48),
            ("odd_13x17_png", EncodePng(oddMat), 17, 13),
            ("tiny_12x12_png", EncodePng(tinyMat), 12, 12),
        };

        foreach ((string label, byte[] bytes, int expW, int expH) in formatCases)
        {
            Assert.That(Io.TryDecodeSize(bytes, out int dw, out int dh), Is.True, $"{label}: TryDecodeSize");
            Assert.That((dw, dh), Is.EqualTo((expW, expH)), $"{label}: decoded size");

            using Image img = Io.DecodeRgb(bytes);
            Assert.That(img.Width, Is.EqualTo(expW), $"{label}: width");
            Assert.That(img.Height, Is.EqualTo(expH), $"{label}: height");

            DocumentPhotometry? photo = QualityGate.ComputePhotometry(img);
            AssertPhotometryFinite(photo, label);

            QualityGateResult gate = QualityGate.Evaluate(img, qualityNet: null);
            Assert.That(gate.Status, Is.AnyOf("pass", "warn", "reject"), $"{label}: gate status");

            (NdArray tensor, bool[] valid) = QualityNet.Preprocess(img);
            AssertTensorFiniteAndValidGrid(tensor, valid, label);
        }

        // 3. Real EXIF-tagged JPEGs (orientations 1, 3, 6, 8) with non-square asymmetric quadrants:
        //    TL = Red, TR = Green, BL = Blue, BR = Yellow (stored W=64, H=40).
        const int srcW = 64, srcH = 40;
        using var quadBgr = new Mat(srcH, srcW, MatType.CV_8UC3);
        Cv2.Rectangle(quadBgr, new Rect(0, 0, srcW / 2, srcH / 2), new Scalar(0, 0, 255), -1);            // TL: Red
        Cv2.Rectangle(quadBgr, new Rect(srcW / 2, 0, srcW / 2, srcH / 2), new Scalar(0, 255, 0), -1);     // TR: Green
        Cv2.Rectangle(quadBgr, new Rect(0, srcH / 2, srcW / 2, srcH / 2), new Scalar(255, 0, 0), -1);     // BL: Blue
        Cv2.Rectangle(quadBgr, new Rect(srcW / 2, srcH / 2, srcW / 2, srcH / 2), new Scalar(0, 255, 255), -1); // BR: Yellow
        byte[] baseJpeg = EncodeJpeg(quadBgr, quality: 98);

        var exifCases = new (ushort Orientation, int ExpW, int ExpH, string Tl, string Tr, string Bl, string Br)[]
        {
            (1, srcW, srcH, "red", "green", "blue", "yellow"),
            (3, srcW, srcH, "yellow", "blue", "green", "red"),
            (6, srcH, srcW, "blue", "red", "yellow", "green"),
            (8, srcH, srcW, "green", "yellow", "red", "blue"),
        };

        foreach ((ushort orient, int expW, int expH, string tl, string tr, string bl, string br) in exifCases)
        {
            string label = $"exif_orient_{orient}";
            byte[] exifJpeg = InjectExifOrientation(baseJpeg, orient);

            Assert.That(Io.TryDecodeSize(exifJpeg, out int dw, out int dh), Is.True, $"{label}: TryDecodeSize");
            Assert.That((dw, dh), Is.EqualTo((expW, expH)), $"{label}: EXIF-oriented dimensions");

            using Image img = Io.DecodeRgb(exifJpeg);
            Assert.That((img.Width, img.Height), Is.EqualTo((expW, expH)), $"{label}: decoded dims");

            int pad = 6;
            AssertDominantChannel($"{label} TL", SampleRgb(img, pad, pad), tl);
            AssertDominantChannel($"{label} TR", SampleRgb(img, pad, expW - 1 - pad), tr);
            AssertDominantChannel($"{label} BL", SampleRgb(img, expH - 1 - pad, pad), bl);
            AssertDominantChannel($"{label} BR", SampleRgb(img, expH - 1 - pad, expW - 1 - pad), br);

            DocumentPhotometry? photo = QualityGate.ComputePhotometry(img);
            AssertPhotometryFinite(photo, label);

            QualityGateResult gate = QualityGate.Evaluate(img, qualityNet: null);
            Assert.That(gate.Status, Is.AnyOf("pass", "warn", "reject"), $"{label}: gate status");

            (NdArray tensor, bool[] valid) = QualityNet.Preprocess(img);
            AssertTensorFiniteAndValidGrid(tensor, valid, label);
        }

        // 4. Corrupt and empty byte arrays must fail cleanly with InvalidDataException (no crash).
        var badInputs = new (string Label, byte[] Bytes)[]
        {
            ("empty", []),
            ("random_garbage", [0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]),
            ("truncated_png_header", [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]),
            ("truncated_jpeg_header", [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]),
        };

        foreach ((string label, byte[] bad) in badInputs)
        {
            Assert.That(Io.TryDecodeSize(bad, out int w, out int h), Is.False, $"{label}: TryDecodeSize should return false");
            Assert.That((w, h), Is.EqualTo((0, 0)), $"{label}: output dims should be 0,0");
            Assert.Throws<InvalidDataException>(() => Io.DecodeRgb(bad), $"{label}: DecodeRgb should throw InvalidDataException");
        }
    }
}
