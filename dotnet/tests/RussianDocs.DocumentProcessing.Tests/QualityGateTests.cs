using System.Text.Json;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Maps;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Postprocess;
using RussianDocs.DocumentProcessing.Tensors;
using Point = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Tests;

[TestFixture]
public class QualityGateTests
{
    private const string DefaultModelPath =
        @"C:\Projects\RussianDocs\document_processing\models\QualityNet\ONNX\model.onnx";

    private static Image MakeSharpDoc(int w = 800, int h = 600, byte bg = 200, byte fg = 30)
    {
        var mat = new Mat(h, w, MatType.CV_8UC3, new Scalar(bg, bg, bg));
        // Dense sharp black/white stripes + text-like rectangles so gradient energy & contrast are high.
        for (int y = 40; y < h - 40; y += 24)
        {
            for (int x = 40; x < w - 40; x += 18)
            {
                if (((x / 18) + (y / 24)) % 2 == 0)
                {
                    Cv2.Rectangle(mat, new Rect(x, y, 10, 12), new Scalar(fg, fg, fg), thickness: -1);
                }
            }
        }
        return Image.Wrap(mat);
    }

    private static Image MakeSolidDoc(int w, int h, byte value) =>
        Image.Wrap(new Mat(h, w, MatType.CV_8UC3, new Scalar(value, value, value)));

    private static QualityNetResult CleanQn() =>
        new(Valid: true, BlurRisk: 0.05, GlareRisk: 0.05, BlurP50: 0.04, BlurP90: 0.08,
            GlareMax: 0.12, GlareP95: 0.09, InfoCells: 200);

    // ---- QualityNet preprocessing & summarization -------------------------------------------------

    [Test]
    public void QualityNetOpenOrNullReturnsNullWhenMissing()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), "rdocs_qn_missing_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        try
        {
            Assert.That(QualityNet.OpenOrNull(tempRoot, new Dictionary<string, string>(), Device.Cpu, 1), Is.Null);
            var paths = new Dictionary<string, string> { ["QualityNet"] = Path.Combine("models", "QualityNet") };
            Assert.That(QualityNet.OpenOrNull(tempRoot, paths, Device.Cpu, 1), Is.Null);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Test]
    public void PreprocessDoesNotUpscaleSmallImageAndTopLeftPads()
    {
        // 300x200 filled with 255 -> top-left [0:200, 0:300] == 1.0, rest == 0.0
        using Image small = MakeSolidDoc(300, 200, 255);
        (NdArray tensor, bool[] valid) = QualityNet.Preprocess(small);

        Assert.That(tensor.Shape, Is.EqualTo(new[] { 1, 3, 512, 512 }));
        ReadOnlySpan<float> data = tensor.AsFloat32();
        const int plane = 512 * 512;

        // Inside image
        Assert.That(data[0], Is.EqualTo(1f));
        Assert.That(data[199 * 512 + 299], Is.EqualTo(1f));
        Assert.That(data[plane + 100 * 512 + 150], Is.EqualTo(1f));
        Assert.That(data[2 * plane + 199 * 512 + 299], Is.EqualTo(1f));
        // Outside image (zero-padded)
        Assert.That(data[200 * 512 + 0], Is.EqualTo(0f));
        Assert.That(data[0 * 512 + 300], Is.EqualTo(0f));

        int expectedVh = Math.Clamp((200 + 8) / 16, 1, 32); // 13
        int expectedVw = Math.Clamp((300 + 8) / 16, 1, 32); // 19
        Assert.That(valid.Count(v => v), Is.EqualTo(expectedVh * expectedVw));
        Assert.That(valid[(expectedVh - 1) * 32 + (expectedVw - 1)], Is.True);
        Assert.That(valid[expectedVh * 32], Is.False);
        Assert.That(valid[expectedVw], Is.False);
    }

    [Test]
    public void PreprocessDownscalesLargeImagePreservingAspectRatio()
    {
        using Image large = MakeSolidDoc(1024, 512, 128);
        (NdArray tensor, bool[] valid) = QualityNet.Preprocess(large);

        Assert.That(tensor.Shape, Is.EqualTo(new[] { 1, 3, 512, 512 }));
        ReadOnlySpan<float> data = tensor.AsFloat32();
        // Should resize to 512x256
        Assert.That(data[255 * 512 + 511], Is.EqualTo(128f / 255f).Within(1e-5));
        Assert.That(data[256 * 512 + 0], Is.EqualTo(0f));
        Assert.That(valid.Count(v => v), Is.EqualTo(16 * 32));
    }

    [Test]
    public void PreprocessSupportsGrayscaleAndRgba()
    {
        using var gray = Image.Wrap(new Mat(100, 120, MatType.CV_8UC1, Scalar.All(200)));
        using var rgba = Image.Wrap(new Mat(100, 120, MatType.CV_8UC4, new Scalar(50, 100, 150, 255)));

        (NdArray tg, bool[] vg) = QualityNet.Preprocess(gray);
        (NdArray ta, bool[] va) = QualityNet.Preprocess(rgba);

        const int plane = 512 * 512;
        Assert.That(tg.AsFloat32()[0], Is.EqualTo(200f / 255f).Within(1e-5));
        Assert.That(tg.AsFloat32()[plane], Is.EqualTo(200f / 255f).Within(1e-5));
        Assert.That(tg.AsFloat32()[2 * plane], Is.EqualTo(200f / 255f).Within(1e-5));
        Assert.That(vg.Count(v => v), Is.EqualTo(6 * 8));

        Assert.That(ta.AsFloat32()[0], Is.EqualTo(50f / 255f).Within(1e-5));
        Assert.That(ta.AsFloat32()[plane], Is.EqualTo(100f / 255f).Within(1e-5));
        Assert.That(ta.AsFloat32()[2 * plane], Is.EqualTo(150f / 255f).Within(1e-5));
        Assert.That(va.Count(v => v), Is.EqualTo(6 * 8));
    }

    [Test]
    public void SummarizeFiltersInfoCellsAndFallsBackWhenTooFew()
    {
        const int cells = 32 * 32;
        var spatial = new float[3 * cells];
        var valid = new bool[cells];

        // Mark 10 valid cells; 5 have info >= 0.18 with blur [0.1, 0.2, 0.3, 0.4, 0.5] and glare [0.0..0.8].
        for (int i = 0; i < 10; i++)
        {
            valid[i] = true;
            spatial[i] = i < 5 ? 0.5f : 0.05f;
            spatial[cells + i] = i < 5 ? (i + 1) * 0.1f : 0.99f;
            spatial[2 * cells + i] = i < 5 ? i * 0.2f : 0.99f;
        }
        var global = NdArray.FromFloat32([0.42f, 0.63f], 1, 2);

        QualityNetResult res = QualityNet.Summarize(NdArray.FromFloat32(spatial, 1, 3, 32, 32), global, valid);
        Assert.That(res.Valid, Is.True);
        Assert.That(res.InfoCells, Is.EqualTo(5));
        Assert.That(res.BlurRisk, Is.EqualTo(0.42));
        Assert.That(res.GlareRisk, Is.EqualTo(0.63));
        Assert.That(res.BlurP50, Is.EqualTo(0.3));
        Assert.That(res.BlurP90, Is.EqualTo(0.46)); // linear interp: 0.4 + 0.6*(0.5-0.4)
        Assert.That(res.GlareMax, Is.EqualTo(0.8));
        Assert.That(res.GlareP95, Is.EqualTo(0.76)); // 0.6 + 0.8*(0.8-0.6)
        Assert.That(res.GlareMap, Is.Not.Null);
        Assert.That(res.GlareMap!.Length, Is.EqualTo(QualityNet.GridSize * QualityNet.GridSize));
        Assert.That(res.GlareMap[4], Is.EqualTo(0.8f).Within(1e-6f));
        string json = JsonSerializer.Serialize(res);
        Assert.That(json, Does.Not.Contain("GlareMap"));
        Assert.That(json, Does.Not.Contain("glare_map"));

        // With only 3 informative cells (< 4), fall back to all 10 valid cells.
        spatial[3] = 0.05f;
        spatial[4] = 0.05f;
        QualityNetResult fallback = QualityNet.Summarize(NdArray.FromFloat32(spatial, 1, 3, 32, 32), global, valid);
        Assert.That(fallback.InfoCells, Is.EqualTo(10));
        Assert.That(fallback.GlareMax, Is.EqualTo(0.99));
    }

    // ---- QualityGate mode normalization & RunOptions default --------------------------------------

    [Test]
    public void ModeNormalizationAndDefault()
    {
        Assert.That(QualityGate.NormalizeMode(null), Is.EqualTo("warn"));
        Assert.That(QualityGate.NormalizeMode(" WARN "), Is.EqualTo("warn"));
        Assert.That(QualityGate.NormalizeMode("Reject"), Is.EqualTo("reject"));
        Assert.That(QualityGate.NormalizeMode("off"), Is.EqualTo("off"));
        Assert.Throws<ArgumentException>(() => QualityGate.NormalizeMode("strict"));
        Assert.That(new RunOptions().QualityGateMode, Is.EqualTo("warn"));
    }

    // ---- Geometry rules ---------------------------------------------------------------------------

    [Test]
    public void DocTooSmallRules()
    {
        using Image doc = MakeSharpDoc();

        var rejMin = QualityGate.Evaluate(doc, documentBox: [0, 0, 240, 600], qualityNet: CleanQn());
        Assert.That(rejMin.Status, Is.EqualTo("reject"));
        Assert.That(rejMin.Reasons.Any(r => r.Code == "doc_too_small" && r.Severity == "reject"), Is.True);

        var rejMax = QualityGate.Evaluate(doc, documentBox: [0, 0, 260, 340], qualityNet: CleanQn());
        Assert.That(rejMax.Status, Is.EqualTo("reject"));
        Assert.That(rejMax.Reasons.Any(r => r.Code == "doc_too_small" && r.Severity == "reject" && r.Threshold == 350), Is.True);

        var warnMin = QualityGate.Evaluate(doc, documentBox: [0, 0, 360, 600], qualityNet: CleanQn());
        Assert.That(warnMin.Status, Is.EqualTo("warn"));
        Assert.That(warnMin.Reasons.Any(r => r.Code == "doc_too_small" && r.Severity == "warn" && r.Threshold == 380), Is.True);

        var warnMax = QualityGate.Evaluate(doc, documentBox: [0, 0, 400, 520], qualityNet: CleanQn());
        Assert.That(warnMax.Status, Is.EqualTo("warn"));
        Assert.That(warnMax.Reasons.Any(r => r.Code == "doc_too_small" && r.Severity == "warn" && r.Threshold == 550), Is.True);

        var pass = QualityGate.Evaluate(doc, documentBox: [0, 0, 800, 600], qualityNet: CleanQn());
        Assert.That(pass.Status, Is.EqualTo("pass"));
        Assert.That(pass.Reasons, Is.Empty);
    }

    [Test]
    public void PerspectiveIsWarnOnlyAndClippedIsInfoOnly()
    {
        using Image doc = MakeSharpDoc();

        // Trapezoid with strong angle deviation (>15 deg) and opposite edge ratio >1.35.
        Point[] trap = [new(100, 100), new(700, 100), new(900, 600), new(0, 600)];
        var persp = QualityGate.Evaluate(
            doc, frameShape: (1000, 1000), segm: [trap],
            preBordersGeom: new ChainMap(), qualityNet: CleanQn(), mode: "reject");
        Assert.That(persp.Status, Is.EqualTo("warn"));
        Assert.That(persp.Stopped, Is.False);
        Assert.That(persp.Reasons.Any(r => r.Code == "extreme_perspective" && r.Severity == "warn"), Is.True);

        // Tight-cropped rectangle touching 2 frame edges -> doc_clipped info only, status stays "pass".
        Point[] clipped = [new(0, 0), new(800, 0), new(800, 600), new(0, 600)];
        var clipRes = QualityGate.Evaluate(
            doc, frameShape: (800, 800), segm: [clipped],
            preBordersGeom: new ChainMap(), qualityNet: CleanQn(), mode: "reject");
        Assert.That(clipRes.Status, Is.EqualTo("pass"));
        Assert.That(clipRes.Stopped, Is.False);
        Assert.That(clipRes.Metrics.QuadClippedEdges, Is.EqualTo(3));
        Assert.That(clipRes.Reasons.Single().Code, Is.EqualTo("doc_clipped"));
        Assert.That(clipRes.Reasons.Single().Severity, Is.EqualTo("info"));
    }

    [Test]
    public void PreBordersGeomMapsQuadBackToOriginalFrame()
    {
        using Image doc = MakeSharpDoc();
        // Scaled down by 0.5 in pre-borders space -> orig box is 2x larger (800x600).
        Point[] rotQuad = [new(0, 0), new(400, 0), new(400, 300), new(0, 300)];
        var res = QualityGate.Evaluate(
            doc, frameShape: (1000, 1000), segm: [rotQuad],
            preBordersGeom: new ScaleMap(0.5, 0.5), qualityNet: CleanQn());
        Assert.That(res.Metrics.DocMinSide, Is.EqualTo(600));
        Assert.That(res.Metrics.DocMaxSide, Is.EqualTo(800));
    }

    // ---- Photometry & confidence rules ------------------------------------------------------------

    [Test]
    public void TooDarkTooBrightAndLowContrastRules()
    {
        using Image dark = MakeSolidDoc(600, 600, 20);
        var darkRes = QualityGate.Evaluate(dark, qualityNet: CleanQn());
        Assert.That(darkRes.Reasons.Any(r => r.Code == "too_dark" && r.Severity == "reject"), Is.True);
        Assert.That(darkRes.Reasons.Any(r => r.Code == "low_contrast" && r.Severity == "reject"), Is.True);

        // Washed-out bright image (all ~253): triggers too_bright reject AND low_contrast reject.
        using Image washedOut = MakeSolidDoc(600, 600, 253);
        var brightRes = QualityGate.Evaluate(washedOut, qualityNet: CleanQn());
        Assert.That(brightRes.Reasons.Any(r => r.Code == "too_bright" && r.Severity == "reject"), Is.True);

        // White-paper scan with dark ink (>75% pixels at 255, but high dynamic range from ink < 40).
        using var scanMat = new Mat(600, 600, MatType.CV_8UC3, new Scalar(255, 255, 255));
        Cv2.Rectangle(scanMat, new Rect(100, 100, 120, 400), new Scalar(20, 20, 20), thickness: -1);
        using var whiteScan = Image.Wrap(scanMat);
        var scanRes = QualityGate.Evaluate(whiteScan, qualityNet: CleanQn());
        Assert.That(scanRes.Metrics.PhotoBright250Frac, Is.GreaterThan(0.75));
        Assert.That(scanRes.Metrics.PhotoDynRange, Is.GreaterThan(200));
        Assert.That(scanRes.Reasons.Any(r => r.Code == "too_bright"), Is.False);
    }

    [Test]
    public void LowDocConfRules()
    {
        using Image doc = MakeSharpDoc();

        var rej = QualityGate.Evaluate(doc, docConf: 0.30, qualityNet: CleanQn());
        Assert.That(rej.Status, Is.EqualTo("reject"));
        Assert.That(rej.Reasons.Single(r => r.Code == "low_doc_conf").Severity, Is.EqualTo("reject"));

        var warn = QualityGate.Evaluate(doc, docConf: 0.60, qualityNet: CleanQn());
        Assert.That(warn.Status, Is.EqualTo("warn"));
        Assert.That(warn.Reasons.Single(r => r.Code == "low_doc_conf").Severity, Is.EqualTo("warn"));

        var pass = QualityGate.Evaluate(doc, docConf: 0.90, qualityNet: CleanQn());
        Assert.That(pass.Status, Is.EqualTo("pass"));
    }

    // ---- QualityNet primary blur/glare rules & modes ----------------------------------------------

    [Test]
    public void QualityNetPrimaryBlurAndGlareThresholds()
    {
        using Image doc = MakeSharpDoc();

        var blurRej = CleanQn() with { BlurRisk = 0.58 };
        var rRej = QualityGate.Evaluate(doc, qualityNet: blurRej, mode: "reject");
        Assert.That(rRej.Metrics.BlurSource, Is.EqualTo("quality_net"));
        Assert.That(rRej.Metrics.QReblurMedian, Is.Null);
        Assert.That(rRej.Status, Is.EqualTo("reject"));
        Assert.That(rRej.Stopped, Is.True);
        Assert.That(rRej.Reasons.Any(r => r.Code == "blur" && r.Severity == "reject"), Is.True);

        // Warn mode never stops even on reject status.
        var rWarnMode = QualityGate.Evaluate(doc, qualityNet: blurRej, mode: "warn");
        Assert.That(rWarnMode.Status, Is.EqualTo("reject"));
        Assert.That(rWarnMode.Stopped, Is.False);

        var blurWarn = CleanQn() with { BlurRisk = 0.22 };
        Assert.That(QualityGate.Evaluate(doc, qualityNet: blurWarn).Reasons.Single().Severity, Is.EqualTo("warn"));

        var blurP90Warn = CleanQn() with { BlurRisk = 0.10, BlurP90 = 0.32 };
        Assert.That(QualityGate.Evaluate(doc, qualityNet: blurP90Warn).Reasons.Single().Code, Is.EqualTo("blur"));

        var glareRisk = CleanQn() with { GlareRisk = 0.72 };
        var gRes = QualityGate.Evaluate(doc, qualityNet: glareRisk, mode: "reject");
        Assert.That(gRes.Status, Is.EqualTo("warn"));
        Assert.That(gRes.Stopped, Is.False);
        Assert.That(gRes.Reasons.Single().Code, Is.EqualTo("glare"));

        var glareMax = CleanQn() with { GlareRisk = 0.10, GlareMax = 0.82 };
        Assert.That(QualityGate.Evaluate(doc, qualityNet: glareMax).Reasons.Single().Code, Is.EqualTo("glare"));
    }

    // ---- Physics fallback -------------------------------------------------------------------------

    [Test]
    public void PhysicsFallbackDetectsBlurAndProtectsWhitePaperGlare()
    {
        using Image sharp = MakeSharpDoc();
        var sharpRes = QualityGate.Evaluate(sharp, qualityNet: null);
        Assert.That(sharpRes.Metrics.BlurSource, Is.EqualTo("physics"));
        Assert.That(sharpRes.Metrics.QnBlurRisk, Is.Null);
        Assert.That(sharpRes.Metrics.SupportCells, Is.GreaterThan(0));
        Assert.That(sharpRes.Reasons.Any(r => r.Code == "blur"), Is.False);

        using var blurredMat = new Mat();
        Cv2.GaussianBlur(sharp.Mat, blurredMat, new Size(21, 21), sigmaX: 6.0);
        using var blurred = Image.Wrap(blurredMat);
        var blurRes = QualityGate.Evaluate(blurred, qualityNet: QualityNetResult.Invalid);
        Assert.That(blurRes.Metrics.BlurSource, Is.EqualTo("physics"));
        Assert.That(blurRes.Reasons.Any(r => r.Code == "blur"), Is.True);

        // Non-white-paper doc with a bright clipped glare patch triggers warn glare.
        using Image darkish = MakeSharpDoc(800, 600, bg: 120, fg: 30);
        Cv2.Rectangle(darkish.Mat, new Rect(50, 50, 260, 260), new Scalar(255, 255, 255), thickness: -1);
        var glareRes = QualityGate.Evaluate(darkish, qualityNet: null);
        Assert.That(glareRes.Reasons.Any(r => r.Code == "glare" && r.Severity == "warn"), Is.True);

        // Payload round-trip contains expected snake_case keys.
        var payload = glareRes.ToPayload();
        Assert.That(payload.ContainsKey("status"), Is.True);
        Assert.That(payload.ContainsKey("mode"), Is.True);
        Assert.That(payload.ContainsKey("stopped"), Is.True);
        Assert.That(payload.ContainsKey("reasons"), Is.True);
        Assert.That(payload.ContainsKey("metrics"), Is.True);
    }

    // ---- Field-aware localized glare check --------------------------------------------------------

    private static Box FieldBox(double x1, double y1, double x2, double y2, string label) =>
        new() { X1 = x1, Y1 = y1, X2 = x2, Y2 = y2, Conf = 0.9, Cls = 0, Label = label };

    [Test]
    public void ApplyFieldGlareCheckDetectsLocalizedClipOnTextField()
    {
        using Image doc = MakeSharpDoc(800, 600, bg: 160, fg: 30);
        // Small bright clipped spot (>= 248) covering >25% of Last_name_ru box.
        Cv2.Rectangle(doc.Mat, new Rect(100, 100, 80, 40), new Scalar(255, 255, 255), thickness: -1);

        QualityGateResult initial = QualityGate.Evaluate(doc, qualityNet: CleanQn());
        Assert.That(initial.Status, Is.EqualTo("pass"));
        Assert.That(initial.Metrics.PhotoMedian, Is.LessThan(215.0));

        Box[] boxes = [FieldBox(100, 100, 200, 140, "Last_name_ru")];
        QualityGateResult? updated = QualityGate.ApplyFieldGlareCheck(initial, doc, boxes);

        Assert.That(updated, Is.Not.Null);
        Assert.That(updated!.Status, Is.EqualTo("warn"));
        Assert.That(updated.Metrics.GlaredFields, Is.EqualTo(new[] { "Last_name_ru" }));
        Assert.That(updated.Metrics.FieldClip248Max, Is.EqualTo(0.8).Within(0.01));
        Assert.That(updated.Metrics.FieldGlareMax, Is.Null);
        QualityGateReason reason = updated.Reasons.Single(r => r.Code == "glare");
        Assert.That(reason.Severity, Is.EqualTo("warn"));
        Assert.That(reason.Threshold, Is.EqualTo(0.25));

        Dictionary<string, object?> payloadMetrics = updated.ToPayload()["metrics"] as Dictionary<string, object?> ?? [];
        Assert.That(payloadMetrics["glared_fields"], Is.EqualTo(new[] { "Last_name_ru" }));
        Assert.That(payloadMetrics["field_clip248_max"], Is.EqualTo(0.8).Within(0.01));
    }

    [Test]
    public void ApplyFieldGlareCheckSkipsNonTextFields()
    {
        using Image doc = MakeSharpDoc(800, 600, bg: 160, fg: 30);
        // Harmless saturated spot strictly inside non-text fields.
        Cv2.Rectangle(doc.Mat, new Rect(100, 100, 100, 100), new Scalar(255, 255, 255), thickness: -1);

        QualityGateResult initial = QualityGate.Evaluate(doc, qualityNet: CleanQn());
        Assert.That(initial.Status, Is.EqualTo("pass"));

        Box[] boxes =
        [
            FieldBox(100, 100, 200, 200, "Face"),
            FieldBox(100, 100, 200, 200, "Signature"),
            FieldBox(100, 100, 200, 200, "Stamp"),
            FieldBox(100, 100, 200, 200, "CoatOfArms"),
        ];
        var gmap = new float[32 * 32];
        Array.Fill(gmap, 0.9f);

        QualityGateResult? updated = QualityGate.ApplyFieldGlareCheck(initial, doc, boxes, gmap);

        Assert.That(updated, Is.Not.Null);
        Assert.That(updated!.Status, Is.EqualTo("pass"));
        Assert.That(updated.Reasons, Is.Empty);
        Assert.That(updated.Metrics.GlaredFields, Is.Empty);
        Assert.That(updated.Metrics.FieldClip248Max, Is.EqualTo(0.0));
        Assert.That(updated.Metrics.FieldGlareMax, Is.EqualTo(0.0));
    }

    [Test]
    public void ApplyFieldGlareCheckProtectsWhitePaperScan()
    {
        using Image doc = MakeSharpDoc(800, 600, bg: 248, fg: 30);

        QualityGateResult initial = QualityGate.Evaluate(doc, qualityNet: CleanQn());
        Assert.That(initial.Metrics.PhotoMedian, Is.GreaterThanOrEqualTo(215.0));
        Assert.That(initial.Status, Is.EqualTo("pass"));

        Box[] boxes = [FieldBox(100, 100, 260, 160, "Last_name_ru")];
        QualityGateResult? updated = QualityGate.ApplyFieldGlareCheck(initial, doc, boxes);

        Assert.That(updated, Is.Not.Null);
        Assert.That(updated!.Status, Is.EqualTo("pass"));
        Assert.That(updated.Reasons.Any(r => r.Code == "glare"), Is.False);
        Assert.That(updated.Metrics.FieldClip248Max, Is.Null);
        Assert.That(updated.Metrics.GlaredFields, Is.Empty);
    }

    [Test]
    public void ApplyFieldGlareCheckDetectsSoftGlareViaGlareMap()
    {
        // Image has max(h, w) = 1024 -> scale = 512 / 1024 = 0.5, so cell = 32 px in image space.
        using Image doc = MakeSharpDoc(1024, 512, bg: 180, fg: 30);
        QualityGateResult initial = QualityGate.Evaluate(doc, qualityNet: CleanQn());
        Assert.That(initial.Status, Is.EqualTo("pass"));

        var gmap = new float[32 * 32];
        // Cell (gy=4, gx=6) corresponds to x in [192, 224), y in [128, 160).
        gmap[4 * 32 + 6] = 0.55f;

        Box[] boxes =
        [
            FieldBox(0, 0, 100, 60, "First_name_ru"),
            FieldBox(192, 128, 224, 160, "Last_name_ru"),
            FieldBox(192, 128, 224, 160, "Last_name_ru"), // duplicate label deduplicated
        ];
        QualityGateResult? updated = QualityGate.ApplyFieldGlareCheck(initial, doc, boxes, gmap);

        Assert.That(updated, Is.Not.Null);
        Assert.That(updated!.Status, Is.EqualTo("warn"));
        Assert.That(updated.Metrics.FieldGlareMax, Is.EqualTo(0.55));
        Assert.That(updated.Metrics.GlaredFields, Is.EqualTo(new[] { "Last_name_ru" }));
        QualityGateReason reason = updated.Reasons.Single(r => r.Code == "glare");
        Assert.That(reason.Severity, Is.EqualTo("warn"));
        Assert.That(reason.Value, Is.EqualTo(0.55));
        Assert.That(reason.Threshold, Is.EqualTo(0.48));

        // Re-running with an existing glare reason does not duplicate it.
        QualityGateResult? again = QualityGate.ApplyFieldGlareCheck(updated, doc, boxes, gmap);
        Assert.That(again!.Reasons.Count(r => r.Code == "glare"), Is.EqualTo(1));
    }

    [Test]
    public void ApplyFieldGlareCheckCatchesFieldErasingGlareAndSpecularHotspot()
    {
        // Real phone bug: intense HDR-compressed glare (240, not 255) wipes Last_name_ru so
        // TextFieldsDetector drops the box completely.
        using Image baseDoc = MakeSharpDoc(1000, 700, bg: 175, fg: 30);
        Box faceBox = FieldBox(40, 120, 240, 380, "Face");
        Box[] otherFields =
        [
            faceBox,
            FieldBox(420, 330, 640, 375, "First_name_ru"),
            FieldBox(420, 410, 620, 450, "Birth_date"),
            FieldBox(860, 140, 910, 460, "Licence_number"),
        ];
        Box[] allFields = [.. otherFields, FieldBox(420, 260, 660, 310, "Last_name_ru")];
        var lowGmap = new float[32 * 32];
        Array.Fill(lowGmap, 0.15f);

        // Positive 1: HDR-compressed glare (240) erases Last_name_ru -> box is missing.
        using Image wiped = baseDoc.Clone();
        Cv2.Rectangle(wiped.Mat, new Rect(440, 255, 180, 55), new Scalar(240, 240, 240), thickness: -1);
        QualityGateResult gateWiped = QualityGate.Evaluate(
            wiped, frameShape: (700, 1000), documentBox: [0, 0, 1000, 700], docConf: 0.98, qualityNet: CleanQn());
        Assert.That(gateWiped.Status, Is.EqualTo("pass"));
        QualityGateResult? updatedWiped = QualityGate.ApplyFieldGlareCheck(
            gateWiped, wiped, otherFields, glareMap: lowGmap, docType: "INTPASSPORT_2011");
        Assert.That(updatedWiped, Is.Not.Null);
        Assert.That(updatedWiped!.Status, Is.EqualTo("warn"));
        Assert.That(updatedWiped.Reasons.Single(r => r.Code == "glare").Severity, Is.EqualTo("warn"));
        Assert.That(updatedWiped.Metrics.GlaredFields, Is.Empty);
        Assert.That(updatedWiped.Metrics.GlareMissingFields, Is.EqualTo(new[] { "Last_name_ru" }));
        Assert.That(updatedWiped.Metrics.SpecularSpotFrac, Is.GreaterThanOrEqualTo(0.01));
        Assert.That(updatedWiped.Metrics.SpecularSpotDiff, Is.GreaterThanOrEqualTo(30.0));

        Dictionary<string, object?> payloadMetrics =
            updatedWiped.ToPayload()["metrics"] as Dictionary<string, object?> ?? [];
        Assert.That(payloadMetrics["glare_missing_fields"], Is.EqualTo(new[] { "Last_name_ru" }));
        Assert.That(payloadMetrics["specular_spot_frac"], Is.EqualTo(updatedWiped.Metrics.SpecularSpotFrac));
        Assert.That(payloadMetrics["specular_spot_qn"], Is.EqualTo(updatedWiped.Metrics.SpecularSpotQn));
        Assert.That(payloadMetrics["specular_spot_diff"], Is.EqualTo(updatedWiped.Metrics.SpecularSpotDiff));
        Assert.That(payloadMetrics["inner_glare_max"], Is.EqualTo(updatedWiped.Metrics.InnerGlareMax));

        // Positive 2: Strong hotspot confirmed by QualityNet (>= 0.45) warns even when all fields exist
        // (and even when no boxes were detected at all).
        var hotGmap = (float[])lowGmap.Clone();
        for (int gy = 8; gy < 11; gy++)
        {
            for (int gx = 14; gx < 20; gx++)
            {
                hotGmap[gy * 32 + gx] = 0.60f;
            }
        }
        QualityGateResult gateSpot = QualityGate.Evaluate(
            wiped, frameShape: (700, 1000), documentBox: [0, 0, 1000, 700], docConf: 0.98, qualityNet: CleanQn());
        QualityGateResult? updatedSpot = QualityGate.ApplyFieldGlareCheck(
            gateSpot, wiped, allFields, glareMap: hotGmap, docType: "INTPASSPORT_2011");
        Assert.That(updatedSpot, Is.Not.Null);
        Assert.That(updatedSpot!.Status, Is.EqualTo("warn"));
        Assert.That(updatedSpot.Reasons.Single(r => r.Code == "glare").Severity, Is.EqualTo("warn"));
        Assert.That(updatedSpot.Metrics.SpecularSpotQn, Is.GreaterThanOrEqualTo(0.55));

        QualityGateResult gateEmptyBoxes = QualityGate.Evaluate(
            wiped, frameShape: (700, 1000), documentBox: [0, 0, 1000, 700], docConf: 0.98, qualityNet: CleanQn());
        QualityGateResult? updatedEmptyBoxes = QualityGate.ApplyFieldGlareCheck(
            gateEmptyBoxes, wiped, Array.Empty<Box>(), glareMap: hotGmap, docType: "INTPASSPORT_2011");
        Assert.That(updatedEmptyBoxes!.Status, Is.EqualTo("warn"));
        Assert.That(updatedEmptyBoxes.Reasons.Single(r => r.Code == "glare").Severity, Is.EqualTo("warn"));

        // Negative 1: Missing Last_name_ru WITHOUT glare (no spot, low inner glare_map) stays pass.
        QualityGateResult gateNoGlare = QualityGate.Evaluate(
            baseDoc, frameShape: (700, 1000), documentBox: [0, 0, 1000, 700], docConf: 0.98, qualityNet: CleanQn());
        QualityGateResult? updatedNoGlare = QualityGate.ApplyFieldGlareCheck(
            gateNoGlare, baseDoc, otherFields, glareMap: lowGmap, docType: "INTPASSPORT_2011");
        Assert.That(updatedNoGlare!.Status, Is.EqualTo("pass"));
        Assert.That(updatedNoGlare.Metrics.GlareMissingFields, Is.Empty);

        // Negative 2: Bright spot + QualityNet peak inside Face + all required fields present stays pass.
        using Image faceGlare = baseDoc.Clone();
        Cv2.Rectangle(faceGlare.Mat, new Rect(80, 150, 110, 110), new Scalar(255, 255, 255), thickness: -1);
        var faceGmap = (float[])lowGmap.Clone();
        for (int gy = 5; gy < 8; gy++)
        {
            for (int gx = 2; gx < 6; gx++)
            {
                faceGmap[gy * 32 + gx] = 0.70f; // inside Face (x=40..240, y=120..380)
            }
        }
        QualityGateResult gateFace = QualityGate.Evaluate(
            faceGlare, frameShape: (700, 1000), documentBox: [0, 0, 1000, 700], docConf: 0.98, qualityNet: CleanQn());
        QualityGateResult? updatedFace = QualityGate.ApplyFieldGlareCheck(
            gateFace, faceGlare, allFields, glareMap: faceGmap, docType: "INTPASSPORT_2011");
        Assert.That(updatedFace!.Status, Is.EqualTo("pass"));
        Assert.That(updatedFace.Metrics.SpecularSpotFrac, Is.EqualTo(0.0));
    }

    // ---- Real ONNX smoke test ---------------------------------------------------------------------

    [Test]
    public void RealQualityNetOnnxSmokeTest()
    {
        if (!File.Exists(DefaultModelPath))
        {
            Assert.Ignore($"QualityNet ONNX model not present at {DefaultModelPath}");
        }

        string root = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(DefaultModelPath)!, "..", "..", "..", ".."));
        using QualityNet? qn = QualityNet.OpenOrNull(root, new Dictionary<string, string>(), Device.Cpu, 2);
        Assert.That(qn, Is.Not.Null);

        using Image sharp = MakeSharpDoc(800, 600);
        using var blurredMat = new Mat();
        Cv2.GaussianBlur(sharp.Mat, blurredMat, new Size(25, 25), sigmaX: 8.0);
        using var blurred = Image.Wrap(blurredMat);

        QualityNetResult rSharp = qn!.Predict(sharp);
        QualityNetResult rBlur = qn.Predict(blurred);

        Assert.That(rSharp.Valid, Is.True);
        Assert.That(rSharp.InfoCells, Is.GreaterThan(0));
        Assert.That(rSharp.BlurRisk, Is.InRange(0.0, 1.0));
        Assert.That(rSharp.GlareRisk, Is.InRange(0.0, 1.0));
        Assert.That(rSharp.GlareMap, Is.Not.Null);
        Assert.That(rSharp.GlareMap!.Length, Is.EqualTo(QualityNet.GridSize * QualityNet.GridSize));

        Assert.That(rBlur.Valid, Is.True);
        Assert.That(rBlur.BlurRisk, Is.InRange(0.0, 1.0));
        Assert.That(rBlur.BlurRisk, Is.GreaterThan(rSharp.BlurRisk));
        TestContext.WriteLine($"Sharp: {rSharp}");
        TestContext.WriteLine($"Blurred: {rBlur}");
    }
}
