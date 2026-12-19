using OpenCvSharp;
using RussianDocs.DocumentProcessing.Config;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.PageRegistration;
using RussianDocs.DocumentProcessing.Tensors;
using Point = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// <see cref="PageRegistrar.QuadIou"/> / the shared Sutherland-Hodgman clip in
/// <see cref="QuadFit"/> — pins a real bug found while wiring page registration into the pipeline
/// (2026-09-21): the clip's half-plane test had the wrong sign for TL,TR,BR,BL ordering in IMAGE
/// coordinates (Y grows downward), so <c>QuadIou</c> returned 0 for almost every pair, including two
/// heavily-overlapping quads. That silently broke two things at once — <see cref="PageRegistrar"/>'s
/// registered-page-to-Borders-quad matching (a page's real Borders quad looked unrelated to it, so a
/// LEFTOVER quad from a different page got used instead — INTPASSPORT_2011's page 3 came out as a
/// second copy of page 2) and <see cref="QuadFit.FitQuadLines"/>'s own <c>MIN_IOU_WITH_INIT</c> gate
/// (the RANSAC-fitted quad could never be accepted, so every call silently fell back to the plain
/// polygon quad). Caught by exactly the check this class is: a synthetic case with a known answer.
/// </summary>
[TestFixture]
public class PageRegistrationGeometryTests
{
    [Test]
    public void QuadIou_TwoSquaresOverlappingByHalf_MatchesTheClosedFormAnswer()
    {
        // Two 100x100 axis-aligned squares, the second shifted right by 50: overlap 50x100=5000,
        // union 100*100*2-5000=15000, IoU = 5000/15000 = 1/3 exactly.
        Point[] a = [new(0, 0), new(100, 0), new(100, 100), new(0, 100)];
        Point[] b = [new(50, 0), new(150, 0), new(150, 100), new(50, 100)];

        Assert.That(PageRegistrar.QuadIou(a, b), Is.EqualTo(1.0 / 3.0).Within(1e-9));
    }

    [Test]
    public void QuadIou_IdenticalQuad_IsOne()
    {
        Point[] a = [new(10, 20), new(210, 25), new(205, 180), new(8, 175)];
        Assert.That(PageRegistrar.QuadIou(a, a), Is.EqualTo(1.0).Within(1e-9));
    }

    [Test]
    public void QuadIou_DisjointQuads_IsZero()
    {
        Point[] a = [new(0, 0), new(100, 0), new(100, 100), new(0, 100)];
        Point[] b = [new(0, 200), new(100, 200), new(100, 300), new(0, 300)];
        Assert.That(PageRegistrar.QuadIou(a, b), Is.EqualTo(0.0).Within(1e-9));
    }

    /// <summary>
    /// The exact case that exposed the bug: a registered page's own quad-in-image, against the two
    /// Borders quads it was meant to be told apart from. Kept as literal coordinates (not
    /// re-derived) because the bug was specifically about THIS shape of input, not general convexity.
    /// </summary>
    [Test]
    public void QuadIou_RealRegistrationCase_PicksTheOverlappingBordersQuad()
    {
        Point[] quad0 = [new(19, 4), new(511, 7), new(493, 348), new(18, 346)];
        Point[] quad1 = [new(25, 367), new(491, 372), new(518, 726), new(16, 714)];
        Point[] regQuad = [new(-1, -13), new(506, -2), new(498, 343), new(14, 336)];

        Assert.Multiple(() =>
        {
            Assert.That(PageRegistrar.QuadIou(quad0, regQuad), Is.GreaterThan(0.4),
                "regQuad visibly overlaps quad0 (both span roughly the same photo region)");
            Assert.That(PageRegistrar.QuadIou(quad1, regQuad), Is.EqualTo(0.0).Within(1e-9),
                "regQuad and quad1 are disjoint (opposite halves of the photo)");
        });
    }

    private static (Image Spread, Point[] Q0, Point[] Q1) MakeSyntheticPassportSpread(string root)
    {
        string dir = Path.Combine(root, "document_processing", "pipeline_modules",
            "page_registration", "templates");
        using Mat p2 = Cv2.ImRead(Path.Combine(dir, "intpassport_page2_a.png"), ImreadModes.Color);
        using Mat p3 = Cv2.ImRead(Path.Combine(dir, "intpassport_page3_a.png"), ImreadModes.Color);
        using Mat p2Rgb = new();
        using Mat p3Rgb = new();
        Cv2.CvtColor(p2, p2Rgb, ColorConversionCodes.BGR2RGB);
        Cv2.CvtColor(p3, p3Rgb, ColorConversionCodes.BGR2RGB);

        int pw = 700, ph = 493;
        using Mat p2s = new();
        using Mat p3s = new();
        Cv2.Resize(p2Rgb, p2s, new Size(pw, ph), 0, 0, InterpolationFlags.Area);
        Cv2.Resize(p3Rgb, p3s, new Size(pw, ph), 0, 0, InterpolationFlags.Area);

        int padX = 120, padY = 80, gap = 24;
        int canvasW = pw + 2 * padX;
        int canvasH = 2 * ph + 2 * padY + gap;
        var canvas = new Mat(canvasH, canvasW, MatType.CV_8UC3, new Scalar(80, 90, 100));
        p2s.CopyTo(new Mat(canvas, new Rect(padX, padY, pw, ph)));
        p3s.CopyTo(new Mat(canvas, new Rect(padX, padY + ph + gap, pw, ph)));

        Point[] q0 = [new(padX, padY), new(padX + pw, padY), new(padX + pw, padY + ph), new(padX, padY + ph)];
        Point[] q1 =
        [
            new(padX, padY + ph + gap),
            new(padX + pw, padY + ph + gap),
            new(padX + pw, padY + 2 * ph + gap),
            new(padX, padY + 2 * ph + gap),
        ];
        return (Image.Wrap(canvas), q0, q1);
    }

    [Test]
    public void QuadFirst_AcceptsCleanSpread_AndRejectsClippedOversizedOrWrongCountQuads()
    {
        string root = ModelPaths.Root();
        using var reg = new PageRegistrar(root, "INTPASSPORT");
        (Image spread, Point[] q0, Point[] q1) = MakeSyntheticPassportSpread(root);
        using (spread)
        {
            // Clean unclipped two-page spread -> fast cascade succeeds with quadfast* methods.
            List<PageRegistrationResult>? fast = reg.TryQuadFirst(spread, [q0, q1]);
            Assert.That(fast, Is.Not.Null);
            Assert.Multiple(() =>
            {
                Assert.That(fast!.Count, Is.EqualTo(2));
                Assert.That(fast.All(r => r.Ok && r.Method.StartsWith("quadfast", StringComparison.Ordinal)), Is.True);
                Assert.That(PageRegistrar.QuadIou(q0, fast[0].Quad!), Is.GreaterThan(0.9));
                Assert.That(PageRegistrar.QuadIou(q1, fast[1].Quad!), Is.GreaterThan(0.9));
            });

            // 1. Clipped quad touching frame border -> fast cascade declines (returns null).
            Point[] clippedQ0 = [new(0, q0[0].Y), q0[1], q0[2], q0[3]];
            Assert.That(reg.TryQuadFirst(spread, [clippedQ0, q1]), Is.Null);

            // 2. Oversized quad (grown 45% around page 2, simulating scanner-lid capture) -> declines.
            double cx = q0.Average(p => p.X), cy = q0.Average(p => p.Y);
            Point[] wideQ0 =
            [.. q0.Select(p => new Point(
                Math.Clamp(cx + (p.X - cx) * 1.45, 3.0, spread.Width - 4.0),
                Math.Clamp(cy + (p.Y - cy) * 1.45, 3.0, spread.Height - 4.0)))];
            Assert.That(reg.TryQuadFirst(spread, [wideQ0, q1]), Is.Null);

            // 3. Wrong quad count -> declines.
            Assert.That(reg.TryQuadFirst(spread, [q0]), Is.Null);

            // 4. Registrar with refitRounds > 0 -> declines.
            using var refitReg = new PageRegistrar(root, "INTPASSPORT", refitRounds: 1);
            Assert.That(refitReg.TryQuadFirst(spread, [q0, q1]), Is.Null);
        }
    }

    [Test]
    public void QualityTilesPrepare_Packs28TilesInColumnMajorOrder()
    {
        using Image img = Io.NewFilled(512, 896, 10, 20, 30);
        // Mark tile (xStep=2, yStep=1) -> x in [256, 384), y in [128, 256) with RGB=(200, 150, 100)
        Cv2.Rectangle(img.Mat, new Rect(256, 128, 128, 128), new Scalar(200, 150, 100), -1);

        NdArray batch = Tiles.Prepare(img);
        Assert.That(batch.Shape, Is.EqualTo(new[] { 28, 128, 128, 3 }));
        // Column-major index: xStep * 4 + yStep = 2 * 4 + 1 = 9; RGB -> BGR swaps channels (100, 150, 200).
        int tile9Offset = 9 * 128 * 128 * 3;
        Assert.Multiple(() =>
        {
            Assert.That(batch.Data[tile9Offset], Is.EqualTo(100));
            Assert.That(batch.Data[tile9Offset + 1], Is.EqualTo(150));
            Assert.That(batch.Data[tile9Offset + 2], Is.EqualTo(200));
            Assert.That(batch.Data[0], Is.EqualTo(30));
            Assert.That(batch.Data[1], Is.EqualTo(20));
            Assert.That(batch.Data[2], Is.EqualTo(10));
        });
    }

    [Test]
    public void NumPyPcg64_MatchesDefaultRngZeroBitExact()
    {
        var rng = new QuadFit.NumPyPcg64(0);
        int[] first10 = rng.Integers(100, 10);
        int[] next10 = rng.Integers(137, 10);
        Assert.Multiple(() =>
        {
            Assert.That(first10, Is.EqualTo(new[] { 85, 63, 51, 26, 30, 4, 7, 1, 17, 81 }));
            Assert.That(next10, Is.EqualTo(new[] { 88, 125, 68, 83, 132, 99, 86, 74, 76, 128 }));
        });
    }
}
