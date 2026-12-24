using NUnit.Framework;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Config;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Registration;
using ImgPoint = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Tests.Registration;

[TestFixture]
public sealed class StampReaderTests
{
    [Test]
    public void CleanDateTextStripsTrailingYearMarker()
    {
        Assert.That(StampReader.CleanDateText("14.03.2022 г."), Is.EqualTo("14.03.2022"));
        Assert.That(StampReader.CleanDateText("14.03.2022 Г"), Is.EqualTo("14.03.2022"));
        Assert.That(StampReader.CleanDateText("  14.03.2022  "), Is.EqualTo("14.03.2022"));
    }

    [Test]
    public void LineOrderStartsWithTopLeftOfLongSide()
    {
        ImgPoint[] q = [new(10, 10), new(10, 110), new(30, 110), new(30, 10)];
        IReadOnlyList<ImgPoint> ordered = StampOcr.LineOrder(q, horizontal: false);
        Assert.That(ordered[1].X, Is.GreaterThanOrEqualTo(ordered[0].X));
    }

    [Test]
    public void EstimateStampAngleFallbackHandlesNoRulingLinesWithoutChannelCrash()
    {
        var mat = new Mat(120, 200, MatType.CV_8UC3, new Scalar(240, 240, 240));
        Cv2.PutText(mat, "TEST 123", new OpenCvSharp.Point(20, 70),
            HersheyFonts.HersheySimplex, 1.0, new Scalar(20, 20, 20), 2);
        using Image bgr = Image.Wrap(mat);
        double angle = StampAlignment.EstimateStampAngle(bgr);
        Assert.That(angle, Is.InRange(-10.0, 10.0));

        var grayMat = new Mat();
        Cv2.CvtColor(bgr.Mat, grayMat, ColorConversionCodes.BGR2GRAY);
        using Image gray = Image.Wrap(grayMat);
        double grayAngle = StampAlignment.EstimateStampAngle(gray);
        Assert.That(grayAngle, Is.InRange(-10.0, 10.0));
    }

    [Test]
    public void OrderAndLinkChronologicalAndCancel()
    {
        var empty = new Dictionary<string, string>();
        ReadStampEntry[] input =
        [
            new(1, "registered", 0.95, empty, "10.01.2015", null, false, null),
            new(2, "deregistered", 0.94, empty, "15.05.2018", null, false, null),
            new(3, "registered", 0.96, empty, "20.06.2018", null, false, null),
        ];
        RegistrationPageReading result = RegistrationPageReader.OrderAndLink(input);
        Assert.That(result.OrderBy, Is.EqualTo("date"));
        Assert.That(result.Stamps.Count, Is.EqualTo(3));

        // Freshest first: #3 (current), #2 (cancels #1), #1
        Assert.That(result.Stamps[0].Index, Is.EqualTo(3));
        Assert.That(result.Stamps[0].Current, Is.True);
        Assert.That(result.Stamps[0].Cancels, Is.Null);

        Assert.That(result.Stamps[1].Index, Is.EqualTo(2));
        Assert.That(result.Stamps[1].Current, Is.False);
        Assert.That(result.Stamps[1].Cancels, Is.EqualTo(1));

        Assert.That(result.Stamps[2].Index, Is.EqualTo(1));
        Assert.That(result.Stamps[2].Current, Is.False);
        Assert.That(result.Stamps[2].Cancels, Is.Null);
    }

    [Test]
    public void EndToEndSyntheticRegistrationPageIfModelsPresent()
    {
        string modelsRoot;
        try
        {
            modelsRoot = ModelPaths.Root();
        }
        catch
        {
            Assert.Ignore("Models root not available locally");
            return;
        }
        if (!RegistrationPageReader.IsAvailable(modelsRoot))
        {
            Assert.Ignore("StampOCR/RegistrationStamps weights not available locally");
            return;
        }
        string sample = Path.Combine(
            modelsRoot, "conformance", "material", "INTPASSPORTADDR_ALL", "synth_01_INTPASSPORTADDR_ALL.jpg");
        if (!File.Exists(sample))
        {
            Assert.Ignore($"Synthetic sample not found at {sample}");
            return;
        }

        using Image img = Io.LoadRgb(sample);
        using var reader = new RegistrationPageReader(modelsRoot, Device.Cpu, threads: 1, staged: false);
        RegistrationPageReading got = reader.ReadCanvas(img);

        Assert.That(got.OrderBy, Is.EqualTo("date"));
        Assert.That(got.Stamps.Count, Is.EqualTo(1));
        ReadStampEntry st = got.Stamps[0];
        Assert.That(st.Kind, Is.EqualTo("registered"));
        Assert.That(st.Current, Is.True);
        Assert.That(st.CanonicalDate, Is.EqualTo("16.04.2000"));
        Assert.That(st.Fields["date"], Is.EqualTo("16 АПРЕЛЯ 2000"));
        Assert.That(st.Fields["addr_line"], Is.EqualTo("ОБЛ. ПРИМЕРСКАЯ\nГ. ПРИМЕРСК, Р-Н\nЗАРЕЧНЫЙ\nУЛ. ПОЛЕВАЯ, Д. 19,\nКОРП. 6, КВ. 94"));
        Assert.That(st.Fields["code"], Is.EqualTo("999-321"));
        Assert.That(st.Fields["issuer_line"], Is.EqualTo("ОМВД РОССИИ\nПО Г. ПРИМЕРСКУ"));
    }
}
