using System.Text.RegularExpressions;
using RussianDocs.DocumentProcessing.Config;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using ImgPoint = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Registration;

public sealed record StampTextBox(string Field, double Conf, IReadOnlyList<ImgPoint> Quad, string Text);

public sealed record StampReading(
    IReadOnlyDictionary<string, string> Fields,
    IReadOnlyList<StampTextBox> Boxes,
    double AlignAngleDeg);

/// <summary>
/// Reads 7-class printed and handwritten registration stamp fields via <c>StampFields</c> + <c>OCR/stamp_v4</c>.
/// Port of <c>service/ml/registration/stamp.py</c>.
/// </summary>
public sealed class StampReader : IDisposable
{
    private static readonly HashSet<string> HorizontalFields =
        new(StringComparer.Ordinal) { "house", "korp", "flat", "code" };

    private static readonly Regex ReDateYearSuffix =
        new(@"\s*[Гг]\.?\s*$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly string _modelsRoot;
    private readonly Device _device;
    private readonly int _threads;
    private readonly bool _deskew;
    private readonly bool _staged;

    private StampFieldsDetector? _det;
    private StampOcr? _ocr;

    public StampReader(
        string? modelsRoot = null,
        Device device = Device.Cpu,
        int threads = 2,
        bool deskew = true,
        bool staged = false)
    {
        _modelsRoot = modelsRoot ?? ModelPaths.Root();
        _device = device;
        _threads = threads;
        _deskew = deskew;
        _staged = staged;
    }

    public static bool IsAvailable(string modelsRoot) =>
        StampFieldsDetector.IsAvailable(modelsRoot) && StampOcr.IsAvailable(modelsRoot);

    public static string CleanDateText(string text) =>
        ReDateYearSuffix.Replace(text.Trim(), "").Trim();

    private StampFieldsDetector Detector() =>
        _det ??= new StampFieldsDetector(StampFieldsDetector.DefaultModelPath(_modelsRoot), _device, _threads);

    private StampOcr OcrEngine() =>
        _ocr ??= new StampOcr(
            StampOcr.ResolveModelDir(_modelsRoot)
                ?? throw new DirectoryNotFoundException(
                    $"registration: StampOCR weights not found under {_modelsRoot}/document_processing/models/OCR/stamp_v4"),
            _threads);

    /// <summary>
    /// Reads one upright BGR stamp crop. All intermediate crops and aligned buffers are zeroed and disposed.
    /// </summary>
    public StampReading Read(Image stampBgr)
    {
        StampAlignment.AlignedStamp aligned = _deskew
            ? StampAlignment.AlignStamp(stampBgr)
            : new StampAlignment.AlignedStamp(stampBgr, StampAlignment.Identity3(), 0.0, IsNewImage: false);
        try
        {
            return ReadAligned(aligned.Image, aligned.ToInput, aligned.AngleDeg);
        }
        finally
        {
            if (aligned.IsNewImage)
            {
                aligned.Image.Zero();
                aligned.Image.Dispose();
            }
        }
    }

    private StampReading ReadAligned(Image alignedBgr, double[,] toInput, double alignAngle)
    {
        List<StampFieldBox> detected;
        if (_staged)
        {
            using var det = new StampFieldsDetector(StampFieldsDetector.DefaultModelPath(_modelsRoot), _device, _threads);
            detected = det.Predict(alignedBgr);
        }
        else
        {
            detected = Detector().Predict(alignedBgr);
        }

        if (detected.Count == 0)
        {
            return new StampReading(new Dictionary<string, string>(), [], alignAngle);
        }

        var pending = new List<(string Field, double Conf, ImgPoint[] QuadInput, Image Patch)>(detected.Count);
        try
        {
            foreach (StampFieldBox b in detected)
            {
                bool horiz = HorizontalFields.Contains(b.Field);
                Image? patch = StampOcr.CropField(alignedBgr, b.Quad, px: 0.3, py: 0.15, horizontal: horiz);
                if (patch is null)
                {
                    continue;
                }
                ImgPoint[] mapped = [.. b.Quad.Select(pt => ApplyH(toInput, pt))];
                pending.Add((b.Field, RoundDecimal(b.Conf, 4), mapped, patch));
            }

            var texts = new List<string>(pending.Count);
            if (pending.Count > 0)
            {
                if (_staged)
                {
                    string dir = StampOcr.ResolveModelDir(_modelsRoot)
                        ?? throw new DirectoryNotFoundException($"registration: StampOCR weights not found under {_modelsRoot}");
                    using var ocr = new StampOcr(dir, _threads);
                    foreach (var p in pending)
                    {
                        string raw = ocr.ReadLine(p.Patch);
                        texts.Add(p.Field == "date" ? CleanDateText(raw) : raw);
                    }
                }
                else
                {
                    StampOcr ocr = OcrEngine();
                    foreach (var p in pending)
                    {
                        string raw = ocr.ReadLine(p.Patch);
                        texts.Add(p.Field == "date" ? CleanDateText(raw) : raw);
                    }
                }
            }

            var grouped = new Dictionary<string, List<string>>(StringComparer.Ordinal);
            var boxes = new List<StampTextBox>(pending.Count);
            for (int i = 0; i < pending.Count; i++)
            {
                var p = pending[i];
                string t = texts[i];
                if (t.Length > 0)
                {
                    if (!grouped.TryGetValue(p.Field, out List<string>? list))
                    {
                        list = [];
                        grouped[p.Field] = list;
                    }
                    list.Add(t);
                }
                boxes.Add(new StampTextBox(p.Field, p.Conf, p.QuadInput, t));
            }

            var fields = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (string f in StampFieldsDetector.ClassesList)
            {
                if (grouped.TryGetValue(f, out List<string>? list) && list.Count > 0)
                {
                    fields[f] = string.Join("\n", list);
                }
            }

            return new StampReading(fields, boxes, alignAngle);
        }
        finally
        {
            foreach (var p in pending)
            {
                p.Patch.Zero();
                p.Patch.Dispose();
            }
        }
    }

    private static double RoundDecimal(double v, int digits) =>
        Math.Round(v, digits, MidpointRounding.ToEven);

    private static ImgPoint ApplyH(double[,] h, ImgPoint pt)
    {
        double denom = h[2, 0] * pt.X + h[2, 1] * pt.Y + h[2, 2];
        double inv = Math.Abs(denom) > 1e-12 ? 1.0 / denom : 1.0;
        double x = (h[0, 0] * pt.X + h[0, 1] * pt.Y + h[0, 2]) * inv;
        double y = (h[1, 0] * pt.X + h[1, 1] * pt.Y + h[1, 2]) * inv;
        return new ImgPoint(RoundDecimal(x, 1), RoundDecimal(y, 1));
    }

    public void Dispose()
    {
        _det?.Dispose();
        _det = null;
        _ocr?.Dispose();
        _ocr = null;
    }
}
