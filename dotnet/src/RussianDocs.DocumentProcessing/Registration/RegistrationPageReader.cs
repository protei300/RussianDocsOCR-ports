using OpenCvSharp;
using RussianDocs.DocumentProcessing.Config;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Maps;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Postprocess;
using ImgPoint = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Registration;

public sealed record ReadStampEntry(
    /// <summary>1-based spatial index (left page first, top to bottom).</summary>
    int Index,
    /// <summary><c>registered</c>, <c>deregistered</c>, or <c>unclear</c>.</summary>
    string Kind,
    double Confidence,
    IReadOnlyDictionary<string, string> Fields,
    string? CanonicalDate,
    /// <summary>1-based index of the registration stamp this deregistered stamp cancels, if any.</summary>
    int? Cancels,
    /// <summary>True on the latest uncancelled registered stamp.</summary>
    bool Current,
    IReadOnlyList<ImgPoint>? Quad);

public sealed record RegistrationPageReading(
    /// <summary>Stamps ordered freshest first (by date when all have dates, else by spatial position).</summary>
    IReadOnlyList<ReadStampEntry> Stamps,
    /// <summary><c>"date"</c>, <c>"position"</c>, or null when no stamps found.</summary>
    string? OrderBy);

/// <summary>
/// High-level reader for all registration stamps on a rectified RGB registration page (or cut-out stamp).
/// Port of <c>service/ml/registration/page.py</c>.
/// </summary>
public sealed class RegistrationPageReader : IDisposable
{
    public const double StampConfFallback = 0.92;

    private readonly string _modelsRoot;
    private readonly Device _device;
    private readonly int _threads;
    private readonly bool _staged;
    private readonly double _spreadAspect;

    private RegistrationStamps? _stampDetector;
    private StampReader? _stampReader;

    public RegistrationPageReader(
        string? modelsRoot = null,
        Device device = Device.Cpu,
        int threads = 2,
        bool staged = false,
        double spreadAspect = 1.2)
    {
        _modelsRoot = modelsRoot ?? ModelPaths.Root();
        _device = device;
        _threads = threads;
        _staged = staged;
        _spreadAspect = spreadAspect;
    }

    public static bool IsAvailable(string modelsRoot)
    {
        try
        {
            IReadOnlyDictionary<string, string> paths = ModelPaths.Load(modelsRoot);
            return RegistrationStamps.WeightsPresent(modelsRoot, paths) && StampReader.IsAvailable(modelsRoot);
        }
        catch
        {
            return false;
        }
    }

    private List<ObbBox> DetectStamps(Image canvasRgb)
    {
        IReadOnlyDictionary<string, string> paths = ModelPaths.Load(_modelsRoot);
        if (!RegistrationStamps.WeightsPresent(_modelsRoot, paths))
        {
            return [];
        }
        if (_staged)
        {
            using var det = new RegistrationStamps(_modelsRoot, paths, _device, _threads);
            return det.Predict(canvasRgb);
        }
        _stampDetector ??= new RegistrationStamps(_modelsRoot, paths, _device, _threads);
        return _stampDetector.Predict(canvasRgb);
    }

    private StampReader Reader() =>
        _stampReader ??= new StampReader(_modelsRoot, _device, _threads, deskew: true, staged: _staged);

    /// <summary>Best stamp confidence on <paramref name="rgb"/> (used for NONE -> stamp_fragment fallback, threshold 0.92).</summary>
    public double BestStampConfidence(Image rgb)
    {
        List<ObbBox> obbs = DetectStamps(rgb);
        return obbs.Count == 0 ? 0.0 : obbs.Max(o => o.Conf);
    }

    /// <summary>
    /// Detects and reads every registration stamp on <paramref name="canvasRgb"/>, ordering freshest-first
    /// and linking <c>deregistered</c> -> <c>cancels</c> + <c>current</c>.
    /// </summary>
    public RegistrationPageReading ReadCanvas(
        Image canvasRgb,
        Func<IReadOnlyList<ImgPoint>, ImgPoint[]?>? toInput = null)
    {
        List<ObbBox> obbs = DetectStamps(canvasRgb);
        if (obbs.Count == 0)
        {
            return new RegistrationPageReading([], null);
        }

        int h = canvasRgb.Height;
        int w = canvasRgb.Width;
        bool isSpread = w > _spreadAspect * h;

        List<ObbBox> sortedObbs = obbs
            .OrderBy(ob => isSpread && ob.Cx >= w / 2.0 ? 1 : 0)
            .ThenBy(ob => ob.Cy)
            .ThenBy(ob => ob.Cx)
            .ToList();

        var cuts = new List<(int Index, string Kind, double Conf, Image CropBgr, ImgPoint[]? Quad)>(sortedObbs.Count);
        try
        {
            for (int idx0 = 0; idx0 < sortedObbs.Count; idx0++)
            {
                ObbBox ob = sortedObbs[idx0];
                Image cropRgb = AddressLinesDetector.CropRotated(canvasRgb, ob);
                if (cropRgb.IsEmpty)
                {
                    cropRgb.Dispose();
                    continue;
                }
                Image cropBgr;
                try
                {
                    var bgrMat = new Mat();
                    Cv2.CvtColor(cropRgb.Mat, bgrMat, ColorConversionCodes.RGB2BGR);
                    cropBgr = Image.Wrap(bgrMat);
                }
                finally
                {
                    cropRgb.Zero();
                    cropRgb.Dispose();
                }

                double cw = cropBgr.Width;
                double ch = cropBgr.Height;
                ChainMap cropMap = AddressLinesDetector.CropGeometry(ob);
                ImgPoint[]? canvasQuad = cropMap.ToInput(
                    [new ImgPoint(0, 0), new ImgPoint(cw, 0), new ImgPoint(cw, ch), new ImgPoint(0, ch)]);
                ImgPoint[]? finalQuad = toInput is not null && canvasQuad is not null ? toInput(canvasQuad) : canvasQuad;
                string kind = RegistrationStamps.Kinds.TryGetValue(ob.Label, out string? k) ? k : "unclear";
                cuts.Add((
                    idx0 + 1,
                    kind,
                    Math.Round(ob.Conf, 4, MidpointRounding.ToEven),
                    cropBgr,
                    finalQuad));
            }

            StampReader rdr = Reader();
            var rawEntries = new List<ReadStampEntry>(cuts.Count);
            foreach (var cut in cuts)
            {
                StampReading reading = rdr.Read(cut.CropBgr);
                string? canonDate = reading.Fields.TryGetValue("date", out string? dateText)
                    ? Dates.CanonicalDate("Issue_date", dateText)
                    : null;
                rawEntries.Add(new ReadStampEntry(
                    cut.Index, cut.Kind, cut.Conf, reading.Fields, canonDate, Cancels: null, Current: false, cut.Quad));
            }

            return OrderAndLink(rawEntries);
        }
        finally
        {
            foreach (var cut in cuts)
            {
                cut.CropBgr.Zero();
                cut.CropBgr.Dispose();
            }
        }
    }

    /// <summary>
    /// Orders stamps chronologically (by date when all have dates, else by spatial position), links
    /// <c>deregistered</c> -> <c>cancels</c>, sets <c>current</c> on the latest open registration,
    /// and returns them freshest first.
    /// </summary>
    public static RegistrationPageReading OrderAndLink(IReadOnlyList<ReadStampEntry> stamps)
    {
        if (stamps.Count == 0)
        {
            return new RegistrationPageReading([], null);
        }
        List<ReadStampEntry> byPos = [.. stamps.OrderBy(s => s.Index)];
        string?[] dateKeys = new string?[byPos.Count];
        bool allHaveDates = true;
        for (int i = 0; i < byPos.Count; i++)
        {
            string? d = byPos[i].CanonicalDate;
            if (d is null)
            {
                allHaveDates = false;
                continue;
            }
            string[] parts = d.Split('.');
            if (parts.Length == 3)
            {
                dateKeys[i] = $"{parts[2]}-{parts[1]}-{parts[0]}";
            }
            else
            {
                allHaveDates = false;
            }
        }

        string orderBy = allHaveDates ? "date" : "position";
        ReadStampEntry[] chrono = allHaveDates
            ? Enumerable.Range(0, byPos.Count)
                .OrderBy(i => dateKeys[i], StringComparer.Ordinal)
                .ThenBy(i => byPos[i].Index)
                .Select(i => byPos[i])
                .ToArray()
            : [.. byPos];

        var openRegs = new Stack<int>();
        for (int i = 0; i < chrono.Length; i++)
        {
            ReadStampEntry s = chrono[i] with { Cancels = null, Current = false };
            if (s.Kind == "registered")
            {
                openRegs.Push(i);
            }
            else if (s.Kind == "deregistered" && openRegs.Count > 0)
            {
                s = s with { Cancels = chrono[openRegs.Pop()].Index };
            }
            chrono[i] = s;
        }
        if (openRegs.Count > 0)
        {
            int curIdx = openRegs.Peek();
            chrono[curIdx] = chrono[curIdx] with { Current = true };
        }

        Array.Reverse(chrono); // freshest first
        return new RegistrationPageReading(chrono, orderBy);
    }

    public void Dispose()
    {
        _stampDetector?.Dispose();
        _stampDetector = null;
        _stampReader?.Dispose();
        _stampReader = null;
    }
}
