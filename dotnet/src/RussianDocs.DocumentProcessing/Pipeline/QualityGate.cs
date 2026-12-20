using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Maps;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Postprocess;
using RussianDocs.DocumentProcessing.Tensors;
using Point = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Pipeline;

/// <summary>Calibrated thresholds for Layer B document quality evaluation.</summary>
public sealed record QualityGateThresholds
{
    public static QualityGateThresholds Default { get; } = new();

    // Document size in original-frame pixels (before pipeline resize)
    public double DocMinSideReject { get; init; } = 250.0;
    public double DocMaxSideReject { get; init; } = 350.0;
    public double DocMinSideWarn { get; init; } = 380.0;
    public double DocMaxSideWarn { get; init; } = 550.0;

    // Blur & glare: primary detector is QualityNet v2 (0.82 MB aspect-preserving ONNX).
    // Deterministic 12-cell Reblur physics + Laplacian serves as automatic fallback.
    public double QnBlurReject { get; init; } = 0.58;
    public double QnBlurWarn { get; init; } = 0.22;
    public double QnBlurP90Warn { get; init; } = 0.32;
    public double QnGlareWarn { get; init; } = 0.72;
    public double QnGlareMaxWarn { get; init; } = 0.82;
    // Localized field-aware & specular-spot glare thresholds (calibrated on samples/ + Passports_Damir)
    public double QnFieldGlareWarn { get; init; } = 0.48;
    public double FieldClip248Warn { get; init; } = 0.25;
    public double FieldClipWhitePaperMedianGuard { get; init; } = 215.0;
    public double SpecularSpotMinGray { get; init; } = 235.0;
    public double SpecularSpotMedianDelta { get; init; } = 35.0;
    public double SpecularSpotFracWarn { get; init; } = 0.003;
    public double SpecularSpotDiffWarn { get; init; } = 45.0;
    public double SpecularSpotQnWarn { get; init; } = 0.45;
    public double MissingFieldSpotFracWarn { get; init; } = 0.002;
    public double MissingFieldSpotDiffWarn { get; init; } = 30.0;
    public double MissingFieldInnerQnWarn { get; init; } = 0.45;

    public double ReblurMedianReject { get; init; } = 0.28;
    public double ReblurMedianWarn { get; init; } = 0.37;
    public double ReblurWorst2Warn { get; init; } = 0.25;
    public int ReblurWorst2MinSupport { get; init; } = 4;
    public double ReblurDirGapReject { get; init; } = 0.20;
    public double ReblurDirGapWarn { get; init; } = 0.145;
    public int ReblurMinSupportReject { get; init; } = 2;
    public double BlurLapReject { get; init; } = 10.0;
    public double BlurLapWarn { get; init; } = 25.0;
    public double BlurLapMinStd { get; init; } = 12.0;

    // Legacy diagnostic thresholds retained for compatibility
    public double BlurCoefReject { get; init; } = 0.20;
    public double BlurCoefWarn { get; init; } = 0.50;

    // Photometry on inner 94% of rectified document grayscale (0..255)
    public double DarkMedianReject { get; init; } = 40.0;
    public double DarkP95Reject { get; init; } = 65.0;
    public double DarkMedianWarn { get; init; } = 85.0;
    public double DarkP95Warn { get; init; } = 110.0;

    public double Bright250FracReject { get; init; } = 0.75;
    public double BrightDynRangeReject { get; init; } = 40.0;
    public double Bright250FracWarn { get; init; } = 0.65;
    public double BrightDynRangeWarn { get; init; } = 65.0;

    public double LowContrastDynReject { get; init; } = 35.0;
    public double LowContrastStdReject { get; init; } = 12.0;
    public double LowContrastDynWarn { get; init; } = 50.0;
    public double LowContrastStdWarn { get; init; } = 16.0;

    // Document type confidence
    public double DocConfReject { get; init; } = 0.35;
    public double DocConfWarn { get; init; } = 0.75;

    // Glare (warn-only; deterministic local cell clipping fallback on non-white-paper docs)
    public double GlareCellClipWarn { get; init; } = 0.38;
    public double GlareWhitePaperMedianGuard { get; init; } = 215.0;
    public double GlareBrightLossWarn { get; init; } = 0.15;
    public double GlareCoefWarn { get; init; } = 0.07;

    // Perspective distortion of Borders quad (warn-only)
    public double PerspAngleDevWarn { get; init; } = 15.0;
    public double PerspOppEdgeRatioWarn { get; init; } = 1.35;

    // Edge clipping tolerance on original frame (info-only)
    public double ClippedTolPx { get; init; } = 2.0;
}

/// <summary>One triggered Layer B quality gate rule.</summary>
public sealed record QualityGateReason(string Code, string Severity, double Value, double Threshold);

/// <summary>Structured metrics recorded by <see cref="QualityGate.Evaluate"/>.</summary>
public sealed record QualityGateMetrics
{
    public double? DocMinSide { get; init; }
    public double? DocMaxSide { get; init; }
    public double? DocConf { get; init; }
    public string BlurSource { get; init; } = "physics";
    public double? QnBlurRisk { get; init; }
    public double? QnBlurP90 { get; init; }
    public double? QnGlareRisk { get; init; }
    public double? QnGlareMax { get; init; }
    public int? QnInfoCells { get; init; }
    public double? BlurCoef { get; init; }
    public double? GlareCoef { get; init; }
    public double? LapVarNorm1000 { get; init; }
    public double? QReblurMedian { get; init; }
    public double? QReblurWorst2 { get; init; }
    public double? QDirGap { get; init; }
    public int? SupportCells { get; init; }
    public int? LowEnergyCells { get; init; }
    public double? MaxCellClip250 { get; init; }
    public double? MaxCellBrightLoss { get; init; }
    public double? PhotoMedian { get; init; }
    public double? PhotoP95 { get; init; }
    public double? PhotoStd { get; init; }
    public double? PhotoDynRange { get; init; }
    public double? PhotoBright250Frac { get; init; }
    public double? PerspMaxAngleDev { get; init; }
    public double? PerspOppEdgeRatio { get; init; }
    public int? QuadClippedEdges { get; init; }
    public double? FieldGlareMax { get; init; }
    public double? FieldClip248Max { get; init; }
    public IReadOnlyList<string>? GlaredFields { get; init; }
    public double? SpecularSpotFrac { get; init; }
    public double? SpecularSpotQn { get; init; }
    public double? SpecularSpotDiff { get; init; }
    public double? InnerGlareMax { get; init; }
    public IReadOnlyList<string>? GlareMissingFields { get; init; }

    public Dictionary<string, object?> ToDictionary() => new(StringComparer.Ordinal)
    {
        ["doc_min_side"] = DocMinSide,
        ["doc_max_side"] = DocMaxSide,
        ["doc_conf"] = DocConf,
        ["blur_source"] = BlurSource,
        ["qn_blur_risk"] = QnBlurRisk,
        ["qn_blur_p90"] = QnBlurP90,
        ["qn_glare_risk"] = QnGlareRisk,
        ["qn_glare_max"] = QnGlareMax,
        ["qn_info_cells"] = QnInfoCells,
        ["blur_coef"] = BlurCoef,
        ["glare_coef"] = GlareCoef,
        ["lap_var_norm1000"] = LapVarNorm1000,
        ["q_reblur_median"] = QReblurMedian,
        ["q_reblur_worst2"] = QReblurWorst2,
        ["q_dir_gap"] = QDirGap,
        ["support_cells"] = SupportCells,
        ["low_energy_cells"] = LowEnergyCells,
        ["max_cell_clip250"] = MaxCellClip250,
        ["max_cell_bright_loss"] = MaxCellBrightLoss,
        ["photo_median"] = PhotoMedian,
        ["photo_p95"] = PhotoP95,
        ["photo_std"] = PhotoStd,
        ["photo_dyn_range"] = PhotoDynRange,
        ["photo_bright250_frac"] = PhotoBright250Frac,
        ["persp_max_angle_dev"] = PerspMaxAngleDev,
        ["persp_opp_edge_ratio"] = PerspOppEdgeRatio,
        ["quad_clipped_edges"] = QuadClippedEdges,
        ["field_glare_max"] = FieldGlareMax,
        ["field_clip248_max"] = FieldClip248Max,
        ["glared_fields"] = GlaredFields,
        ["specular_spot_frac"] = SpecularSpotFrac,
        ["specular_spot_qn"] = SpecularSpotQn,
        ["specular_spot_diff"] = SpecularSpotDiff,
        ["inner_glare_max"] = InnerGlareMax,
        ["glare_missing_fields"] = GlareMissingFields,
    };
}

/// <summary>Structured verdict from <see cref="QualityGate.Evaluate"/>.</summary>
public sealed record QualityGateResult(
    string Status,
    string Mode,
    bool Stopped,
    IReadOnlyList<QualityGateReason> Reasons,
    QualityGateMetrics Metrics)
{
    public Dictionary<string, object?> ToPayload() => new(StringComparer.Ordinal)
    {
        ["status"] = Status,
        ["mode"] = Mode,
        ["stopped"] = Stopped,
        ["reasons"] = Reasons.Select(r => new Dictionary<string, object>(StringComparer.Ordinal)
        {
            ["code"] = r.Code,
            ["severity"] = r.Severity,
            ["value"] = r.Value,
            ["threshold"] = r.Threshold,
        }).ToList(),
        ["metrics"] = Metrics.ToDictionary(),
    };
}

/// <summary>Inner-94% grayscale photometry and normalized Laplacian sharpness.</summary>
public sealed record DocumentPhotometry(
    double PhotoMedian,
    double PhotoP5,
    double PhotoP95,
    double PhotoDynRange,
    double PhotoStd,
    double PhotoBright250Frac,
    double LapVarNorm1000);

/// <summary>Deterministic 12-cell Reblur physics fallback metrics.</summary>
internal sealed record EarlyQualityPhysics(
    bool Valid,
    int SupportCells,
    int LowEnergyCells,
    double? QReblurMedian,
    double? QReblurWorst2,
    double? QDirGap,
    double? MaxCellClip250,
    double? MaxCellBrightLoss)
{
    internal static EarlyQualityPhysics Invalid { get; } = new(false, 0, 0, null, null, null, null, null);
}

/// <summary>
/// Layer B document suitability quality gate. Port of
/// <c>document_processing/pipeline/quality_gate.py</c> and the Layer 1 fallback kernel in
/// <c>document_processing/pipeline/quality_physics.py</c>.
/// </summary>
public static class QualityGate
{
    public const string DefaultMode = "warn";
    public static readonly string[] ValidModes = ["off", "warn", "reject"];

    private static readonly HashSet<string> NonTextFieldLabels = new(StringComparer.Ordinal)
    {
        "Face", "Signature", "Stamp", "CoatOfArms",
    };

    private static readonly HashSet<string> SpecularExcludeLabels = new(StringComparer.Ordinal)
    {
        "Face", "CoatOfArms", "Stamp",
    };

    private static readonly (string Prefix, string[] Fields)[] RequiredFieldsByPrefix =
    [
        ("INTPASSPORT_", ["Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"]),
        ("EXTPASSPORT", ["Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"]),
        ("DL_", ["Last_name_ru", "First_name_ru", "Birth_date", "Licence_number"]),
        ("SNILS_", ["Last_name_ru", "First_name_ru", "Licence_number"]),
        ("STS_", ["Licence_number", "Reg_number"]),
    ];

    private static readonly float[] Binomial5 = [1f / 16f, 4f / 16f, 6f / 16f, 4f / 16f, 1f / 16f];

    /// <summary>Validates and normalizes a quality-gate mode string.</summary>
    public static string NormalizeMode(string? mode)
    {
        if (mode is null)
        {
            return DefaultMode;
        }
        string norm = mode.Trim().ToLowerInvariant();
        if (Array.IndexOf(ValidModes, norm) < 0)
        {
            throw new ArgumentException(
                $"quality_gate must be one of (\"off\", \"warn\", \"reject\"), got \"{mode}\"",
                nameof(mode));
        }
        return norm;
    }

    /// <summary>Computes inner-94% grayscale photometry and normalized Laplacian sharpness.</summary>
    public static DocumentPhotometry? ComputePhotometry(Image? docImg)
    {
        if (docImg is null || docImg.IsEmpty)
        {
            return null;
        }

        using Mat gray = ToGrayU8(docImg.Mat);
        int h = gray.Rows;
        int w = gray.Cols;
        int mh = h > 40 && w > 40 ? (int)(h * 0.03) : 0;
        int mw = h > 40 && w > 40 ? (int)(w * 0.03) : 0;

        bool cropped = mh > 0 && mw > 0 && h - 2 * mh > 0 && w - 2 * mw > 0;
        using Mat inner = cropped
            ? new Mat(gray, new Rect(mw, mh, w - 2 * mw, h - 2 * mh))
            : gray.Clone();

        (double p5, double p50, double p95, double stdV, double bright250) = U8HistStats(inner);

        int ih = inner.Rows;
        int iw = inner.Cols;
        double scale1000 = 1000.0 / Math.Max(Math.Max(ih, iw), 1);
        int nw = Math.Max(2, PyNum.RoundHalfEvenToInt(iw * scale1000));
        int nh = Math.Max(2, PyNum.RoundHalfEvenToInt(ih * scale1000));
        InterpolationFlags interp = scale1000 < 1.0 ? InterpolationFlags.Area : InterpolationFlags.Linear;

        using var g1000 = new Mat();
        Cv2.Resize(inner, g1000, new Size(nw, nh), 0, 0, interp);
        using var lap = new Mat();
        Cv2.Laplacian(g1000, lap, MatType.CV_64F);
        Cv2.MeanStdDev(lap, out _, out Scalar lapStd);
        double lapNorm1000 = lapStd.Val0 * lapStd.Val0;

        return new DocumentPhotometry(
            PhotoMedian: Ops.RoundHalfEven(p50, 2),
            PhotoP5: Ops.RoundHalfEven(p5, 2),
            PhotoP95: Ops.RoundHalfEven(p95, 2),
            PhotoDynRange: Ops.RoundHalfEven(p95 - p5, 2),
            PhotoStd: Ops.RoundHalfEven(stdV, 2),
            PhotoBright250Frac: Ops.RoundHalfEven(bright250, 4),
            LapVarNorm1000: Ops.RoundHalfEven(lapNorm1000, 2));
    }

    /// <summary>
    /// Layer 1 deterministic 12-cell Reblur physics kernel on rectified <paramref name="docImg"/>.
    /// Used automatically when QualityNet v2 weights are absent or return invalid.
    /// </summary>
    internal static EarlyQualityPhysics ComputeEarlyPhysics(
        Image? docImg,
        int maxSide = 1000,
        double minEnergyPerPx = 200.0)
    {
        if (docImg is null || docImg.IsEmpty)
        {
            return EarlyQualityPhysics.Invalid;
        }

        using Mat gray0 = ToGrayU8(docImg.Mat);
        int h0 = gray0.Rows;
        int w0 = gray0.Cols;
        if (h0 < 16 || w0 < 16)
        {
            return EarlyQualityPhysics.Invalid;
        }

        int mh = h0 > 40 && w0 > 40 ? (int)(h0 * 0.03) : 0;
        int mw = h0 > 40 && w0 > 40 ? (int)(w0 * 0.03) : 0;
        bool cropped = mh > 0 && mw > 0 && h0 - 2 * mh > 0 && w0 - 2 * mw > 0;
        using Mat inner = cropped
            ? new Mat(gray0, new Rect(mw, mh, w0 - 2 * mw, h0 - 2 * mh))
            : gray0.Clone();

        using Mat gray = NormalizeGrayNoUpscale(inner, maxSide);
        int h = gray.Rows;
        int w = gray.Cols;

        using Mat soft = BinomialBlur5x5U8(gray);
        using Mat gx16 = h < 3 || w < 3 ? new Mat(h, w, MatType.CV_16S, Scalar.All(0)) : new Mat();
        using Mat gy16 = h < 3 || w < 3 ? new Mat(h, w, MatType.CV_16S, Scalar.All(0)) : new Mat();
        using Mat sx16 = h < 3 || w < 3 ? new Mat(h, w, MatType.CV_16S, Scalar.All(0)) : new Mat();
        using Mat sy16 = h < 3 || w < 3 ? new Mat(h, w, MatType.CV_16S, Scalar.All(0)) : new Mat();
        if (h >= 3 && w >= 3)
        {
            Cv2.Sobel(gray, gx16, MatType.CV_16S, 1, 0, ksize: 3, borderType: BorderTypes.Replicate);
            Cv2.Sobel(gray, gy16, MatType.CV_16S, 0, 1, ksize: 3, borderType: BorderTypes.Replicate);
            Cv2.Sobel(soft, sx16, MatType.CV_16S, 1, 0, ksize: 3, borderType: BorderTypes.Replicate);
            Cv2.Sobel(soft, sy16, MatType.CV_16S, 0, 1, ksize: 3, borderType: BorderTypes.Replicate);
        }

        int totalPx = h * w;
        var e0xMap = new int[totalPx];
        var e0yMap = new int[totalPx];
        var e1xMap = new int[totalPx];
        var e1yMap = new int[totalPx];

        var gxRow = new short[w];
        var gyRow = new short[w];
        var sxRow = new short[w];
        var syRow = new short[w];

        long e0Global = 0;
        for (int y = 0; y < h; y++)
        {
            System.Runtime.InteropServices.Marshal.Copy(gx16.Ptr(y), gxRow, 0, w);
            System.Runtime.InteropServices.Marshal.Copy(gy16.Ptr(y), gyRow, 0, w);
            System.Runtime.InteropServices.Marshal.Copy(sx16.Ptr(y), sxRow, 0, w);
            System.Runtime.InteropServices.Marshal.Copy(sy16.Ptr(y), syRow, 0, w);
            int rowOff = y * w;
            for (int x = 0; x < w; x++)
            {
                int gx = gxRow[x];
                int gy = gyRow[x];
                int sx = sxRow[x];
                int sy = syRow[x];
                int ex0 = gx * gx;
                int ey0 = gy * gy;
                e0xMap[rowOff + x] = ex0;
                e0yMap[rowOff + x] = ey0;
                e1xMap[rowOff + x] = sx * sx;
                e1yMap[rowOff + x] = sy * sy;
                e0Global += ex0 + ey0;
            }
        }

        double globalEnergyPerPx = (double)e0Global / Math.Max(1, totalPx);

        int cols = h >= w ? 3 : 4;
        int rows = h >= w ? 4 : 3;
        var xs = new int[cols + 1];
        var ys = new int[rows + 1];
        for (int i = 0; i <= cols; i++) xs[i] = i * w / cols;
        for (int j = 0; j <= rows; j++) ys[j] = j * h / rows;

        var qSupported = new List<double>(cols * rows);
        var qXSupported = new List<double>(cols * rows);
        var qYSupported = new List<double>(cols * rows);
        int lowEnergyCells = 0;
        double maxCellClip250 = 0.0;
        double maxCellBrightLoss = 0.0;

        for (int r = 0; r < rows; r++)
        {
            int y1 = ys[r];
            int y2 = ys[r + 1];
            for (int c = 0; c < cols; c++)
            {
                int x1 = xs[c];
                int x2 = xs[c + 1];
                int cw = x2 - x1;
                int ch = y2 - y1;
                int area = Math.Max(1, cw * ch);

                long e0x = 0, e0y = 0, e1x = 0, e1y = 0;
                for (int y = y1; y < y2; y++)
                {
                    int rowOff = y * w;
                    for (int x = x1; x < x2; x++)
                    {
                        int idx = rowOff + x;
                        e0x += e0xMap[idx];
                        e0y += e0yMap[idx];
                        e1x += e1xMap[idx];
                        e1y += e1yMap[idx];
                    }
                }
                long e0 = e0x + e0y;
                long e1 = e1x + e1y;
                double epp = (double)e0 / area;

                double clip250;
                double bright235;
                using (var patch = new Mat(gray, new Rect(x1, y1, cw, ch)))
                {
                    (_, _, _, clip250, bright235) = HistQuantiles(patch);
                }

                if (epp >= minEnergyPerPx && e0 > 0)
                {
                    qSupported.Add(1.0 - (double)e1 / e0);
                }
                else
                {
                    lowEnergyCells++;
                }

                if ((double)e0x / area >= minEnergyPerPx * 0.4 && e0x > 0)
                {
                    qXSupported.Add(1.0 - (double)e1x / e0x);
                }
                if ((double)e0y / area >= minEnergyPerPx * 0.4 && e0y > 0)
                {
                    qYSupported.Add(1.0 - (double)e1y / e0y);
                }

                if (clip250 > maxCellClip250)
                {
                    maxCellClip250 = clip250;
                }

                double relE = epp / Math.Max(globalEnergyPerPx, 1.0);
                double brightLoss = bright235 * Math.Max(0.0, 1.0 - Math.Min(1.0, relE / 0.35));
                if (brightLoss > maxCellBrightLoss)
                {
                    maxCellBrightLoss = brightLoss;
                }
            }
        }

        qSupported.Sort();
        int support = qSupported.Count;
        double? qMedian = support > 0 ? Ops.RoundHalfEven(QualityNet.Percentile(qSupported, 50.0), 4) : null;
        double? qMin = support > 0 ? Ops.RoundHalfEven(qSupported[0], 4) : null;
        double? qWorst2 = support >= 2
            ? Ops.RoundHalfEven((qSupported[0] + qSupported[1]) / 2.0, 4)
            : qMin;

        double? dirGap = null;
        if (qXSupported.Count > 0 && qYSupported.Count > 0)
        {
            qXSupported.Sort();
            qYSupported.Sort();
            double medQx = QualityNet.Percentile(qXSupported, 50.0);
            double medQy = QualityNet.Percentile(qYSupported, 50.0);
            dirGap = Ops.RoundHalfEven(Math.Abs(medQx - medQy), 4);
        }

        return new EarlyQualityPhysics(
            Valid: true,
            SupportCells: support,
            LowEnergyCells: lowEnergyCells,
            QReblurMedian: qMedian,
            QReblurWorst2: qWorst2,
            QDirGap: dirGap,
            MaxCellClip250: Ops.RoundHalfEven(maxCellClip250, 4),
            MaxCellBrightLoss: Ops.RoundHalfEven(maxCellBrightLoss, 4));
    }

    /// <summary>Evaluates Layer B suitability signals for one document.</summary>
    public static QualityGateResult Evaluate(
        Image? docImg,
        (int Height, int Width)? frameShape = null,
        IReadOnlyList<double>? documentBox = null,
        IReadOnlyList<Point[]>? segm = null,
        IMap? preBordersGeom = null,
        double? docConf = null,
        IReadOnlyDictionary<string, double>? qualityScores = null,
        QualityNetResult? qualityNet = null,
        string mode = DefaultMode,
        QualityGateThresholds? thresholds = null)
    {
        string normMode = NormalizeMode(mode);
        QualityGateThresholds thr = thresholds ?? QualityGateThresholds.Default;

        double? blurCoef = qualityScores is not null && qualityScores.TryGetValue("Blur", out double b) ? b : null;
        double? glareCoef = qualityScores is not null && qualityScores.TryGetValue("Glare", out double g) ? g : null;

        (List<Point[]> quadsRot, List<Point[]> quadsOrig) = ExtractQuads(segm, preBordersGeom);

        // 1. Effective document dimensions in original-frame pixels (before resize)
        double? docW = null;
        double? docH = null;
        if (documentBox is { Count: 4 })
        {
            docW = Math.Max(0.0, documentBox[2] - documentBox[0]);
            docH = Math.Max(0.0, documentBox[3] - documentBox[1]);
        }
        else if (quadsOrig.Count > 0)
        {
            double minX = double.PositiveInfinity, maxX = double.NegativeInfinity;
            double minY = double.PositiveInfinity, maxY = double.NegativeInfinity;
            foreach (Point[] q in quadsOrig)
            {
                foreach (Point p in q)
                {
                    if (p.X < minX) minX = p.X;
                    if (p.X > maxX) maxX = p.X;
                    if (p.Y < minY) minY = p.Y;
                    if (p.Y > maxY) maxY = p.Y;
                }
            }
            docW = maxX - minX;
            docH = maxY - minY;
        }
        else if (frameShape is { } fs)
        {
            docH = fs.Height;
            docW = fs.Width;
        }
        else if (docImg is not null && !docImg.IsEmpty)
        {
            docH = docImg.Height;
            docW = docImg.Width;
        }

        double? docMinSide = docW is double dw && docH is double dh
            ? Ops.RoundHalfEven(Math.Min(dw, dh), 1)
            : null;
        double? docMaxSide = docW is double dw2 && docH is double dh2
            ? Ops.RoundHalfEven(Math.Max(dw2, dh2), 1)
            : null;

        // 2. Perspective metrics from Borders quads
        List<Point[]> perspQuads = quadsOrig.Count > 0 ? quadsOrig : quadsRot;
        double? perspMaxAngleDev = null;
        double? perspOppEdgeRatio = null;
        if (perspQuads.Count > 0)
        {
            double maxAngle = 0.0;
            double maxRatio = 0.0;
            foreach (Point[] q in perspQuads)
            {
                (double a, double r) = QuadPerspectiveMetrics(q);
                if (a > maxAngle) maxAngle = a;
                if (r > maxRatio) maxRatio = r;
            }
            perspMaxAngleDev = Ops.RoundHalfEven(maxAngle, 2);
            perspOppEdgeRatio = Ops.RoundHalfEven(maxRatio, 4);
        }

        // 3. Clipped edges on original frame (info-only)
        int? clippedEdges = null;
        if (quadsOrig.Count > 0 && frameShape is { } fshape && fshape.Height > 0 && fshape.Width > 0)
        {
            int total = 0;
            foreach (Point[] q in quadsOrig)
            {
                total += ClippedEdgesCount(q, fshape.Width, fshape.Height, thr.ClippedTolPx);
            }
            clippedEdges = total;
        }

        // 4. Photometry + QualityNet v2 (primary) or 12-cell Reblur physics (fallback)
        DocumentPhotometry? photo = ComputePhotometry(docImg);
        bool useQn = qualityNet is { Valid: true };
        EarlyQualityPhysics phys = useQn ? EarlyQualityPhysics.Invalid : ComputeEarlyPhysics(docImg);

        var metrics = new QualityGateMetrics
        {
            DocMinSide = docMinSide,
            DocMaxSide = docMaxSide,
            DocConf = docConf is double dc ? Ops.RoundHalfEven(dc, 4) : null,
            BlurSource = useQn ? "quality_net" : "physics",
            QnBlurRisk = useQn ? qualityNet!.BlurRisk : null,
            QnBlurP90 = useQn ? qualityNet!.BlurP90 : null,
            QnGlareRisk = useQn ? qualityNet!.GlareRisk : null,
            QnGlareMax = useQn ? qualityNet!.GlareMax : null,
            QnInfoCells = useQn ? qualityNet!.InfoCells : null,
            BlurCoef = blurCoef is double bc ? Ops.RoundHalfEven(bc, 4) : null,
            GlareCoef = glareCoef is double gc ? Ops.RoundHalfEven(gc, 4) : null,
            LapVarNorm1000 = photo?.LapVarNorm1000,
            QReblurMedian = useQn ? null : phys.QReblurMedian,
            QReblurWorst2 = useQn ? null : phys.QReblurWorst2,
            QDirGap = useQn ? null : phys.QDirGap,
            SupportCells = useQn ? null : phys.SupportCells,
            LowEnergyCells = useQn ? null : phys.LowEnergyCells,
            MaxCellClip250 = useQn ? null : phys.MaxCellClip250,
            MaxCellBrightLoss = useQn ? null : phys.MaxCellBrightLoss,
            PhotoMedian = photo?.PhotoMedian,
            PhotoP95 = photo?.PhotoP95,
            PhotoStd = photo?.PhotoStd,
            PhotoDynRange = photo?.PhotoDynRange,
            PhotoBright250Frac = photo?.PhotoBright250Frac,
            PerspMaxAngleDev = perspMaxAngleDev,
            PerspOppEdgeRatio = perspOppEdgeRatio,
            QuadClippedEdges = clippedEdges,
        };

        var reasons = new List<QualityGateReason>();

        // --- Rule 1: doc_too_small ---
        if (docMinSide is double minS && docMaxSide is double maxS)
        {
            if (minS < thr.DocMinSideReject)
                reasons.Add(MakeReason("doc_too_small", "reject", minS, thr.DocMinSideReject));
            else if (maxS < thr.DocMaxSideReject)
                reasons.Add(MakeReason("doc_too_small", "reject", maxS, thr.DocMaxSideReject));
            else if (minS < thr.DocMinSideWarn)
                reasons.Add(MakeReason("doc_too_small", "warn", minS, thr.DocMinSideWarn));
            else if (maxS < thr.DocMaxSideWarn)
                reasons.Add(MakeReason("doc_too_small", "warn", maxS, thr.DocMaxSideWarn));
        }

        // --- Rule 2: blur (QualityNet v2 primary; 12-cell Reblur + Laplacian fallback) ---
        double? lap = photo?.LapVarNorm1000;
        double? pStd = photo?.PhotoStd;
        if (useQn)
        {
            double qnBr = qualityNet!.BlurRisk;
            double qnBp90 = qualityNet.BlurP90;
            if (qnBr >= thr.QnBlurReject)
                reasons.Add(MakeReason("blur", "reject", qnBr, thr.QnBlurReject));
            else if (qnBr >= thr.QnBlurWarn)
                reasons.Add(MakeReason("blur", "warn", qnBr, thr.QnBlurWarn));
            else if (qnBp90 >= thr.QnBlurP90Warn)
                reasons.Add(MakeReason("blur", "warn", qnBp90, thr.QnBlurP90Warn));
        }
        else
        {
            bool lapReliable = lap is not null && pStd is double ps && ps >= thr.BlurLapMinStd;
            if (phys.QReblurMedian is double qMed && qMed < thr.ReblurMedianReject)
                reasons.Add(MakeReason("blur", "reject", qMed, thr.ReblurMedianReject));
            else if (phys.QDirGap is double qDir && qDir >= thr.ReblurDirGapReject)
                reasons.Add(MakeReason("blur", "reject", qDir, thr.ReblurDirGapReject));
            else if (lapReliable && lap!.Value < thr.BlurLapReject)
                reasons.Add(MakeReason("blur", "reject", lap.Value, thr.BlurLapReject));
            else if (phys.Valid && phys.SupportCells <= thr.ReblurMinSupportReject)
                reasons.Add(MakeReason("blur", "reject", phys.SupportCells, thr.ReblurMinSupportReject));
            else if (phys.QReblurMedian is double qMedW && qMedW < thr.ReblurMedianWarn)
                reasons.Add(MakeReason("blur", "warn", qMedW, thr.ReblurMedianWarn));
            else if (phys.QReblurWorst2 is double qW2 && phys.SupportCells >= thr.ReblurWorst2MinSupport && qW2 < thr.ReblurWorst2Warn)
                reasons.Add(MakeReason("blur", "warn", qW2, thr.ReblurWorst2Warn));
            else if (phys.QDirGap is double qDirW && qDirW >= thr.ReblurDirGapWarn)
                reasons.Add(MakeReason("blur", "warn", qDirW, thr.ReblurDirGapWarn));
            else if (lapReliable && lap!.Value < thr.BlurLapWarn)
                reasons.Add(MakeReason("blur", "warn", lap.Value, thr.BlurLapWarn));
        }

        // --- Rule 3: too_dark ---
        double? pMed = photo?.PhotoMedian;
        double? p95 = photo?.PhotoP95;
        if (pMed is double pm && p95 is double p95v)
        {
            if (pm < thr.DarkMedianReject && p95v < thr.DarkP95Reject)
                reasons.Add(MakeReason("too_dark", "reject", pm, thr.DarkMedianReject));
            else if (pm < thr.DarkMedianWarn)
                reasons.Add(MakeReason("too_dark", "warn", pm, thr.DarkMedianWarn));
            else if (p95v < thr.DarkP95Warn)
                reasons.Add(MakeReason("too_dark", "warn", p95v, thr.DarkP95Warn));
        }

        // --- Rule 4: too_bright (gated by dynamic range to protect white-paper scans) ---
        double? b250 = photo?.PhotoBright250Frac;
        double? dyn = photo?.PhotoDynRange;
        if (b250 is double b250v && dyn is double dynv)
        {
            if (b250v > thr.Bright250FracReject && dynv < thr.BrightDynRangeReject)
                reasons.Add(MakeReason("too_bright", "reject", b250v, thr.Bright250FracReject));
            else if (b250v > thr.Bright250FracWarn && dynv < thr.BrightDynRangeWarn)
                reasons.Add(MakeReason("too_bright", "warn", b250v, thr.Bright250FracWarn));
        }

        // --- Rule 5: low_contrast ---
        if (dyn is double d && pStd is double s)
        {
            if (d < thr.LowContrastDynReject)
                reasons.Add(MakeReason("low_contrast", "reject", d, thr.LowContrastDynReject));
            else if (s < thr.LowContrastStdReject)
                reasons.Add(MakeReason("low_contrast", "reject", s, thr.LowContrastStdReject));
            else if (d < thr.LowContrastDynWarn)
                reasons.Add(MakeReason("low_contrast", "warn", d, thr.LowContrastDynWarn));
            else if (s < thr.LowContrastStdWarn)
                reasons.Add(MakeReason("low_contrast", "warn", s, thr.LowContrastStdWarn));
        }

        // --- Rule 6: low_doc_conf (reject < 0.35, warn < 0.75) ---
        if (docConf is double dconf)
        {
            if (dconf < thr.DocConfReject)
                reasons.Add(MakeReason("low_doc_conf", "reject", dconf, thr.DocConfReject));
            else if (dconf < thr.DocConfWarn)
                reasons.Add(MakeReason("low_doc_conf", "warn", dconf, thr.DocConfWarn));
        }

        // --- Rule 7: glare (warn-only; QualityNet v2 primary, localized clipping fallback) ---
        if (useQn)
        {
            double qnGr = qualityNet!.GlareRisk;
            double qnGmax = qualityNet.GlareMax;
            if (qnGr >= thr.QnGlareWarn)
                reasons.Add(MakeReason("glare", "warn", qnGr, thr.QnGlareWarn));
            else if (qnGmax >= thr.QnGlareMaxWarn)
                reasons.Add(MakeReason("glare", "warn", qnGmax, thr.QnGlareMaxWarn));
        }
        else
        {
            if (pMed is double pm2
                && pm2 < thr.GlareWhitePaperMedianGuard
                && phys.MaxCellClip250 is double mClip
                && mClip >= thr.GlareCellClipWarn)
            {
                reasons.Add(MakeReason("glare", "warn", mClip, thr.GlareCellClipWarn));
            }
            else if (phys.MaxCellBrightLoss is double mBloss && mBloss >= thr.GlareBrightLossWarn)
            {
                reasons.Add(MakeReason("glare", "warn", mBloss, thr.GlareBrightLossWarn));
            }
        }

        // --- Rule 8: extreme_perspective (warn-only) ---
        if (perspMaxAngleDev is double ang && ang > thr.PerspAngleDevWarn)
            reasons.Add(MakeReason("extreme_perspective", "warn", ang, thr.PerspAngleDevWarn));
        else if (perspOppEdgeRatio is double rat && rat > thr.PerspOppEdgeRatioWarn)
            reasons.Add(MakeReason("extreme_perspective", "warn", rat, thr.PerspOppEdgeRatioWarn));

        // --- Rule 9: doc_clipped (info-only, never elevates status to warn/reject) ---
        if (clippedEdges is int ce && ce > 0)
            reasons.Add(new QualityGateReason("doc_clipped", "info", ce, 1));

        string status = "pass";
        foreach (QualityGateReason r in reasons)
        {
            if (r.Severity == "reject")
            {
                status = "reject";
                break;
            }
            if (r.Severity == "warn")
            {
                status = "warn";
            }
        }

        return new QualityGateResult(
            Status: status,
            Mode: normMode,
            Stopped: normMode == "reject" && status == "reject",
            Reasons: reasons,
            Metrics: metrics);
    }

    /// <summary>
    /// Projects localized glare signals onto text fields and detects field-erasing specular spots.
    /// Runs after <see cref="TextFieldsDetector"/> without extra model calls:
    /// 1. Projects the 32x32 QualityNet glare map (<c>&gt;= 0.48</c>) and full-res saturation
    ///    (<c>gray &gt;= 248</c>, <c>&gt;= 0.25</c> when <c>photo_median &lt; 215</c>) onto detected text boxes.
    /// 2. Detects connected specular hotspots (<c>gray &gt;= max(235, photo_median + 35)</c>) inside
    ///    the inner document area (excluding outer 5% border and Face/CoatOfArms/Stamp):
    ///    - Strong hotspot confirmed by QualityNet (<c>frac &gt;= 0.003</c>, <c>diff &gt;= 45</c>, <c>qn &gt;= 0.45</c>)
    ///      warns even when glare erased a field completely so no text box was detected.
    ///    - Missing required field for <paramref name="docType"/> combined with either a localized hotspot
    ///      (<c>frac &gt;= 0.002</c>, <c>diff &gt;= 30</c>) or inner QualityNet glare peak (<c>&gt;= 0.45</c>)
    ///      warns and reports the missing field(s) in <see cref="QualityGateMetrics.GlareMissingFields"/>.
    /// Port of <c>apply_field_glare_check</c> in <c>document_processing/pipeline/quality_gate.py</c>.
    /// </summary>
    public static QualityGateResult? ApplyFieldGlareCheck(
        QualityGateResult? gateResult,
        Image? docImg,
        IReadOnlyList<Box>? boxes,
        float[]? glareMap = null,
        string? docType = null,
        QualityGateThresholds? thresholds = null)
    {
        if (gateResult is null || docImg is null || docImg.IsEmpty)
        {
            return gateResult;
        }

        int h = docImg.Height;
        int w = docImg.Width;
        if (h <= 0 || w <= 0)
        {
            return gateResult;
        }

        QualityGateThresholds thr = thresholds ?? QualityGateThresholds.Default;
        double? pMed = gateResult.Metrics.PhotoMedian;
        bool allowClip = pMed is double pm && pm < thr.FieldClipWhitePaperMedianGuard;

        byte[]? grayBuf = null;
        if (allowClip)
        {
            using Mat gray = ToGrayU8(docImg.Mat);
            grayBuf = new byte[h * w];
            for (int y = 0; y < h; y++)
            {
                System.Runtime.InteropServices.Marshal.Copy(gray.Ptr(y), grayBuf, y * w, w);
            }
        }

        bool hasGmap = glareMap is { Length: QualityNet.GridSize * QualityNet.GridSize };

        double scale = Math.Min(1.0, 512.0 / Math.Max(h, w));
        double maxFieldQn = 0.0;
        double maxFieldClip = 0.0;
        var glaredFields = new List<string>();
        var seenFields = new HashSet<string>(StringComparer.Ordinal);
        var detectedLabels = new HashSet<string>(StringComparer.Ordinal);
        var excludedRects = new List<(int X1, int Y1, int X2, int Y2)>();

        if (boxes is not null)
        {
            foreach (Box box in boxes)
            {
                string label = box.Label;
                if (string.IsNullOrEmpty(label))
                {
                    continue;
                }
                detectedLabels.Add(label);

                if (box.X2 <= box.X1 || box.Y2 <= box.Y1)
                {
                    continue;
                }

                if (SpecularExcludeLabels.Contains(label))
                {
                    int ex1 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.X1), 0, w - 1);
                    int ey1 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.Y1), 0, h - 1);
                    int ex2 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.X2), ex1 + 1, w);
                    int ey2 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.Y2), ey1 + 1, h);
                    excludedRects.Add((ex1, ey1, ex2, ey2));
                }

                if (NonTextFieldLabels.Contains(label))
                {
                    continue;
                }

                double qnVal = 0.0;
                if (hasGmap)
                {
                    int gx1 = Math.Clamp((int)Math.Floor(box.X1 * scale / 16.0), 0, 31);
                    int gy1 = Math.Clamp((int)Math.Floor(box.Y1 * scale / 16.0), 0, 31);
                    int gx2 = Math.Clamp((int)Math.Floor(Math.Max(box.X1, box.X2 - 1e-3) * scale / 16.0), gx1, 31);
                    int gy2 = Math.Clamp((int)Math.Floor(Math.Max(box.Y1, box.Y2 - 1e-3) * scale / 16.0), gy1, 31);
                    float cellMax = float.NegativeInfinity;
                    for (int gy = gy1; gy <= gy2; gy++)
                    {
                        int rowOff = gy * QualityNet.GridSize;
                        for (int gx = gx1; gx <= gx2; gx++)
                        {
                            float v = glareMap![rowOff + gx];
                            if (v > cellMax)
                            {
                                cellMax = v;
                            }
                        }
                    }
                    qnVal = cellMax;
                    if (qnVal > maxFieldQn)
                    {
                        maxFieldQn = qnVal;
                    }
                }

                double clipVal = 0.0;
                if (grayBuf is not null)
                {
                    int ix1 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.X1), 0, w - 1);
                    int iy1 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.Y1), 0, h - 1);
                    int ix2 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.X2), ix1 + 1, w);
                    int iy2 = Math.Clamp(PyNum.RoundHalfEvenToInt(box.Y2), iy1 + 1, h);
                    int pw = ix2 - ix1;
                    int ph = iy2 - iy1;
                    int patchSize = pw * ph;
                    if (patchSize > 0)
                    {
                        long satCount = 0;
                        for (int y = iy1; y < iy2; y++)
                        {
                            int rowOff = y * w;
                            for (int x = ix1; x < ix2; x++)
                            {
                                if (grayBuf[rowOff + x] >= 248)
                                {
                                    satCount++;
                                }
                            }
                        }
                        clipVal = (double)satCount / patchSize;
                        if (clipVal > maxFieldClip)
                        {
                            maxFieldClip = clipVal;
                        }
                    }
                }

                if (qnVal >= thr.QnFieldGlareWarn || clipVal >= thr.FieldClip248Warn)
                {
                    if (seenFields.Add(label))
                    {
                        glaredFields.Add(label);
                    }
                }
            }
        }

        // --- Step 2: Box-independent specular hotspot & inner QualityNet glare peak ---
        double spotFrac = 0.0;
        double spotQn = 0.0;
        double spotDiff = 0.0;
        if (grayBuf is not null && pMed is double pMedVal)
        {
            int my = Math.Max(1, PyNum.RoundHalfEvenToInt(h * 0.05));
            int mx = Math.Max(1, PyNum.RoundHalfEvenToInt(w * 0.05));
            if (h > 2 * my && w > 2 * mx)
            {
                double satThr = Math.Max(
                    thr.SpecularSpotMinGray,
                    pMedVal + thr.SpecularSpotMedianDelta);
                int satThrInt = (int)Math.Ceiling(satThr);
                var sat = new byte[h * w];
                if (satThrInt <= 255)
                {
                    int yEnd = h - my;
                    int xEnd = w - mx;
                    for (int y = my; y < yEnd; y++)
                    {
                        int rowOff = y * w;
                        for (int x = mx; x < xEnd; x++)
                        {
                            if (grayBuf[rowOff + x] >= satThrInt)
                            {
                                sat[rowOff + x] = 1;
                            }
                        }
                    }
                    for (int k = 0; k < excludedRects.Count; k++)
                    {
                        (int ex1, int ey1, int ex2, int ey2) = excludedRects[k];
                        for (int y = ey1; y < ey2; y++)
                        {
                            Array.Clear(sat, y * w + ex1, ex2 - ex1);
                        }
                    }

                    int bestArea = 0;
                    int bx = 0, by = 0, bw = 0, bh = 0;
                    Queue<int>? queue = null;
                    for (int y = my; y < yEnd; y++)
                    {
                        int rowOff = y * w;
                        for (int x = mx; x < xEnd; x++)
                        {
                            int startIdx = rowOff + x;
                            if (sat[startIdx] != 1)
                            {
                                continue;
                            }
                            queue ??= new Queue<int>();
                            sat[startIdx] = 2;
                            queue.Enqueue(startIdx);
                            int area = 0;
                            int minX = x, maxX = x, minY = y, maxY = y;
                            while (queue.Count > 0)
                            {
                                int curr = queue.Dequeue();
                                int cy = curr / w;
                                int cx = curr - cy * w;
                                area++;
                                if (cx < minX) minX = cx;
                                if (cx > maxX) maxX = cx;
                                if (cy < minY) minY = cy;
                                if (cy > maxY) maxY = cy;

                                int ny0 = cy > 0 ? cy - 1 : 0;
                                int ny1 = cy + 1 < h ? cy + 1 : h - 1;
                                int nx0 = cx > 0 ? cx - 1 : 0;
                                int nx1 = cx + 1 < w ? cx + 1 : w - 1;
                                for (int ny = ny0; ny <= ny1; ny++)
                                {
                                    int nRow = ny * w;
                                    for (int nx = nx0; nx <= nx1; nx++)
                                    {
                                        int nIdx = nRow + nx;
                                        if (sat[nIdx] == 1)
                                        {
                                            sat[nIdx] = 2;
                                            queue.Enqueue(nIdx);
                                        }
                                    }
                                }
                            }
                            if (area > bestArea)
                            {
                                bestArea = area;
                                bx = minX;
                                by = minY;
                                bw = maxX - minX + 1;
                                bh = maxY - minY + 1;
                            }
                        }
                    }

                    if (bestArea > 0)
                    {
                        spotFrac = (double)bestArea / ((double)h * w);
                        if (hasGmap)
                        {
                            int gx1 = Math.Clamp((int)Math.Floor(bx * scale / 16.0), 0, 31);
                            int gy1 = Math.Clamp((int)Math.Floor(by * scale / 16.0), 0, 31);
                            int gx2 = Math.Clamp((int)Math.Floor(Math.Max(bx, bx + bw - 1) * scale / 16.0), gx1, 31);
                            int gy2 = Math.Clamp((int)Math.Floor(Math.Max(by, by + bh - 1) * scale / 16.0), gy1, 31);
                            float cellMax = float.NegativeInfinity;
                            for (int gy = gy1; gy <= gy2; gy++)
                            {
                                int rowOff = gy * QualityNet.GridSize;
                                for (int gx = gx1; gx <= gx2; gx++)
                                {
                                    float v = glareMap![rowOff + gx];
                                    if (v > cellMax)
                                    {
                                        cellMax = v;
                                    }
                                }
                            }
                            spotQn = cellMax;
                        }

                        int px1 = Math.Max(0, bx - bw);
                        int py1 = Math.Max(0, by - bh);
                        int px2 = Math.Min(w, bx + 2 * bw);
                        int py2 = Math.Min(h, by + 2 * bh);
                        var bgHist = new long[256];
                        long bgCount = 0;
                        for (int y = py1; y < py2; y++)
                        {
                            int rowOff = y * w;
                            for (int x = px1; x < px2; x++)
                            {
                                int idx = rowOff + x;
                                if (sat[idx] == 0)
                                {
                                    bgHist[grayBuf[idx]]++;
                                    bgCount++;
                                }
                            }
                        }

                        long fgSum = 0;
                        long fgCount = 0;
                        int fgYEnd = by + bh;
                        int fgXEnd = bx + bw;
                        for (int y = by; y < fgYEnd; y++)
                        {
                            int rowOff = y * w;
                            for (int x = bx; x < fgXEnd; x++)
                            {
                                int idx = rowOff + x;
                                if (sat[idx] > 0)
                                {
                                    fgSum += grayBuf[idx];
                                    fgCount++;
                                }
                            }
                        }

                        if (bgCount > 0 && fgCount > 0)
                        {
                            spotDiff = (double)fgSum / fgCount - HistMedianU8(bgHist, bgCount);
                        }
                    }
                }
            }
        }

        double innerQnMax = 0.0;
        if (hasGmap)
        {
            int vh = Math.Clamp(PyNum.RoundHalfEvenToInt(h * scale / 16.0), 1, 32);
            int vw = Math.Clamp(PyNum.RoundHalfEvenToInt(w * scale / 16.0), 1, 32);
            int y0 = vh >= 6 ? 1 : 0;
            int y1 = vh >= 6 ? vh - 1 : vh;
            int x0 = vw >= 6 ? 1 : 0;
            int x1 = vw >= 6 ? vw - 1 : vw;
            for (int gy = y0; gy < y1; gy++)
            {
                double cyDoc = (gy + 0.5) * 16.0 / scale;
                int rowOff = gy * QualityNet.GridSize;
                for (int gx = x0; gx < x1; gx++)
                {
                    double cxDoc = (gx + 0.5) * 16.0 / scale;
                    bool excluded = false;
                    for (int k = 0; k < excludedRects.Count; k++)
                    {
                        (int ex1, int ey1, int ex2, int ey2) = excludedRects[k];
                        if (ex1 <= cxDoc && cxDoc <= ex2 && ey1 <= cyDoc && cyDoc <= ey2)
                        {
                            excluded = true;
                            break;
                        }
                    }
                    if (excluded)
                    {
                        continue;
                    }
                    double v = glareMap![rowOff + gx];
                    if (v > innerQnMax)
                    {
                        innerQnMax = v;
                    }
                }
            }
        }

        // --- Step 3: Missing required fields check ---
        string[] reqFields = RequiredFieldsForDocType(docType);
        var missingReq = new List<string>();
        foreach (string f in reqFields)
        {
            if (!detectedLabels.Contains(f))
            {
                missingReq.Add(f);
            }
        }

        bool strongSpotWarn =
            spotFrac >= thr.SpecularSpotFracWarn
            && spotDiff >= thr.SpecularSpotDiffWarn
            && spotQn >= thr.SpecularSpotQnWarn;
        bool missingFieldGlareWarn =
            missingReq.Count > 0
            && ((spotFrac >= thr.MissingFieldSpotFracWarn && spotDiff >= thr.MissingFieldSpotDiffWarn)
                || innerQnMax >= thr.MissingFieldInnerQnWarn);
        List<string> glareMissingFields = missingFieldGlareWarn ? [.. missingReq] : [];

        QualityGateMetrics newMetrics = gateResult.Metrics with
        {
            FieldGlareMax = hasGmap ? Ops.RoundHalfEven(maxFieldQn, 4) : null,
            FieldClip248Max = grayBuf is not null ? Ops.RoundHalfEven(maxFieldClip, 4) : null,
            GlaredFields = glaredFields,
            SpecularSpotFrac = grayBuf is not null ? Ops.RoundHalfEven(spotFrac, 5) : null,
            SpecularSpotQn = grayBuf is not null && hasGmap ? Ops.RoundHalfEven(spotQn, 4) : null,
            SpecularSpotDiff = grayBuf is not null ? Ops.RoundHalfEven(spotDiff, 1) : null,
            InnerGlareMax = hasGmap ? Ops.RoundHalfEven(innerQnMax, 4) : null,
            GlareMissingFields = glareMissingFields,
        };

        IReadOnlyList<QualityGateReason> newReasons = gateResult.Reasons;
        string newStatus = gateResult.Status;
        if (glaredFields.Count > 0 || strongSpotWarn || missingFieldGlareWarn)
        {
            bool hasGlare = false;
            foreach (QualityGateReason r in gateResult.Reasons)
            {
                if (r.Code == "glare")
                {
                    hasGlare = true;
                    break;
                }
            }
            if (!hasGlare)
            {
                var updated = new List<QualityGateReason>(gateResult.Reasons.Count + 1);
                updated.AddRange(gateResult.Reasons);
                if (glaredFields.Count > 0)
                {
                    if (maxFieldClip >= thr.FieldClip248Warn && maxFieldQn < thr.QnFieldGlareWarn)
                    {
                        updated.Add(MakeReason("glare", "warn", maxFieldClip, thr.FieldClip248Warn));
                    }
                    else
                    {
                        updated.Add(MakeReason("glare", "warn", maxFieldQn, thr.QnFieldGlareWarn));
                    }
                }
                else if (strongSpotWarn)
                {
                    updated.Add(MakeReason("glare", "warn", spotQn, thr.SpecularSpotQnWarn));
                }
                else if (innerQnMax >= thr.MissingFieldInnerQnWarn)
                {
                    updated.Add(MakeReason("glare", "warn", innerQnMax, thr.MissingFieldInnerQnWarn));
                }
                else
                {
                    updated.Add(MakeReason("glare", "warn", spotFrac, thr.MissingFieldSpotFracWarn));
                }
                newReasons = updated;
            }
            if (newStatus == "pass")
            {
                newStatus = "warn";
            }
        }

        return gateResult with
        {
            Status = newStatus,
            Reasons = newReasons,
            Metrics = newMetrics,
        };
    }

    private static string[] RequiredFieldsForDocType(string? docType)
    {
        if (string.IsNullOrEmpty(docType))
        {
            return [];
        }
        if (docType.StartsWith("INTPASSPORTADDR", StringComparison.Ordinal))
        {
            return [];
        }
        foreach ((string prefix, string[] fields) in RequiredFieldsByPrefix)
        {
            if (docType.StartsWith(prefix, StringComparison.Ordinal))
            {
                return fields;
            }
        }
        return [];
    }

    private static double HistMedianU8(long[] hist, long n)
    {
        if (n <= 0)
        {
            return 0.0;
        }
        long halfLo = (n - 1) / 2;
        long halfHi = n / 2;
        long acc = 0;
        int vLo = 0;
        int vHi = 0;
        bool foundLo = false;
        for (int b = 0; b < 256; b++)
        {
            acc += hist[b];
            if (!foundLo && acc > halfLo)
            {
                vLo = b;
                foundLo = true;
            }
            if (acc > halfHi)
            {
                vHi = b;
                break;
            }
        }
        return 0.5 * (vLo + vHi);
    }

    private static QualityGateReason MakeReason(string code, string severity, double value, double threshold) =>
        new(code, severity, Ops.RoundHalfEven(value, 4), Ops.RoundHalfEven(threshold, 4));

    private static (List<Point[]> QuadsRot, List<Point[]> QuadsOrig) ExtractQuads(
        IReadOnlyList<Point[]>? segm,
        IMap? preBordersGeom)
    {
        var quadsRot = new List<Point[]>();
        var quadsOrig = new List<Point[]>();
        if (segm is null || segm.Count == 0)
        {
            return (quadsRot, quadsOrig);
        }

        foreach (Point[] contour in segm)
        {
            if (contour is null || contour.Length < 4)
            {
                continue;
            }
            Point[]? q = Geometry.ExtractQuad(contour);
            if (q is null)
            {
                continue;
            }
            Point[]? qOrd = Geometry.OrderPoints(q);
            if (qOrd is null)
            {
                continue;
            }
            quadsRot.Add(qOrd);
            if (preBordersGeom is not null)
            {
                Point[]? qOrig = preBordersGeom.ToInput(qOrd);
                if (qOrig is { Length: 4 })
                {
                    Point[]? qOrigOrd = Geometry.OrderPoints(qOrig);
                    if (qOrigOrd is not null)
                    {
                        quadsOrig.Add(qOrigOrd);
                    }
                }
            }
        }
        return (quadsRot, quadsOrig);
    }

    private static (double MaxAngleDevDeg, double MaxOppEdgeRatio) QuadPerspectiveMetrics(Point[] quad)
    {
        Point[] q = Geometry.OrderPoints(quad) ?? quad;
        var edges = new double[4];
        for (int i = 0; i < 4; i++)
        {
            edges[i] = Geometry.Distance(q[i], q[(i + 1) % 4]);
        }

        const double eps = 1e-6;
        double r02 = Math.Max(edges[0] / Math.Max(edges[2], eps), edges[2] / Math.Max(edges[0], eps));
        double r13 = Math.Max(edges[1] / Math.Max(edges[3], eps), edges[3] / Math.Max(edges[1], eps));
        double oppEdgeRatio = Math.Max(r02, r13);

        double maxAngleDev = 0.0;
        for (int i = 0; i < 4; i++)
        {
            Point prev = q[(i + 3) % 4];
            Point curr = q[i];
            Point next = q[(i + 1) % 4];
            double ux = prev.X - curr.X;
            double uy = prev.Y - curr.Y;
            double vx = next.X - curr.X;
            double vy = next.Y - curr.Y;
            double nu = Math.Sqrt(ux * ux + uy * uy);
            double nv = Math.Sqrt(vx * vx + vy * vy);
            double angle;
            if (nu < eps || nv < eps)
            {
                angle = 0.0;
            }
            else
            {
                double cosA = Math.Clamp((ux * vx + uy * vy) / (nu * nv), -1.0, 1.0);
                angle = Math.Acos(cosA) * (180.0 / Math.PI);
            }
            double dev = Math.Abs(angle - 90.0);
            if (dev > maxAngleDev)
            {
                maxAngleDev = dev;
            }
        }

        return (maxAngleDev, oppEdgeRatio);
    }

    private static int ClippedEdgesCount(Point[] quad, int fw, int fh, double tolPx)
    {
        if (quad.Length != 4)
        {
            return 0;
        }
        int nEdges = 0;
        for (int i = 0; i < 4; i++)
        {
            double x1 = quad[i].X, y1 = quad[i].Y;
            double x2 = quad[(i + 1) % 4].X, y2 = quad[(i + 1) % 4].Y;
            bool sameBorder =
                (x1 <= tolPx && x2 <= tolPx)
                || (y1 <= tolPx && y2 <= tolPx)
                || (fw - x1 <= tolPx && fw - x2 <= tolPx)
                || (fh - y1 <= tolPx && fh - y2 <= tolPx);
            if (sameBorder)
            {
                nEdges++;
            }
        }
        return nEdges;
    }

    private static Mat ToGrayU8(Mat src)
    {
        Mat gray;
        if (src.Channels() == 1)
        {
            gray = src.Clone();
        }
        else if (src.Channels() == 4)
        {
            gray = new Mat();
            Cv2.CvtColor(src, gray, ColorConversionCodes.RGBA2GRAY);
        }
        else
        {
            gray = new Mat();
            Cv2.CvtColor(src, gray, ColorConversionCodes.RGB2GRAY);
        }

        if (gray.Depth() != MatType.CV_8U)
        {
            var u8 = new Mat();
            gray.ConvertTo(u8, MatType.CV_8U);
            gray.Dispose();
            return u8;
        }
        return gray;
    }

    private static Mat NormalizeGrayNoUpscale(Mat grayU8, int maxSide)
    {
        int h = grayU8.Rows;
        int w = grayU8.Cols;
        int m = Math.Max(h, w);
        if (m <= maxSide || m == 0)
        {
            return grayU8.Clone();
        }
        double scale = (double)maxSide / m;
        int nw = Math.Max(2, PyNum.RoundHalfEvenToInt(w * scale));
        int nh = Math.Max(2, PyNum.RoundHalfEvenToInt(h * scale));
        var dst = new Mat();
        Cv2.Resize(grayU8, dst, new Size(nw, nh), 0, 0, InterpolationFlags.Area);
        return dst;
    }

    private static Mat BinomialBlur5x5U8(Mat grayU8)
    {
        if (grayU8.Rows < 3 || grayU8.Cols < 3)
        {
            return grayU8.Clone();
        }
        using var k = Mat.FromPixelData(5, 1, MatType.CV_32F, Binomial5);
        var dst = new Mat();
        Cv2.SepFilter2D(grayU8, dst, MatType.CV_8U, k, k, borderType: BorderTypes.Replicate);
        return dst;
    }

    private static long[] ComputeHist256(Mat grayU8, out int nPx)
    {
        var hist = new long[256];
        int h = grayU8.Rows;
        int w = grayU8.Cols;
        nPx = h * w;
        var rowBuf = new byte[w];
        for (int y = 0; y < h; y++)
        {
            System.Runtime.InteropServices.Marshal.Copy(grayU8.Ptr(y), rowBuf, 0, w);
            for (int x = 0; x < w; x++)
            {
                hist[rowBuf[x]]++;
            }
        }
        return hist;
    }

    private static double HistPercentile(long[] cdf, int nPx, double q)
    {
        double pos = (q / 100.0) * (nPx - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        int vLo = SearchSortedLeft(cdf, lo + 1);
        if (hi == lo)
        {
            return vLo;
        }
        int vHi = SearchSortedLeft(cdf, hi + 1);
        return vLo + (pos - lo) * (vHi - vLo);
    }

    private static int SearchSortedLeft(long[] cdf, long target)
    {
        int lo = 0;
        int hi = cdf.Length;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (cdf[mid] < target)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        return Math.Min(lo, cdf.Length - 1);
    }

    private static (double P5, double P50, double P95, double Std, double Bright250) U8HistStats(Mat grayU8)
    {
        long[] hist = ComputeHist256(grayU8, out int nPx);
        if (nPx == 0)
        {
            return (0, 0, 0, 0, 0);
        }

        var cdf = new long[256];
        long acc = 0;
        double sum = 0.0;
        double sumSq = 0.0;
        long bright250Count = 0;
        for (int i = 0; i < 256; i++)
        {
            long h = hist[i];
            acc += h;
            cdf[i] = acc;
            sum += (double)h * i;
            sumSq += (double)h * i * i;
            if (i >= 250)
            {
                bright250Count += h;
            }
        }

        double p5 = HistPercentile(cdf, nPx, 5.0);
        double p50 = HistPercentile(cdf, nPx, 50.0);
        double p95 = HistPercentile(cdf, nPx, 95.0);
        double mean = sum / nPx;
        double varV = Math.Max(0.0, sumSq / nPx - mean * mean);
        double stdV = Math.Sqrt(varV);
        double bright250 = (double)bright250Count / nPx;
        return (p5, p50, p95, stdV, bright250);
    }

    private static (double P5, double P50, double P95, double Clip250, double Bright235) HistQuantiles(Mat grayU8)
    {
        long[] hist = ComputeHist256(grayU8, out int nPx);
        if (nPx == 0)
        {
            return (0, 0, 0, 0, 0);
        }

        var cdf = new long[256];
        long acc = 0;
        long clip250Count = 0;
        long bright235Count = 0;
        for (int i = 0; i < 256; i++)
        {
            long h = hist[i];
            acc += h;
            cdf[i] = acc;
            if (i >= 250) clip250Count += h;
            if (i >= 235) bright235Count += h;
        }

        return (
            HistPercentile(cdf, nPx, 5.0),
            HistPercentile(cdf, nPx, 50.0),
            HistPercentile(cdf, nPx, 95.0),
            (double)clip250Count / nPx,
            (double)bright235Count / nPx);
    }
}
