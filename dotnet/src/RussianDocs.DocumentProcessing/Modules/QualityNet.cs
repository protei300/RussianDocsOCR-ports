using System.Text.Json.Serialization;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Config;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Tensors;

namespace RussianDocs.DocumentProcessing.Modules;

/// <summary>Calibrated scalar outputs of <see cref="QualityNet"/> for one document image.</summary>
public sealed record QualityNetResult(
    bool Valid,
    double BlurRisk,
    double GlareRisk,
    double BlurP50,
    double BlurP90,
    double GlareMax,
    double GlareP95,
    int InfoCells,
    [property: JsonIgnore] float[]? GlareMap = null)
{
    public static QualityNetResult Invalid { get; } = new(false, 0, 0, 0, 0, 0, 0, 0);
}

/// <summary>
/// Compact aspect-preserving multi-head QualityNet v2 (0.82 MB FP32 ONNX).
///
/// <para>
/// Evaluates the cropped/rectified document image (RGB uint8) for optical blur and specular glare,
/// strictly without upscaling small documents or squashing aspect ratios. Port of
/// <c>document_processing/pipeline_modules/quality_net/quality_net.py</c>.
/// </para>
///
/// <para>
/// Contract (shared identically across Python, Go, .NET, Kotlin/JVM, Android):
/// input <c>float32 [1, 3, 512, 512]</c> RGB in <c>[0, 1]</c>, top-left zero-padded after
/// <c>INTER_AREA</c> downscale only when <c>max(h, w) &gt; 512</c>; outputs
/// <c>spatial_map [1, 3, 32, 32]</c> (<c>[info_mask, blur_map, glare_map]</c>) and
/// <c>global_risk [1, 2]</c> (<c>[blur_risk, glare_risk]</c>).
/// </para>
/// </summary>
public sealed class QualityNet : IDisposable
{
    public const string ModelKey = "QualityNet";
    public const int InputSize = 512;
    public const int GridSize = 32;
    public const float InfoCellMin = 0.18f;

    private readonly Session _session;
    private readonly int _spatialIdx;
    private readonly int _globalIdx;

    internal QualityNet(string modelPath, Device device = Device.Cpu, int threads = 2)
    {
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"QualityNet model not found: {modelPath}", modelPath);
        }

        _session = new Session(modelPath, device, threads);
        int sIdx = Array.IndexOf(_session.OutputNames, "spatial_map");
        int gIdx = Array.IndexOf(_session.OutputNames, "global_risk");
        _spatialIdx = sIdx >= 0 ? sIdx : 0;
        _globalIdx = gIdx >= 0 ? gIdx : 1;
    }

    /// <summary>
    /// Resolves <c>QualityNet/ONNX/model.onnx</c> via <paramref name="paths"/> (falling back to
    /// <c>document_processing/models/QualityNet/ONNX/model.onnx</c> when <c>models_path.yaml</c>
    /// has no <c>QualityNet</c> entry). Returns <c>null</c> when the weight file is absent so older
    /// weight sets (e.g. <c>models-v19</c>) continue to run cleanly using the physics fallback.
    /// </summary>
    public static QualityNet? OpenOrNull(
        string root,
        IReadOnlyDictionary<string, string> paths,
        Device device,
        int threads)
    {
        string modelPath = paths.ContainsKey(ModelKey)
            ? Path.Combine(ModelPaths.Resolve(root, paths, ModelKey), "ONNX", "model.onnx")
            : Path.Combine(root, "document_processing", "models", ModelKey, "ONNX", "model.onnx");

        return File.Exists(modelPath) ? new QualityNet(modelPath, device, threads) : null;
    }

    /// <summary>
    /// Aspect-preserving <c>512x512</c> preprocessing without upscaling.
    /// </summary>
    internal static (NdArray Tensor, bool[] ValidGrid) Preprocess(Image docImg)
    {
        Mat src = docImg.Mat;
        Mat rgb;
        bool ownRgb = false;
        if (src.Channels() == 1)
        {
            rgb = new Mat();
            Cv2.CvtColor(src, rgb, ColorConversionCodes.GRAY2RGB);
            ownRgb = true;
        }
        else if (src.Channels() == 4)
        {
            rgb = new Mat();
            Cv2.CvtColor(src, rgb, ColorConversionCodes.RGBA2RGB);
            ownRgb = true;
        }
        else
        {
            rgb = src;
        }

        Mat rgbU8 = rgb;
        bool ownU8 = false;
        Mat resized = rgbU8;
        bool ownResized = false;
        try
        {
            if (rgb.Depth() != MatType.CV_8U)
            {
                rgbU8 = new Mat();
                rgb.ConvertTo(rgbU8, MatType.CV_8U);
                ownU8 = true;
            }

            int h = rgbU8.Rows;
            int w = rgbU8.Cols;
            int m = Math.Max(h, w);
            int nh;
            int nw;
            if (m > InputSize)
            {
                double scale = (double)InputSize / m;
                nw = Math.Max(2, PyNum.RoundHalfEvenToInt(w * scale));
                nh = Math.Max(2, PyNum.RoundHalfEvenToInt(h * scale));
                resized = new Mat();
                Cv2.Resize(rgbU8, resized, new Size(nw, nh), 0, 0, InterpolationFlags.Area);
                ownResized = true;
            }
            else
            {
                nh = h;
                nw = w;
                resized = rgbU8;
            }

            var data = new float[3 * InputSize * InputSize];
            const int plane = InputSize * InputSize;
            int copyH = Math.Min(nh, InputSize);
            int copyW = Math.Min(nw, InputSize);
            int rowBytes = copyW * 3;
            var rowBuf = new byte[rowBytes];

            for (int y = 0; y < copyH; y++)
            {
                Marshal.Copy(resized.Ptr(y), rowBuf, 0, rowBytes);
                int dstRow = y * InputSize;
                for (int x = 0; x < copyW; x++)
                {
                    int s = x * 3;
                    data[dstRow + x] = rowBuf[s] / 255f;
                    data[plane + dstRow + x] = rowBuf[s + 1] / 255f;
                    data[2 * plane + dstRow + x] = rowBuf[s + 2] / 255f;
                }
            }

            var valid = new bool[GridSize * GridSize];
            int vh = Math.Clamp((nh + 8) / 16, 1, GridSize);
            int vw = Math.Clamp((nw + 8) / 16, 1, GridSize);
            for (int r = 0; r < vh; r++)
            {
                int row = r * GridSize;
                for (int c = 0; c < vw; c++)
                {
                    valid[row + c] = true;
                }
            }

            return (NdArray.FromFloat32(data, 1, 3, InputSize, InputSize), valid);
        }
        finally
        {
            if (ownResized) resized.Dispose();
            if (ownU8) rgbU8.Dispose();
            if (ownRgb) rgb.Dispose();
        }
    }

    /// <summary>Summarizes raw ONNX tensors into calibrated scalar quality metrics.</summary>
    internal static QualityNetResult Summarize(NdArray spatialMap, NdArray globalRisk, bool[] validGrid)
    {
        const int cells = GridSize * GridSize;
        ReadOnlySpan<float> spatial = spatialMap.AsFloat32();
        ReadOnlySpan<float> global = globalRisk.AsFloat32();
        if (spatial.Length < 3 * cells || global.Length < 2 || validGrid.Length < cells)
        {
            return QualityNetResult.Invalid;
        }

        ReadOnlySpan<float> info = spatial.Slice(0, cells);
        ReadOnlySpan<float> bmap = spatial.Slice(cells, cells);
        ReadOnlySpan<float> gmap = spatial.Slice(2 * cells, cells);

        var bVals = new List<double>(cells);
        var gVals = new List<double>(cells);
        for (int i = 0; i < cells; i++)
        {
            if (validGrid[i] && info[i] >= InfoCellMin)
            {
                bVals.Add(bmap[i]);
                gVals.Add(gmap[i]);
            }
        }

        if (bVals.Count < 4)
        {
            bVals.Clear();
            gVals.Clear();
            for (int i = 0; i < cells; i++)
            {
                if (validGrid[i])
                {
                    bVals.Add(bmap[i]);
                    gVals.Add(gmap[i]);
                }
            }
        }

        if (bVals.Count == 0)
        {
            return QualityNetResult.Invalid;
        }

        bVals.Sort();
        gVals.Sort();

        return new QualityNetResult(
            Valid: true,
            BlurRisk: Ops.RoundHalfEven(global[0], 4),
            GlareRisk: Ops.RoundHalfEven(global[1], 4),
            BlurP50: Ops.RoundHalfEven(Percentile(bVals, 50.0), 4),
            BlurP90: Ops.RoundHalfEven(Percentile(bVals, 90.0), 4),
            GlareMax: Ops.RoundHalfEven(gVals[^1], 4),
            GlareP95: Ops.RoundHalfEven(Percentile(gVals, 95.0), 4),
            InfoCells: bVals.Count,
            GlareMap: gmap.ToArray());
    }

    /// <summary>Evaluates a rectified RGB document image for blur and glare.</summary>
    public QualityNetResult Predict(Image? docImg)
    {
        if (docImg is null || docImg.IsEmpty)
        {
            return QualityNetResult.Invalid;
        }

        (NdArray tensor, bool[] valid) = Preprocess(docImg);
        NdArray[] outputs = _session.Run([tensor]);
        if (outputs.Length <= Math.Max(_spatialIdx, _globalIdx))
        {
            return QualityNetResult.Invalid;
        }
        return Summarize(outputs[_spatialIdx], outputs[_globalIdx], valid);
    }

    internal static double Percentile(IReadOnlyList<double> sorted, double q)
    {
        int n = sorted.Count;
        if (n == 0)
        {
            return 0.0;
        }
        if (n == 1)
        {
            return sorted[0];
        }
        double pos = (q / 100.0) * (n - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        if (lo == hi)
        {
            return sorted[lo];
        }
        return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
    }

    public void Dispose() => _session.Dispose();
}
