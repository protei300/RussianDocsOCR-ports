using System.Text;
using System.Text.Json;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Postprocess;
using RussianDocs.DocumentProcessing.Tensors;
using ImgPoint = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Registration;

/// <summary>
/// Stamp OCR v4 (or fallback v3): reads a 32-px-high BGR line crop and returns a CTC <c>[T, C]</c> probability matrix.
/// Port of <c>service/ml/registration/ocr.py</c>.
/// </summary>
public sealed class StampOcr : IDisposable
{
    public string Alphabet { get; }
    private readonly Session _session;

    public StampOcr(string modelDir, int threads = 2)
    {
        string cfgPath = Path.Combine(modelDir, "model.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(cfgPath));
        Alphabet = doc.RootElement.GetProperty("Outputs")[0].GetProperty("Alphabet").GetString()
            ?? throw new InvalidDataException($"registration: {cfgPath} missing Outputs[0].Alphabet");
        _session = new Session(Path.Combine(modelDir, "model.onnx"), Device.Cpu, threads);
    }

    /// <summary>Prefers <c>OCR/stamp_v4/ONNX</c>, falling back to <c>OCR/stamp_v3/ONNX</c>.</summary>
    public static string? ResolveModelDir(string modelsRoot)
    {
        foreach (string sub in new[] { "stamp_v4", "stamp_v3" })
        {
            string dir = Path.Combine(modelsRoot, "document_processing", "models", "OCR", sub, "ONNX");
            if (File.Exists(Path.Combine(dir, "model.onnx")) && File.Exists(Path.Combine(dir, "model.json")))
            {
                return dir;
            }
        }
        return null;
    }

    public static bool IsAvailable(string modelsRoot) => ResolveModelDir(modelsRoot) is not null;

    public static StampOcr? OpenOrNull(string modelsRoot, int threads = 2)
    {
        string? dir = ResolveModelDir(modelsRoot);
        return dir is not null ? new StampOcr(dir, threads) : null;
    }

    /// <summary>
    /// Resizes BGR <paramref name="patch"/> using PIL-exact separable bilinear resampling to 32 px height (width &lt;= 1024)
    /// and returns <c>[T, C]</c> float32 CTC probabilities.
    /// </summary>
    public NdArray Probs(Image patch)
    {
        int h = patch.Height;
        int w = patch.Width;
        int targetW = Math.Min(1024, Math.Max(1, (int)((long)w * 32L / Math.Max(1, h))));
        byte[] resizedBgr = PilBilinearResizeU8(patch.Mat, targetW, 32);
        NdArray input = NdArray.FromUInt8(resizedBgr, 1, 32, targetW, 3);
        NdArray output = _session.Run([input])[0];
        if (output.Shape.Length == 3 && output.Shape[0] == 1)
        {
            return NdArray.FromFloat32(output.AsFloat32().ToArray(), output.Shape[1], output.Shape[2]);
        }
        return output;
    }

    /// <summary>Greedy CTC decode (column 0 is blank, column i &gt; 0 maps to <c>Alphabet[i - 1]</c>).</summary>
    public string GreedyDecode(NdArray probs)
    {
        int tSteps = probs.Shape[0];
        int classes = probs.Shape[1];
        ReadOnlySpan<float> data = probs.AsFloat32();
        var sb = new StringBuilder();
        int prev = -1;
        for (int t = 0; t < tSteps; t++)
        {
            int b = t * classes;
            int bestIdx = 0;
            float bestVal = data[b];
            for (int c = 1; c < classes; c++)
            {
                float v = data[b + c];
                if (v > bestVal)
                {
                    bestVal = v;
                    bestIdx = c;
                }
            }
            if (bestIdx != prev && bestIdx != 0 && bestIdx - 1 < Alphabet.Length)
            {
                sb.Append(Alphabet[bestIdx - 1]);
            }
            prev = bestIdx;
        }
        return sb.ToString();
    }

    /// <summary>Reads one BGR line patch directly to text via greedy CTC decoding.</summary>
    public string ReadLine(Image patch) => GreedyDecode(Probs(patch));

    /// <summary>
    /// Orders corners as top-left, top-right, bottom-right, bottom-left of the line.
    /// Port of <c>service/ml/registration/ocr.py::line_order</c>.
    /// </summary>
    public static IReadOnlyList<ImgPoint> LineOrder(IReadOnlyList<ImgPoint> quad, bool horizontal = false)
    {
        ImgPoint[] q = [quad[0], quad[1], quad[2], quad[3]];
        double fdx = q[1].X - q[0].X, fdy = q[1].Y - q[0].Y;
        double sdx = q[2].X - q[1].X, sdy = q[2].Y - q[1].Y;
        double fLen = Math.Sqrt(fdx * fdx + fdy * fdy);
        double sLen = Math.Sqrt(sdx * sdx + sdy * sdy);
        bool swap = horizontal
            ? Math.Abs(fdx) / Math.Max(1e-12, fLen) < Math.Abs(sdx) / Math.Max(1e-12, sLen)
            : fLen < sLen;
        if (swap)
        {
            q = [q[1], q[2], q[3], q[0]];
        }
        if (q[1].X < q[0].X)
        {
            q = [q[2], q[3], q[0], q[1]];
        }
        return q;
    }

    /// <summary>
    /// Upright patch of a field box, grown by <paramref name="px"/> of its height along the line and <paramref name="py"/> across it.
    /// Port of <c>service/ml/registration/ocr.py::crop</c>.
    /// </summary>
    public static Image? CropField(
        Image bgr,
        IReadOnlyList<ImgPoint> quad,
        double px = 0.3,
        double py = 0.15,
        bool horizontal = false)
    {
        IReadOnlyList<ImgPoint> q = LineOrder(quad, horizontal);
        double w = Math.Sqrt(Math.Pow(q[1].X - q[0].X, 2) + Math.Pow(q[1].Y - q[0].Y, 2));
        double h = Math.Sqrt(Math.Pow(q[3].X - q[0].X, 2) + Math.Pow(q[3].Y - q[0].Y, 2));
        if (w < 2.0 || h < 2.0)
        {
            return null;
        }
        double ang = Math.Atan2(q[1].Y - q[0].Y, q[1].X - q[0].X);
        double cx = (q[0].X + q[1].X + q[2].X + q[3].X) * 0.25;
        double cy = (q[0].Y + q[1].Y + q[2].Y + q[3].Y) * 0.25;
        var box = new ObbBox
        {
            Cx = cx,
            Cy = cy,
            W = w + 2.0 * px * h,
            H = h * (1.0 + 2.0 * py),
            Angle = ang,
            Conf = 1.0,
            Cls = 0,
            Label = "",
        };
        Image patch = AddressLinesDetector.CropRotated(bgr, box);
        if (patch.IsEmpty)
        {
            patch.Dispose();
            return null;
        }
        return patch;
    }

    /// <summary>
    /// Exact Pillow <c>Image.BILINEAR</c> (separable triangle filter with support = max(1, scale))
    /// on a 3-channel uint8 Mat. Matches <c>PIL.Image.resize(..., Image.BILINEAR)</c> within &lt;= 1 LSB.
    /// </summary>
    internal static byte[] PilBilinearResizeU8(Mat src, int dstW, int dstH)
    {
        int srcH = src.Rows;
        int srcW = src.Cols;
        const int c = 3;
        var raw = new byte[srcH * srcW * c];
        int rowBytes = srcW * c;
        for (int y = 0; y < srcH; y++)
        {
            System.Runtime.InteropServices.Marshal.Copy(src.Ptr(y), raw, y * rowBytes, rowBytes);
        }

        // Horizontal pass: srcH x srcW -> srcH x dstW (float)
        var tmp = new float[srcH * dstW * c];
        double scaleX = (double)srcW / dstW;
        double filterScaleX = Math.Max(1.0, scaleX);
        double supportX = filterScaleX;
        var xBounds = new int[dstW * 2];
        var xWeights = new float[dstW][];
        for (int x = 0; x < dstW; x++)
        {
            double center = (x + 0.5) * scaleX;
            int xmin = Math.Max(0, (int)Math.Floor(center - supportX));
            int xmax = Math.Min(srcW, (int)Math.Ceiling(center + supportX));
            xBounds[x * 2] = xmin;
            xBounds[x * 2 + 1] = xmax;
            int count = Math.Max(1, xmax - xmin);
            var w = new float[count];
            double sum = 0.0;
            for (int i = 0; i < count; i++)
            {
                double dist = Math.Abs((xmin + i + 0.5 - center) / filterScaleX);
                double wt = dist < 1.0 ? 1.0 - dist : 0.0;
                w[i] = (float)wt;
                sum += wt;
            }
            if (sum > 0.0)
            {
                float inv = (float)(1.0 / sum);
                for (int i = 0; i < count; i++) w[i] *= inv;
            }
            xWeights[x] = w;
        }

        for (int y = 0; y < srcH; y++)
        {
            int srcRow = y * srcW * c;
            int dstRow = y * dstW * c;
            for (int x = 0; x < dstW; x++)
            {
                int xmin = xBounds[x * 2];
                int xmax = xBounds[x * 2 + 1];
                float[] w = xWeights[x];
                float r0 = 0f, r1 = 0f, r2 = 0f;
                int k = 0;
                for (int sx = xmin; sx < xmax; sx++)
                {
                    float wt = w[k++];
                    int off = srcRow + sx * c;
                    r0 += raw[off] * wt;
                    r1 += raw[off + 1] * wt;
                    r2 += raw[off + 2] * wt;
                }
                int doff = dstRow + x * c;
                tmp[doff] = r0;
                tmp[doff + 1] = r1;
                tmp[doff + 2] = r2;
            }
        }

        // Vertical pass: srcH x dstW -> dstH x dstW (uint8)
        var outBuf = new byte[dstH * dstW * c];
        double scaleY = (double)srcH / dstH;
        double filterScaleY = Math.Max(1.0, scaleY);
        double supportY = filterScaleY;
        for (int y = 0; y < dstH; y++)
        {
            double center = (y + 0.5) * scaleY;
            int ymin = Math.Max(0, (int)Math.Floor(center - supportY));
            int ymax = Math.Min(srcH, (int)Math.Ceiling(center + supportY));
            int count = Math.Max(1, ymax - ymin);
            var wy = new float[count];
            double sum = 0.0;
            for (int i = 0; i < count; i++)
            {
                double dist = Math.Abs((ymin + i + 0.5 - center) / filterScaleY);
                double wt = dist < 1.0 ? 1.0 - dist : 0.0;
                wy[i] = (float)wt;
                sum += wt;
            }
            if (sum > 0.0)
            {
                float inv = (float)(1.0 / sum);
                for (int i = 0; i < count; i++) wy[i] *= inv;
            }
            int outRow = y * dstW * c;
            for (int x = 0; x < dstW; x++)
            {
                float r0 = 0f, r1 = 0f, r2 = 0f;
                int k = 0;
                for (int sy = ymin; sy < ymax; sy++)
                {
                    float wt = wy[k++];
                    int off = (sy * dstW + x) * c;
                    r0 += tmp[off] * wt;
                    r1 += tmp[off + 1] * wt;
                    r2 += tmp[off + 2] * wt;
                }
                int doff = outRow + x * c;
                outBuf[doff] = (byte)Math.Clamp((int)(r0 + 0.5f), 0, 255);
                outBuf[doff + 1] = (byte)Math.Clamp((int)(r1 + 0.5f), 0, 255);
                outBuf[doff + 2] = (byte)Math.Clamp((int)(r2 + 0.5f), 0, 255);
            }
        }
        return outBuf;
    }

    public void Dispose() => _session.Dispose();
}
