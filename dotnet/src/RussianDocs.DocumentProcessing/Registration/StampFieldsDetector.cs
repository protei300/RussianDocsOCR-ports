using System.Runtime.InteropServices;
using System.Text.Json;
using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Inference;
using RussianDocs.DocumentProcessing.Tensors;
using ImgPoint = RussianDocs.DocumentProcessing.Imaging.Point;

namespace RussianDocs.DocumentProcessing.Registration;

public sealed record StampFieldBox(string Field, double Conf, IReadOnlyList<ImgPoint> Quad);

/// <summary>
/// YOLO-OBB detector for 7-class printed and handwritten registration stamp fields.
/// Port of <c>service/ml/registration/fields_net.py</c>.
///
/// <para>Input is an upright stamp in BGR. Raw output is <c>[1, 4 + numClasses + 1, anchors]</c> without embedded NMS.</para>
/// </summary>
public sealed class StampFieldsDetector : IDisposable
{
    public static readonly IReadOnlyList<string> ClassesList =
        ["date", "addr_line", "house", "korp", "flat", "code", "issuer_line"];

    public static readonly IReadOnlyList<string> LegacyClassesList =
        ["date", "addr_line", "house", "korp", "flat"];

    public IReadOnlyList<string> Classes { get; }
    public double Conf { get; }
    public double Overlap { get; }
    public int InputSize { get; }
    private readonly Session _session;

    public StampFieldsDetector(
        string modelPath,
        Device device = Device.Cpu,
        int threads = 2,
        double? confOverride = null,
        double? overlapOverride = null,
        int? sizeOverride = null)
    {
        IReadOnlyList<string> cfgClasses = ClassesList;
        int cfgSize = 640;
        double cfgConf = 0.4;
        double cfgOverlap = 0.7;

        string? dir = Path.GetDirectoryName(modelPath);
        string cfgPath = Path.Combine(dir ?? "", "model.json");
        if (File.Exists(cfgPath))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(cfgPath));
            JsonElement root = doc.RootElement;
            if (root.TryGetProperty("Outputs", out JsonElement outputs) && outputs.GetArrayLength() > 0)
            {
                JsonElement outCfg = outputs[0];
                if (outCfg.TryGetProperty("Labels", out JsonElement labelsEl))
                {
                    string[] labels = [.. labelsEl.EnumerateArray().Select(e => e.GetString() ?? "")];
                    if (!labels.SequenceEqual(ClassesList) && !labels.SequenceEqual(LegacyClassesList))
                    {
                        throw new InvalidDataException(
                            $"registration: unexpected StampFields labels [{string.Join(", ", labels)}]");
                    }
                    cfgClasses = labels;
                }
                if (outCfg.TryGetProperty("Confidence", out JsonElement cEl))
                {
                    cfgConf = cEl.GetDouble();
                }
                else if (outCfg.TryGetProperty("CLS", out JsonElement clsEl))
                {
                    cfgConf = clsEl.GetDouble();
                }
                if (outCfg.TryGetProperty("Overlap", out JsonElement oEl))
                {
                    cfgOverlap = oEl.GetDouble();
                }
                else if (outCfg.TryGetProperty("IOU", out JsonElement iouEl))
                {
                    cfgOverlap = iouEl.GetDouble();
                }
            }
            if (root.TryGetProperty("Inputs", out JsonElement inputs) &&
                inputs.GetArrayLength() > 0 &&
                inputs[0].TryGetProperty("Shape", out JsonElement shapeEl) &&
                shapeEl.GetArrayLength() > 0)
            {
                cfgSize = shapeEl[0].GetInt32();
            }
        }

        Classes = cfgClasses;
        InputSize = sizeOverride ?? cfgSize;
        Conf = confOverride ?? cfgConf;
        Overlap = overlapOverride ?? cfgOverlap;
        _session = new Session(modelPath, device, threads);
    }

    public static string DefaultModelPath(string modelsRoot) =>
        Path.Combine(modelsRoot, "document_processing", "models", "StampFields", "ONNX", "model.onnx");

    public static bool IsAvailable(string modelsRoot)
    {
        string path = DefaultModelPath(modelsRoot);
        string dir = Path.GetDirectoryName(path) ?? "";
        return File.Exists(path) && File.Exists(Path.Combine(dir, "model.json"));
    }

    public static StampFieldsDetector? OpenOrNull(string modelsRoot, Device device = Device.Cpu, int threads = 2) =>
        IsAvailable(modelsRoot) ? new StampFieldsDetector(DefaultModelPath(modelsRoot), device, threads) : null;

    /// <summary>Detects oriented stamp fields on an upright BGR stamp image.</summary>
    public List<StampFieldBox> Predict(Image bgr)
    {
        (NdArray tensor, double ratio, int padLeft, int padTop) = Prepare(bgr);
        NdArray raw = _session.Run([tensor])[0];
        int[] shape = raw.Shape;
        int nClasses = Classes.Count;
        if (shape.Length != 3 || shape[0] != 1 || shape[1] != 4 + nClasses + 1)
        {
            throw new InvalidDataException(
                $"registration: expected [1, {4 + nClasses + 1}, A] OBB output, got [{string.Join(", ", shape)}]");
        }

        int anchors = shape[2];
        ReadOnlySpan<float> data = raw.AsFloat32();

        var perClassIdx = new List<int>[nClasses];
        var perClassScore = new List<double>[nClasses];
        for (int c = 0; c < nClasses; c++)
        {
            perClassIdx[c] = [];
            perClassScore[c] = [];
        }

        for (int a = 0; a < anchors; a++)
        {
            int bestCls = 0;
            double bestScore = data[4 * anchors + a];
            for (int c = 1; c < nClasses; c++)
            {
                double s = data[(4 + c) * anchors + a];
                if (s > bestScore)
                {
                    bestScore = s;
                    bestCls = c;
                }
            }
            if (bestScore > Conf)
            {
                perClassIdx[bestCls].Add(a);
                perClassScore[bestCls].Add(bestScore);
            }
        }

        var result = new List<StampFieldBox>();
        int angleRow = (4 + nClasses) * anchors;
        for (int cls = 0; cls < nClasses; cls++)
        {
            List<int> idxs = perClassIdx[cls];
            if (idxs.Count == 0)
            {
                continue;
            }
            int m = idxs.Count;
            var boxes = new double[m][];
            for (int k = 0; k < m; k++)
            {
                int a = idxs[k];
                boxes[k] =
                [
                    data[0 * anchors + a],
                    data[1 * anchors + a],
                    data[2 * anchors + a],
                    data[3 * anchors + a],
                    data[angleRow + a],
                ];
            }
            double[] scores = perClassScore[cls].ToArray();
            List<int> kept = RotatedNms(boxes, scores, Overlap);
            foreach (int k in kept)
            {
                double[] b = boxes[k];
                double cx = (b[0] - padLeft) / ratio;
                double cy = (b[1] - padTop) / ratio;
                double bw = b[2] / ratio;
                double bh = b[3] / ratio;
                result.Add(new StampFieldBox(
                    Classes[cls],
                    scores[k],
                    XywhrToCorners(cx, cy, bw, bh, b[4])));
            }
        }

        return result
            .OrderBy(box => box.Quad.Average(p => p.Y))
            .ThenBy(box => box.Quad.Average(p => p.X))
            .ToList();
    }

    private (NdArray Tensor, double Ratio, int PadLeft, int PadTop) Prepare(Image bgr)
    {
        int h = bgr.Height;
        int w = bgr.Width;
        double ratio = Math.Min(1.0, (double)InputSize / Math.Max(h, w));
        int nw = PyNum.RoundHalfEvenToInt(w * ratio);
        int nh = PyNum.RoundHalfEvenToInt(h * ratio);

        var rgb = new Mat();
        Cv2.CvtColor(bgr.Mat, rgb, ColorConversionCodes.BGR2RGB);

        Mat resized;
        if (nw != w || nh != h)
        {
            resized = new Mat();
            Cv2.Resize(rgb, resized, new Size(nw, nh), 0, 0, InterpolationFlags.Linear);
            rgb.Dispose();
        }
        else
        {
            resized = rgb;
        }

        int left = PyNum.RoundHalfEvenToInt((InputSize - nw) / 2.0 - 0.1);
        int top = PyNum.RoundHalfEvenToInt((InputSize - nh) / 2.0 - 0.1);
        int right = InputSize - nw - left;
        int bottom = InputSize - nh - top;

        using (resized)
        using (var padded = new Mat())
        {
            Cv2.CopyMakeBorder(
                resized, padded,
                top, bottom, left, right,
                BorderTypes.Constant,
                new Scalar(114, 114, 114));

            int plane = InputSize * InputSize;
            var pixels = new byte[plane * 3];
            int rowBytes = InputSize * 3;
            for (int y = 0; y < InputSize; y++)
            {
                System.Runtime.InteropServices.Marshal.Copy(padded.Ptr(y), pixels, y * rowBytes, rowBytes);
            }

            var floats = new float[3 * plane];
            const float inv255 = 1f / 255f;
            int pIdx = 0;
            for (int i = 0; i < plane; i++)
            {
                floats[i] = pixels[pIdx] * inv255;
                floats[plane + i] = pixels[pIdx + 1] * inv255;
                floats[2 * plane + i] = pixels[pIdx + 2] * inv255;
                pIdx += 3;
            }
            return (NdArray.FromFloat32(floats, 1, 3, InputSize, InputSize), ratio, left, top);
        }
    }

    private static double ProbIou(double[] b1, double[] b2)
    {
        const double eps = 1e-7;
        double a1 = b1[2] * b1[2] / 12.0;
        double bb1 = b1[3] * b1[3] / 12.0;
        double c1 = Math.Cos(b1[4]), s1 = Math.Sin(b1[4]);
        double aa1 = a1 * c1 * c1 + bb1 * s1 * s1;
        double b11 = a1 * s1 * s1 + bb1 * c1 * c1;
        double cc1 = (a1 - bb1) * c1 * s1;

        double a2 = b2[2] * b2[2] / 12.0;
        double bb2 = b2[3] * b2[3] / 12.0;
        double c2 = Math.Cos(b2[4]), s2 = Math.Sin(b2[4]);
        double aa2 = a2 * c2 * c2 + bb2 * s2 * s2;
        double b22 = a2 * s2 * s2 + bb2 * c2 * c2;
        double cc2 = (a2 - bb2) * c2 * s2;

        double aSum = aa1 + aa2;
        double bSum = b11 + b22;
        double cSum = cc1 + cc2;
        double dx = b1[0] - b2[0];
        double dy = b1[1] - b2[1];
        double det = aSum * bSum - cSum * cSum;
        double t1 = (aSum * dy * dy + bSum * dx * dx) / (det + eps) * 0.25;
        double t2 = -cSum * dx * dy / (det + eps) * 0.5;
        double det1 = Math.Max(aa1 * b11 - cc1 * cc1, 0.0);
        double det2 = Math.Max(aa2 * b22 - cc2 * cc2, 0.0);
        double t3 = Math.Log(det / (4.0 * Math.Sqrt(det1 * det2) + eps) + eps) * 0.5;
        double dist = Math.Clamp(t1 + t2 + t3, eps, 100.0);
        return 1.0 - Math.Sqrt(1.0 - Math.Exp(-dist) + eps);
    }

    private static List<int> RotatedNms(double[][] boxes, double[] scores, double threshold)
    {
        int[] order = Enumerable.Range(0, boxes.Length)
            .OrderByDescending(i => scores[i])
            .ThenBy(i => i)
            .ToArray();
        var kept = new List<int>(order.Length);
        for (int pos = 0; pos < order.Length; pos++)
        {
            int cur = order[pos];
            bool suppressed = false;
            for (int prevPos = 0; prevPos < pos; prevPos++)
            {
                if (ProbIou(boxes[order[prevPos]], boxes[cur]) >= threshold)
                {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed)
            {
                kept.Add(cur);
            }
        }
        return kept;
    }

    private static ImgPoint[] XywhrToCorners(double cx, double cy, double w, double h, double r)
    {
        double c = Math.Cos(r), s = Math.Sin(r);
        double v1x = w / 2.0 * c, v1y = w / 2.0 * s;
        double v2x = -h / 2.0 * s, v2y = h / 2.0 * c;
        return
        [
            new ImgPoint(cx + v1x + v2x, cy + v1y + v2y),
            new ImgPoint(cx + v1x - v2x, cy + v1y - v2y),
            new ImgPoint(cx - v1x - v2x, cy - v1y - v2y),
            new ImgPoint(cx - v1x + v2x, cy - v1y + v2y),
        ];
    }

    public void Dispose() => _session.Dispose();
}
