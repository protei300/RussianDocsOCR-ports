using System.Text;
using System.Text.RegularExpressions;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Tensors;

namespace RussianDocs.DocumentProcessing.Pipeline;

/// <summary>
/// Targeted dual-script OCR resolvers for fields that mix Latin and Cyrillic.
///
/// <para>
/// Direct port of <c>document_processing/pipeline/mixed_script.py</c>:
/// <list type="number">
///   <item>
///     <description>
///       <c>BIRTHCERT</c> <c>Licence_number</c> (<c>&lt;ROMAN&gt;-&lt;CYR2&gt; [№] &lt;6 digits&gt;</c>):
///       locates the hyphen peak <c>t*</c> in the Cyrillic softmax, crops only the short left prefix
///       for <c>OCRLatin</c> (CTC Viterbi over <c>I..XXXIX</c> with <c>I &lt;- {I, 1, L, |}</c>
///       aliases), and decodes the 2-letter Cyrillic suffix directly on <c>P_cyr[t*+1:]</c> via
///       5-state backward CTC Viterbi.
///     </description>
///   </item>
///   <item>
///     <description>
///       <c>STS</c> front/back fields: <c>Body_number</c>, <c>Chassis_number</c>,
///       <c>Type_approval</c>, plus post-join quote-run and <c>ООО</c> digit-zero cleanup
///       (<see cref="CleanStsOcrField"/>).
///     </description>
///   </item>
/// </list>
/// </para>
/// </summary>
public static class MixedScript
{
    /// <summary>Cyrillic uppercase alphabet used for the 2-letter birth-certificate series suffix.</summary>
    public const string RusLetters = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ";

    private const double NegInf = -1e30;
    public const double DefaultEps = 1e-7;

    private static readonly string[] RomanTable;
    private static readonly int[][] RomanExt;
    private static readonly bool[][] RomanSkip;
    private static readonly int[] RomanEnd1;
    private static readonly int[] RomanEnd2;

    /// <summary>Statutory ZAGS birth-certificate series covering Roman numerals <c>I..XXXIX</c>.</summary>
    public static IReadOnlyList<string> Roman1To39 => RomanTable;

    private static readonly Regex WhitespaceRe =
        new(@"\s+", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex TaTcRe =
        new(@"\ATC\s*RU\s*([CE]-.+)\z", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex TaGenRe =
        new(@"\A([A-Z0-9]{2,5})\s*RU\s*([CE]-.+)\z", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex TaEaesPrefixRe =
        new(@"\AEA[3E9B8S]C\z", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex NonCyrUpperRe =
        new(@"[^А-ЯЁ]", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex StsDquoteRunRe =
        new(@"""{2,}", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    // Single unsplit word with leading + trailing quote runs and interior quote(s):
    // BiLSTM boundary hallucination on unsplit '<PREFIX> "<NAME>"'.
    private static readonly Regex StsUnsplitQuotedRe =
        new(@"\A""{2,}([^""\s]+)""+([^""\s]+)""{2,}\z", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex StsTrailingDquoteRunRe =
        new(@"""{2,}\z", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex StsLeadingDquoteRunRe =
        new(@"\A""{2,}", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    // Cyrillic capital О (\u041E) vs ASCII digit zero (0).
    private static readonly Regex StsOooTokenRe =
        new(@"(?<!\S)[\u041E0]{3}(?!\S)", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex StsOooBeforeQuoteRe =
        new(@"(?<!\S)[\u041E0]{3}(?=\s+"")", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    static MixedScript()
    {
        const int count = 39;
        RomanTable = new string[count];
        RomanExt = new int[count][];
        RomanSkip = new bool[count][];
        RomanEnd1 = new int[count];
        RomanEnd2 = new int[count];

        for (int i = 0; i < count; i++)
        {
            string roman = IntToRoman(i + 1);
            RomanTable[i] = roman;

            int length = 2 * roman.Length + 1;
            var ext = new int[length];
            var skip = new bool[length];
            ext[0] = 0;
            int pos = 1;
            foreach (char ch in roman)
            {
                ext[pos++] = ch switch
                {
                    'I' => 1,
                    'V' => 2,
                    'X' => 3,
                    _ => throw new InvalidOperationException($"Unexpected Roman symbol '{ch}'"),
                };
                ext[pos++] = 0;
            }
            for (int s = 2; s < length; s++)
            {
                if (ext[s] != 0 && ext[s] != ext[s - 2])
                {
                    skip[s] = true;
                }
            }

            RomanExt[i] = ext;
            RomanSkip[i] = skip;
            RomanEnd1[i] = length - 1;
            RomanEnd2[i] = length - 2;
        }
    }

    private static string IntToRoman(int n)
    {
        (int Val, string Sym)[] vals =
        [
            (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
            (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
        ];
        var sb = new StringBuilder();
        foreach ((int v, string s) in vals)
        {
            while (n >= v)
            {
                sb.Append(s);
                n -= v;
            }
        }
        return sb.ToString();
    }

    /// <summary>
    /// Computes per-timestep regret log-probabilities: <c>log(clip(probs, eps, 1.0)) - rowMax</c>,
    /// subtracting the maximum over ALL <c>C</c> classes before any column slicing.
    /// </summary>
    public static double[,] MakeRegretLogp(double[,] probs, double eps = DefaultEps)
    {
        int tLen = probs.GetLength(0);
        int classes = probs.GetLength(1);
        var lp = new double[tLen, classes];
        for (int t = 0; t < tLen; t++)
        {
            double rowMax = double.NegativeInfinity;
            for (int c = 0; c < classes; c++)
            {
                double v = probs[t, c];
                if (v < eps)
                {
                    v = eps;
                }
                else if (v > 1.0)
                {
                    v = 1.0;
                }
                double logv = Math.Log(v);
                lp[t, c] = logv;
                if (logv > rowMax)
                {
                    rowMax = logv;
                }
            }
            for (int c = 0; c < classes; c++)
            {
                lp[t, c] -= rowMax;
            }
        }
        return lp;
    }

    /// <summary>Best Roman numeral in <c>I..XXXIX</c> over <c>[T, 4]</c> regret log-probs <c>[blank, I, V, X]</c>.</summary>
    public static string RomanCtcViterbi(double[,] logp4)
    {
        int tLen = logp4.GetLength(0);
        if (tLen == 0)
        {
            return "";
        }

        int n = RomanTable.Length;
        int bestIdx = 0;
        double bestScore = double.NegativeInfinity;

        for (int i = 0; i < n; i++)
        {
            int[] ext = RomanExt[i];
            bool[] skip = RomanSkip[i];
            int sLen = ext.Length;

            var prev = new double[sLen];
            var cur = new double[sLen];
            Array.Fill(prev, NegInf);
            prev[0] = logp4[0, ext[0]];
            prev[1] = logp4[0, ext[1]];

            for (int t = 1; t < tLen; t++)
            {
                for (int s = 0; s < sLen; s++)
                {
                    double best = prev[s];
                    if (s >= 1 && prev[s - 1] > best)
                    {
                        best = prev[s - 1];
                    }
                    if (skip[s] && prev[s - 2] > best)
                    {
                        best = prev[s - 2];
                    }
                    cur[s] = best + logp4[t, ext[s]];
                }
                (prev, cur) = (cur, prev);
            }

            double score = Math.Max(prev[RomanEnd1[i]], prev[RomanEnd2[i]]);
            if (i == 0 || score > bestScore)
            {
                bestScore = score;
                bestIdx = i;
            }
        }

        return bestScore > NegInf / 2.0 ? RomanTable[bestIdx] : "";
    }

    /// <summary>Exact 5-state backward CTC Viterbi for the best 2-letter string over <c>[0..T)</c>.</summary>
    public static string CtcBest2CharSuffix(double[] lpB, double[,] lpC, string chars = RusLetters)
    {
        int tLen = lpC.GetLength(0);
        int kLen = lpC.GetLength(1);
        if (tLen < 2 || kLen == 0 || lpB.Length < tLen || chars.Length < kLen)
        {
            return "";
        }

        double b2 = NegInf;
        var c2 = new double[kLen];
        Array.Fill(c2, NegInf);
        double b1 = NegInf;
        int b1C2 = -1;
        var c1 = new double[kLen];
        Array.Fill(c1, NegInf);
        var c1C2 = new int[kLen];
        Array.Fill(c1C2, -1);
        double b0 = NegInf;
        int b0I1 = -1;
        int b0I2 = -1;

        var nc2 = new double[kLen];
        var nc1 = new double[kLen];
        var nc1C2 = new int[kLen];

        for (int t = tLen - 1; t >= 0; t--)
        {
            double lb = lpB[t];
            if (t == tLen - 1)
            {
                b2 = lb;
                for (int k = 0; k < kLen; k++)
                {
                    c2[k] = lpC[t, k];
                }
            }
            else
            {
                double nb2 = lb + b2;
                for (int k = 0; k < kLen; k++)
                {
                    nc2[k] = lpC[t, k] + Math.Max(c2[k], b2);
                }

                int top1Idx = Argmax(c2);
                double top1Val = c2[top1Idx];
                double nb1;
                int nb1C2;
                if (b1 >= top1Val)
                {
                    nb1 = lb + b1;
                    nb1C2 = b1C2;
                }
                else
                {
                    nb1 = lb + top1Val;
                    nb1C2 = top1Idx;
                }

                double old = c2[top1Idx];
                c2[top1Idx] = NegInf;
                int top2Idx = Argmax(c2);
                double top2Val = c2[top2Idx];
                c2[top1Idx] = old;

                for (int k = 0; k < kLen; k++)
                {
                    double altVal = k == top1Idx ? top2Val : top1Val;
                    int altIdx = k == top1Idx ? top2Idx : top1Idx;

                    double bestV = c1[k];
                    int bestK = c1C2[k];

                    if (b1 > bestV)
                    {
                        bestV = b1;
                        bestK = b1C2;
                    }
                    if (altVal > bestV)
                    {
                        bestV = altVal;
                        bestK = altIdx;
                    }

                    nc1[k] = lpC[t, k] + bestV;
                    nc1C2[k] = bestK;
                }

                int bestC1Idx = Argmax(c1);
                double bestC1Val = c1[bestC1Idx];
                double nb0;
                int nb0I1, nb0I2;
                if (b0 >= bestC1Val)
                {
                    nb0 = lb + b0;
                    nb0I1 = b0I1;
                    nb0I2 = b0I2;
                }
                else
                {
                    nb0 = lb + bestC1Val;
                    nb0I1 = bestC1Idx;
                    nb0I2 = c1C2[bestC1Idx];
                }

                b2 = nb2;
                (c2, nc2) = (nc2, c2);
                b1 = nb1;
                b1C2 = nb1C2;
                (c1, nc1) = (nc1, c1);
                (c1C2, nc1C2) = (nc1C2, c1C2);
                b0 = nb0;
                b0I1 = nb0I1;
                b0I2 = nb0I2;
            }
        }

        int bestC1Now = Argmax(c1);
        double score;
        int i1, i2;
        if (b0 >= c1[bestC1Now])
        {
            score = b0;
            i1 = b0I1;
            i2 = b0I2;
        }
        else
        {
            score = c1[bestC1Now];
            i1 = bestC1Now;
            i2 = c1C2[bestC1Now];
        }

        if (i1 >= 0 && i2 >= 0 && score > NegInf / 2.0)
        {
            return $"{chars[i1]}{chars[i2]}";
        }
        return "";
    }

    /// <summary>
    /// Decodes a birth-certificate <c>&lt;ROMAN&gt;-&lt;CYR2&gt;</c> word patch.
    /// Returns <c>(decodedText, fired)</c>; when no hyphen peak &gt;= <paramref name="minHyphenProb"/>
    /// is present or either half fails to decode, returns <c>(fallbackText, false)</c>.
    /// </summary>
    public static (string Text, bool Fired) DecodeBirthcertSeries(
        Image? wordPatch,
        IOcrReader ocrCyr,
        IOcrReader ocrLat,
        string fallbackText,
        double pad = 0.03,
        double minHyphenProb = 0.01)
    {
        IReadOnlyList<string> cyrAlpha = ocrCyr.Alphabet;
        IReadOnlyList<string> latAlpha = ocrLat.Alphabet;

        int cyrHyphenAlpha = IndexOfSymbol(cyrAlpha, "-");
        int latI = IndexOfSymbol(latAlpha, "I");
        int latV = IndexOfSymbol(latAlpha, "V");
        int latX = IndexOfSymbol(latAlpha, "X");
        if (cyrHyphenAlpha < 0 || latI < 0 || latV < 0 || latX < 0)
        {
            return (fallbackText, false);
        }
        if (wordPatch is null || wordPatch.IsEmpty || wordPatch.Width < 8)
        {
            return (fallbackText, false);
        }

        double[,] pc = ExtractProbs2D(ocrCyr.PredictProbs(wordPatch));
        int tLen = pc.GetLength(0);
        int cCyr = pc.GetLength(1);
        if (tLen < 3)
        {
            return (fallbackText, false);
        }

        int hyphenIdx = cyrHyphenAlpha + 1;
        if (hyphenIdx >= cCyr)
        {
            return (fallbackText, false);
        }

        int tStar = 1;
        double maxHyphen = pc[1, hyphenIdx];
        for (int t = 2; t < tLen - 1; t++)
        {
            double v = pc[t, hyphenIdx];
            if (v > maxHyphen)
            {
                maxHyphen = v;
                tStar = t;
            }
        }
        if (maxHyphen < minHyphenProb)
        {
            return (fallbackText, false);
        }

        int w = wordPatch.Width;
        int xStar = PyNum.RoundHalfEvenToInt((tStar + 0.5) / tLen * w);
        int xL = Math.Max(2, Math.Min(w - 2, PyNum.RoundHalfEvenToInt(xStar + pad * w)));

        double[,] pl;
        using (Image cropL = Crop.ClampedCrop(wordPatch, 0, 0, xL, wordPatch.Height))
        {
            pl = ExtractProbs2D(ocrLat.PredictProbs(cropL));
        }

        int tLat = pl.GetLength(0);
        int cLat = pl.GetLength(1);
        if (tLat == 0 || latI + 1 >= cLat || latV + 1 >= cLat || latX + 1 >= cLat)
        {
            return (fallbackText, false);
        }

        double[,] lpL = MakeRegretLogp(pl);
        var iCandidates = new List<int>(4) { latI + 1 };
        foreach (string alias in new[] { "1", "L", "|" })
        {
            int aliasIdx = IndexOfSymbol(latAlpha, alias);
            if (aliasIdx >= 0 && aliasIdx + 1 < cLat)
            {
                iCandidates.Add(aliasIdx + 1);
            }
        }

        var lp4 = new double[tLat, 4];
        for (int t = 0; t < tLat; t++)
        {
            lp4[t, 0] = lpL[t, 0];
            double bestI = lpL[t, iCandidates[0]];
            for (int j = 1; j < iCandidates.Count; j++)
            {
                double cand = lpL[t, iCandidates[j]];
                if (cand > bestI)
                {
                    bestI = cand;
                }
            }
            lp4[t, 1] = bestI;
            lp4[t, 2] = lpL[t, latV + 1];
            lp4[t, 3] = lpL[t, latX + 1];
        }

        string roman = RomanCtcViterbi(lp4);
        if (roman.Length == 0)
        {
            return (fallbackText, false);
        }

        var rusChars = new StringBuilder(RusLetters.Length);
        var rusIdx = new List<int>(RusLetters.Length);
        foreach (char c in RusLetters)
        {
            int idx = IndexOfSymbol(cyrAlpha, c.ToString());
            if (idx >= 0 && idx + 1 < cCyr)
            {
                rusChars.Append(c);
                rusIdx.Add(idx + 1);
            }
        }

        int tTail = tLen - (tStar + 1);
        var pcTail = new double[tTail, cCyr];
        for (int t = 0; t < tTail; t++)
        {
            int srcT = tStar + 1 + t;
            for (int c = 0; c < cCyr; c++)
            {
                pcTail[t, c] = pc[srcT, c];
            }
        }

        double[,] lpC = MakeRegretLogp(pcTail);
        var lpB = new double[tTail];
        var lpRus = new double[tTail, rusIdx.Count];
        for (int t = 0; t < tTail; t++)
        {
            lpB[t] = lpC[t, 0];
            for (int k = 0; k < rusIdx.Count; k++)
            {
                lpRus[t, k] = lpC[t, rusIdx[k]];
            }
        }

        string cyr2 = CtcBest2CharSuffix(lpB, lpRus, rusChars.ToString());
        if (cyr2.Length == 0)
        {
            return (fallbackText, false);
        }
        return ($"{roman}-{cyr2}", true);
    }

    /// <summary>Drops the middle <c>№</c> misread token when words are <c>[series, noise, 5+digits]</c>.</summary>
    public static List<string> DropBirthcertNumSign(List<string> words, bool seriesFired)
    {
        if (!seriesFired || words.Count != 3)
        {
            return words;
        }
        string mid = words[1].Trim();
        string num = words[2].Trim();
        if (IsAllDigits(num) && num.Length >= 5 && mid.Length <= 2 && (!IsAllDigits(mid) || mid.Length == 1))
        {
            return [words[0], words[2]];
        }
        return words;
    }

    // ---------------------------------------------------------------------------
    // STS mixed-script helpers (Body_number, Chassis_number, Type_approval)
    // ---------------------------------------------------------------------------

    /// <summary>True if Cyrillic OCR reads an STS absence marker (<c>ОТСУТСТВУЕТ</c>, etc.).</summary>
    public static bool LooksLikeAbsentCyr(string? text)
    {
        string t = WhitespaceRe.Replace((text ?? "").ToUpperInvariant(), " ").Trim();
        if (t.Length == 0)
        {
            return false;
        }
        if (t.Contains("ОТСУТСТВ", StringComparison.Ordinal)
            || t is "НЕТ" or "Б/Н" or "БН" or "НЕ УСТАНОВЛЕНО" or "НЕ УСТАНОВЛЕН")
        {
            return true;
        }
        if (t.Length >= 8 && Levenshtein(t, "ОТСУТСТВУЕТ") <= 3)
        {
            return true;
        }
        return false;
    }

    /// <summary>Triggers on Latin-routed <c>Body_number</c> to check whether it is Cyrillic <c>ОТСУТСТВУЕТ</c>.</summary>
    public static bool LooksLikeAbsentLat(string? text)
    {
        string t = WhitespaceRe.Replace((text ?? "").ToUpperInvariant(), "");
        if (t.Length < 6)
        {
            return false;
        }
        string tNo0 = t.Replace('0', 'O');
        return !HasAnyDigit(tNo0);
    }

    /// <summary>Falls back to <c>OCRCyrillic</c> only when Latin <c>Body_number</c> has no digits.</summary>
    public static string ResolveStsBodyNumber(string latText, IReadOnlyList<Image>? patches, IOcrReader ocrCyr)
    {
        if (patches is null || patches.Count == 0 || !LooksLikeAbsentLat(latText))
        {
            return latText;
        }
        var parts = new List<string>(patches.Count);
        foreach (Image p in patches)
        {
            string w = ocrCyr.FixErrors("Body_number", ocrCyr.Predict(p));
            if (!string.IsNullOrEmpty(w))
            {
                parts.Add(w);
            }
        }
        string cyrText = string.Join(" ", parts).Trim();
        return LooksLikeAbsentCyr(cyrText) ? cyrText : latText;
    }

    /// <summary>Falls back to <c>OCRLatin</c> when Cyrillic <c>Chassis_number</c> is not an absence word.</summary>
    public static string ResolveStsChassisNumber(string cyrText, IReadOnlyList<Image>? patches, IOcrReader ocrLat)
    {
        string t = (cyrText ?? "").Trim();
        if (patches is null || patches.Count == 0 || t.Length == 0 || LooksLikeAbsentCyr(t))
        {
            return cyrText;
        }
        bool hasDigit = HasAnyDigit(t);
        if (!(hasDigit || t.Length >= 6))
        {
            return cyrText;
        }
        var parts = new List<string>(patches.Count);
        foreach (Image p in patches)
        {
            string w = ocrLat.FixErrors("Chassis_number", ocrLat.Predict(p));
            if (!string.IsNullOrEmpty(w))
            {
                parts.Add(w);
            }
        }
        string latText = string.Join(" ", parts).Trim();
        return HasAnyDigit(latText) ? latText : cyrText;
    }

    /// <summary>Fixes the Cyrillic <c>ТС</c> / <c>ЕАЭС</c> prefix on unsplit Latin <c>Type_approval</c>.</summary>
    public static string ResolveStsTypeApproval(string latText, IReadOnlyList<Image>? patches, IOcrReader ocrCyr)
    {
        string t = (latText ?? "").Trim();
        if (t.Length == 0)
        {
            return latText;
        }
        Match m = TaTcRe.Match(t);
        if (m.Success)
        {
            return $"ТС RU {m.Groups[1].Value}";
        }
        m = TaGenRe.Match(t);
        if (!m.Success || patches is null || patches.Count == 0)
        {
            return latText;
        }

        string prefixLat = m.Groups[1].Value;
        string body = m.Groups[2].Value;
        Image? p0 = patches[0];
        if (p0 is null || p0.IsEmpty || p0.Width < 16)
        {
            return latText;
        }

        int leftWidth = Math.Max(8, PyNum.RoundHalfEvenToInt(0.28 * p0.Width));
        string rawLeft;
        using (Image left = Crop.ClampedCrop(p0, 0, 0, leftWidth, p0.Height))
        {
            rawLeft = ocrCyr.Predict(left) ?? "";
        }

        string cyrLeft = NonCyrUpperRe.Replace(rawLeft.ToUpperInvariant(), "");
        if (cyrLeft.Length > 0)
        {
            string head4 = cyrLeft.Length > 4 ? cyrLeft[..4] : cyrLeft;
            if (cyrLeft.Contains("ЕАЭС", StringComparison.Ordinal)
                || (cyrLeft.Length >= 3 && Levenshtein(head4, "ЕАЭС") <= 1))
            {
                return $"ЕАЭС RU {body}";
            }
            if (cyrLeft.StartsWith("ТС", StringComparison.Ordinal))
            {
                return $"ТС RU {body}";
            }
        }

        if (TaEaesPrefixRe.IsMatch(prefixLat))
        {
            return $"ЕАЭС RU {body}";
        }
        return latText;
    }

    // ---------------------------------------------------------------------------
    // STS CTC quote-run & legal-form cleanup (pure post-join string helper)
    // ---------------------------------------------------------------------------

    /// <summary>
    /// Cleans STS CTC quote-run oscillations and <c>ООО</c> digit-zero confusions.
    /// Scoped to STS documents only (must not run before BIRTHCERT ruler cleanup).
    /// </summary>
    public static string CleanStsOcrField(string fieldName, string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return text;
        }

        if (string.Equals(fieldName, "Issue_date", StringComparison.Ordinal))
        {
            if (text.IndexOf('"') >= 0)
            {
                return WhitespaceRe.Replace(text.Replace('"', ' '), " ").Trim();
            }
            return text;
        }

        string[] rawWords = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (rawWords.Length == 0)
        {
            return text;
        }

        var cleaned = new string[rawWords.Length];
        for (int i = 0; i < rawWords.Length; i++)
        {
            string w = rawWords[i];
            Match m = StsUnsplitQuotedRe.Match(w);
            cleaned[i] = m.Success
                ? $"{m.Groups[1].Value} \"{m.Groups[2].Value}\""
                : StsDquoteRunRe.Replace(w, "\"");
        }

        // Merge inner boundary when adjacent raw words BOTH carried facing quote runs
        // (multi-word quoted legal name split by WordsDetector).
        for (int i = 0; i < rawWords.Length - 1; i++)
        {
            if (StsTrailingDquoteRunRe.IsMatch(rawWords[i])
                && StsLeadingDquoteRunRe.IsMatch(rawWords[i + 1])
                && cleaned[i].EndsWith("\"", StringComparison.Ordinal)
                && cleaned[i + 1].StartsWith("\"", StringComparison.Ordinal)
                && cleaned[i].Length > 1
                && cleaned[i + 1].Length > 1)
            {
                cleaned[i] = cleaned[i][..^1];
                cleaned[i + 1] = cleaned[i + 1][1..];
            }
        }

        string output = string.Join(" ", cleaned);
        if (string.Equals(fieldName, "Last_name_ru", StringComparison.Ordinal))
        {
            output = StsOooTokenRe.Replace(output,
                m => m.Value.IndexOf('0') >= 0 ? "\u041E\u041E\u041E" : m.Value);
        }
        else if (string.Equals(fieldName, "Special_marks", StringComparison.Ordinal))
        {
            output = StsOooBeforeQuoteRe.Replace(output,
                m => m.Value.IndexOf('0') >= 0 ? "\u041E\u041E\u041E" : m.Value);
        }
        return WhitespaceRe.Replace(output, " ").Trim();
    }

    // ---------------------------------------------------------------------------
    // Internal helpers
    // ---------------------------------------------------------------------------

    private static int Argmax(double[] values)
    {
        int bestIdx = 0;
        double bestVal = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestVal)
            {
                bestVal = values[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static int IndexOfSymbol(IReadOnlyList<string> alphabet, string symbol)
    {
        for (int i = 0; i < alphabet.Count; i++)
        {
            if (string.Equals(alphabet[i], symbol, StringComparison.Ordinal))
            {
                return i;
            }
        }
        return -1;
    }

    private static bool IsAllDigits(string s)
    {
        if (s.Length == 0)
        {
            return false;
        }
        foreach (char c in s)
        {
            if (!char.IsDigit(c))
            {
                return false;
            }
        }
        return true;
    }

    private static bool HasAnyDigit(string s)
    {
        foreach (char c in s)
        {
            if (char.IsDigit(c))
            {
                return true;
            }
        }
        return false;
    }

    private static int Levenshtein(string a, string b)
    {
        if (string.Equals(a, b, StringComparison.Ordinal))
        {
            return 0;
        }
        if (a.Length == 0)
        {
            return b.Length;
        }
        if (b.Length == 0)
        {
            return a.Length;
        }
        var prev = new int[b.Length + 1];
        for (int j = 0; j <= b.Length; j++)
        {
            prev[j] = j;
        }
        var cur = new int[b.Length + 1];
        for (int i = 0; i < a.Length; i++)
        {
            cur[0] = i + 1;
            char ca = a[i];
            for (int j = 0; j < b.Length; j++)
            {
                int cost = ca == b[j] ? 0 : 1;
                cur[j + 1] = Math.Min(Math.Min(prev[j + 1] + 1, cur[j] + 1), prev[j] + cost);
            }
            (prev, cur) = (cur, prev);
        }
        return prev[b.Length];
    }

    private static double[,] ExtractProbs2D(NdArray array)
    {
        int[] shape = array.Shape;
        int tLen, classes;
        if (shape.Length == 3)
        {
            if (shape[0] <= 0)
            {
                return new double[0, 0];
            }
            tLen = shape[1];
            classes = shape[2];
        }
        else if (shape.Length == 2)
        {
            tLen = shape[0];
            classes = shape[1];
        }
        else
        {
            throw new InvalidDataException(
                $"mixed_script: expected [T,C] or [1,T,C] OCR probs, got {NdArray.Describe(shape)}");
        }

        var probs = new double[tLen, classes];
        if (tLen == 0 || classes == 0)
        {
            return probs;
        }

        if (array.Dtype == Dtype.Float32)
        {
            ReadOnlySpan<float> src = array.AsFloat32();
            for (int t = 0; t < tLen; t++)
            {
                int rowOffset = t * classes;
                for (int c = 0; c < classes; c++)
                {
                    probs[t, c] = src[rowOffset + c];
                }
            }
        }
        else if (array.Dtype == Dtype.Float64)
        {
            ReadOnlySpan<double> src = array.AsFloat64();
            for (int t = 0; t < tLen; t++)
            {
                int rowOffset = t * classes;
                for (int c = 0; c < classes; c++)
                {
                    probs[t, c] = src[rowOffset + c];
                }
            }
        }
        else
        {
            throw new InvalidDataException(
                $"mixed_script: expected Float32 or Float64 OCR probs, got {array.Dtype}");
        }
        return probs;
    }
}
