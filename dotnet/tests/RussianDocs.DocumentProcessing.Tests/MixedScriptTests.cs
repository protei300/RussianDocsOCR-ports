using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Tensors;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// Unit tests for dual-script OCR resolvers, STS quote/ООО cleanup, STS <c>Last_name_ru</c> word
/// splitting, and two-page spread doc-type detection (no ONNX models required). Mirrors
/// <c>tests/test_mixed_script_ocr.py</c>.
/// </summary>
[TestFixture]
public class MixedScriptTests
{
    private sealed class StubOcrReader : IOcrReader
    {
        private readonly string _text;
        private readonly Func<Image, NdArray>? _probsFactory;

        public StubOcrReader(string text, IReadOnlyList<string>? alphabet = null,
            Func<Image, NdArray>? probsFactory = null)
        {
            _text = text;
            Alphabet = alphabet ?? [];
            _probsFactory = probsFactory;
        }

        public IReadOnlyList<string> Alphabet { get; }
        public int Calls { get; private set; }
        public int ProbsCalls { get; private set; }
        public int LastWidth { get; private set; }

        public string Predict(Image word)
        {
            Calls++;
            LastWidth = word.Width;
            return _text;
        }

        public NdArray PredictProbs(Image word)
        {
            ProbsCalls++;
            LastWidth = word.Width;
            return _probsFactory is not null
                ? _probsFactory(word)
                : throw new InvalidOperationException("PredictProbs was not configured on this stub.");
        }

        public string FixErrors(string fieldType, string text) => text;
    }

    private static string[] ToCodePoints(string s)
    {
        var list = new string[s.Length];
        for (int i = 0; i < s.Length; i++)
        {
            list[i] = s[i].ToString();
        }
        return list;
    }

    private static NdArray BuildProbsTensor(int steps, int classes, params (int T, int Class, float Prob)[] peaks)
    {
        var data = new float[steps * classes];
        Array.Fill(data, 1e-4f);
        foreach ((int t, int cls, float prob) in peaks)
        {
            data[t * classes + cls] = prob;
        }
        return NdArray.FromFloat32(data, 1, steps, classes);
    }

    [Test]
    public void RomanTable_Covers1To39()
    {
        Assert.Multiple(() =>
        {
            Assert.That(MixedScript.Roman1To39.Count, Is.EqualTo(39));
            Assert.That(MixedScript.Roman1To39[0], Is.EqualTo("I"));
            Assert.That(MixedScript.Roman1To39[3], Is.EqualTo("IV"));
            Assert.That(MixedScript.Roman1To39[13], Is.EqualTo("XIV"));
            Assert.That(MixedScript.Roman1To39[38], Is.EqualTo("XXXIX"));
        });
    }

    [TestCase("I", new[] { 0, 1, 0, 0 })]
    [TestCase("II", new[] { 0, 1, 0, 1, 0 })]
    [TestCase("III", new[] { 1, 0, 1, 0, 1 })]
    [TestCase("IV", new[] { 0, 1, 1, 2, 2, 0 })]
    [TestCase("XIV", new[] { 0, 3, 1, 2, 0 })]
    [TestCase("XXVIII", new[] { 3, 0, 3, 2, 1, 0, 1, 0, 1 })]
    [TestCase("XXXIX", new[] { 3, 0, 3, 0, 3, 1, 3 })]
    public void RomanCtcViterbi_DecodesCleanPaths(string expected, int[] seq)
    {
        var probs = new double[seq.Length, 4];
        for (int t = 0; t < seq.Length; t++)
        {
            for (int c = 0; c < 4; c++)
            {
                probs[t, c] = 1e-4;
            }
            probs[t, seq[t]] = 0.9997;
        }
        double[,] lp4 = MixedScript.MakeRegretLogp(probs);
        Assert.That(MixedScript.RomanCtcViterbi(lp4), Is.EqualTo(expected));
    }

    [TestCase("МЮ")]
    [TestCase("ТВ")]
    [TestCase("АА")]
    [TestCase("ВС")]
    [TestCase("ЯЯ")]
    public void Cyr2CharBackwardViterbi_HandlesDistinctAndRepeatedLetters(string expected)
    {
        int i1 = MixedScript.RusLetters.IndexOf(expected[0]);
        int i2 = MixedScript.RusLetters.IndexOf(expected[1]);
        const int tLen = 6;
        int kLen = MixedScript.RusLetters.Length;

        var probs = new double[tLen, kLen + 1];
        for (int t = 0; t < tLen; t++)
        {
            for (int c = 0; c <= kLen; c++)
            {
                probs[t, c] = 1e-4;
            }
        }
        probs[0, 0] = 0.99;
        probs[1, i1 + 1] = 0.99;
        probs[2, 0] = 0.99;
        probs[3, i2 + 1] = 0.99;
        probs[4, i2 + 1] = 0.99;
        probs[5, 0] = 0.99;

        double[,] lp = MixedScript.MakeRegretLogp(probs);
        var lpB = new double[tLen];
        var lpC = new double[tLen, kLen];
        for (int t = 0; t < tLen; t++)
        {
            lpB[t] = lp[t, 0];
            for (int k = 0; k < kLen; k++)
            {
                lpC[t, k] = lp[t, k + 1];
            }
        }

        Assert.That(MixedScript.CtcBest2CharSuffix(lpB, lpC, MixedScript.RusLetters), Is.EqualTo(expected));
    }

    [Test]
    public void DecodeBirthcertSeries_DecodesRomanAliasesAndCyrSuffix()
    {
        string[] cyrAlpha = ToCodePoints("-" + MixedScript.RusLetters);
        string[] latAlpha = ToCodePoints("1IL|VX");
        int mClass = Array.IndexOf(cyrAlpha, "М") + 1;
        int yuClass = Array.IndexOf(cyrAlpha, "Ю") + 1;
        int hyphenClass = Array.IndexOf(cyrAlpha, "-") + 1;
        int oneClass = Array.IndexOf(latAlpha, "1") + 1;
        int pipeClass = Array.IndexOf(latAlpha, "|") + 1;

        // Cyrillic timeline (T=8): [blank, blank, '-', blank, 'М', blank, 'Ю', blank]
        var cyr = new StubOcrReader("", cyrAlpha, _ => BuildProbsTensor(8, cyrAlpha.Length + 1,
            (0, 0, 0.99f), (1, 0, 0.99f), (2, hyphenClass, 0.95f), (3, 0, 0.99f),
            (4, mClass, 0.99f), (5, 0, 0.99f), (6, yuClass, 0.99f), (7, 0, 0.99f)));
        // Latin timeline on left crop: aliases '1' and '|' both map to Roman 'I' -> "II"
        var lat = new StubOcrReader("", latAlpha, _ => BuildProbsTensor(5, latAlpha.Length + 1,
            (0, 0, 0.99f), (1, oneClass, 0.99f), (2, 0, 0.99f), (3, pipeClass, 0.99f), (4, 0, 0.99f)));

        using Image patch = Io.NewFilled(32, 160, 0, 0, 0);
        (string text, bool fired) = MixedScript.DecodeBirthcertSeries(patch, cyr, lat, "FALLBACK");

        Assert.Multiple(() =>
        {
            Assert.That(fired, Is.True);
            Assert.That(text, Is.EqualTo("II-МЮ"));
            Assert.That(cyr.ProbsCalls, Is.EqualTo(1));
            Assert.That(lat.ProbsCalls, Is.EqualTo(1));
            Assert.That(lat.LastWidth, Is.EqualTo(55), "xStar=round(2.5/8*160)=50, xL=round(50+0.03*160)=55");
        });
    }

    [Test]
    public void DecodeBirthcertSeries_FallsBackWhenNoHyphenOrPatchTooNarrow()
    {
        string[] cyrAlpha = ToCodePoints("-" + MixedScript.RusLetters);
        string[] latAlpha = ToCodePoints("IVX");

        var cyrNoHyphen = new StubOcrReader("", cyrAlpha, _ => BuildProbsTensor(6, cyrAlpha.Length + 1,
            (0, 0, 0.99f), (1, 0, 0.99f), (2, 0, 0.99f), (3, 0, 0.99f), (4, 0, 0.99f), (5, 0, 0.99f)));
        var lat = new StubOcrReader("", latAlpha);

        using Image wide = Io.NewFilled(32, 100, 0, 0, 0);
        using Image narrow = Io.NewFilled(32, 6, 0, 0, 0);

        (string text1, bool fired1) = MixedScript.DecodeBirthcertSeries(wide, cyrNoHyphen, lat, "ORIG");
        (string text2, bool fired2) = MixedScript.DecodeBirthcertSeries(narrow, cyrNoHyphen, lat, "ORIG");

        Assert.Multiple(() =>
        {
            Assert.That(fired1, Is.False);
            Assert.That(text1, Is.EqualTo("ORIG"));
            Assert.That(fired2, Is.False);
            Assert.That(text2, Is.EqualTo("ORIG"));
            Assert.That(lat.ProbsCalls, Is.EqualTo(0));
        });
    }

    [Test]
    public void DropBirthcertNumSign_RemovesSpuriousMiddleToken()
    {
        Assert.Multiple(() =>
        {
            Assert.That(MixedScript.DropBirthcertNumSign(["III-МЮ", "Х", "961147"], true),
                Is.EqualTo(new[] { "III-МЮ", "961147" }));
            Assert.That(MixedScript.DropBirthcertNumSign(["IV-НА", "9", "450437"], true),
                Is.EqualTo(new[] { "IV-НА", "450437" }));
            Assert.That(MixedScript.DropBirthcertNumSign(["II-МЮ", "№", "715330"], true),
                Is.EqualTo(new[] { "II-МЮ", "715330" }));
            // Must not drop if series did not fire or middle is a multi-digit number
            Assert.That(MixedScript.DropBirthcertNumSign(["0КВ", "М", "000000"], false),
                Is.EqualTo(new[] { "0КВ", "М", "000000" }));
            Assert.That(MixedScript.DropBirthcertNumSign(["II-МЮ", "12", "715330"], true),
                Is.EqualTo(new[] { "II-МЮ", "12", "715330" }));
            Assert.That(MixedScript.DropBirthcertNumSign(["II-МЮ", "715330"], true),
                Is.EqualTo(new[] { "II-МЮ", "715330" }));
        });
    }

    [Test]
    public void StsLastNameRu_IsInNeededSplit()
    {
        OcrOptions sts = OcrOptions.For("STS_2019");
        Assert.Multiple(() =>
        {
            Assert.That(sts.NeededSplit, Does.Contain("Last_name_ru"));
            Assert.That(sts.NeededSplit, Does.Not.Contain("Type_approval"));
        });
    }

    [Test]
    public void StsBodyNumberFallback_SkipsValidVinsAndRecoversAbsent()
    {
        using Image patch = Io.NewFilled(32, 160, 0, 0, 0);
        var cyr = new StubOcrReader("ОТСУТСТВУЕТ");

        // Valid VIN -> zero Cyrillic OCR calls
        Assert.That(MixedScript.ResolveStsBodyNumber("WF0DXXGAJD1A00001", [patch], cyr),
            Is.EqualTo("WF0DXXGAJD1A00001"));
        Assert.That(cyr.Calls, Is.EqualTo(0));

        // Garbled ОТСУТСТВУЕТ read by Latin -> triggers Cyrillic & recovers
        Assert.That(MixedScript.ResolveStsBodyNumber("0TCYTCTBYET", [patch], cyr),
            Is.EqualTo("ОТСУТСТВУЕТ"));
        Assert.That(cyr.Calls, Is.EqualTo(1));

        // Triggered but Cyrillic does NOT read an absence word -> keep original Latin
        var cyrOther = new StubOcrReader("АБВГДЕЖЗ");
        Assert.That(MixedScript.ResolveStsBodyNumber("ABCDEFGH", [patch], cyrOther),
            Is.EqualTo("ABCDEFGH"));
        Assert.That(cyrOther.Calls, Is.EqualTo(1));
    }

    [Test]
    public void StsChassisNumberFallback_SkipsAbsentAndRecoversVin()
    {
        using Image patch = Io.NewFilled(32, 160, 0, 0, 0);
        var lat = new StubOcrReader("JTEBU29J005012345");

        // Normal Cyrillic ОТСУТСТВУЕТ -> zero Latin OCR calls
        Assert.That(MixedScript.ResolveStsChassisNumber("ОТСУТСТВУЕТ", [patch], lat),
            Is.EqualTo("ОТСУТСТВУЕТ"));
        Assert.That(lat.Calls, Is.EqualTo(0));

        // Garbled VIN read by Cyrillic -> triggers Latin & recovers
        Assert.That(MixedScript.ResolveStsChassisNumber("ТЕВИ29005012345", [patch], lat),
            Is.EqualTo("JTEBU29J005012345"));
        Assert.That(lat.Calls, Is.EqualTo(1));
    }

    [Test]
    public void StsTypeApproval_FixesTcAndEaesWithoutSplittingDots()
    {
        using Image patch = Io.NewFilled(32, 240, 0, 0, 0);
        var cyrNoop = new StubOcrReader("");

        // TC -> ТС with 0 extra OCR calls and dots intact
        Assert.That(MixedScript.ResolveStsTypeApproval("TCRUE-JP.SA01.34108", [patch], cyrNoop),
            Is.EqualTo("ТС RU E-JP.SA01.34108"));
        Assert.That(cyrNoop.Calls, Is.EqualTo(0));

        // Garbled ЕАЭС -> probes left 28% with OCRCyrillic
        var cyrEaes = new StubOcrReader("ЕАЭС");
        Assert.That(MixedScript.ResolveStsTypeApproval("FACRUE-RU.MT02.00123", [patch], cyrEaes),
            Is.EqualTo("ЕАЭС RU E-RU.MT02.00123"));
        Assert.That(cyrEaes.Calls, Is.EqualTo(1));
        Assert.That(cyrEaes.LastWidth, Is.EqualTo(67), "round(0.28 * 240) == 67");

        // Regex fallback when Cyrillic left probe is empty
        Assert.That(MixedScript.ResolveStsTypeApproval("EA3C RU E-RU.MT02.00123", [patch], cyrNoop),
            Is.EqualTo("ЕАЭС RU E-RU.MT02.00123"));
        Assert.That(cyrNoop.Calls, Is.EqualTo(1));

        // Unrelated string untouched
        Assert.That(MixedScript.ResolveStsTypeApproval("UNKNOWN123", [patch], cyrNoop),
            Is.EqualTo("UNKNOWN123"));
        Assert.That(cyrNoop.Calls, Is.EqualTo(1));
    }

    [Test]
    public void AbsentPredicates_MatchReference()
    {
        Assert.Multiple(() =>
        {
            Assert.That(MixedScript.LooksLikeAbsentCyr("ОТСУТСТВУЕТ"), Is.True);
            Assert.That(MixedScript.LooksLikeAbsentCyr("ОТСУТСТВУЕГ"), Is.True);
            Assert.That(MixedScript.LooksLikeAbsentCyr("ХТА210990123456"), Is.False);
            Assert.That(MixedScript.LooksLikeAbsentLat("OTCYTCTBYET"), Is.True);
            Assert.That(MixedScript.LooksLikeAbsentLat("0TCYTCTBYET"), Is.True);
            Assert.That(MixedScript.LooksLikeAbsentLat("XTA210990123456"), Is.False);
        });
    }

    [TestCase("Last_name_ru", "ООО \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\"")]
    [TestCase("Last_name_ru", "ПАО \"\"\"ЭНЕРГОСБЫТ\"\"\"\"\"\"\"", "ПАО \"ЭНЕРГОСБЫТ\"")]
    [TestCase("Last_name_ru", "\"\"\"АО\"\"\"\"УРАЛСТРОЙ\"\"\"\"\"\"\"", "АО \"УРАЛСТРОЙ\"")]
    [TestCase("Last_name_ru", "\"\"\"ООО\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\"")]
    [TestCase("Last_name_ru", "О00 \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\"")]
    [TestCase("Last_name_ru", "000 \"\"\"\"\"\"АВТОТРЕЙД\"\"\"\"\"\"\"", "ООО \"АВТОТРЕЙД\"")]
    [TestCase("Last_name_ru", "О0О \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ООО \"РОМАШКА\"")]
    [TestCase("Last_name_ru", "000 РОМАШКА", "ООО РОМАШКА")]
    [TestCase("Last_name_ru", "000 \"\"\"\"\"\"\"АЛЬФА\"\"\" \"\"\"ЛИЗИНГ\"\"\"\"\"\"\"", "ООО \"АЛЬФА ЛИЗИНГ\"")]
    [TestCase("Special_marks", "ЛИЗИНГОДАТЕЛЬ ООО \"\"\"\"\"\"\"ГАЗПРОМБАНК\"\"\" \"\"\"ЛИЗИНГ\"\"\"\"\"\"\" ДОГОВОР",
        "ЛИЗИНГОДАТЕЛЬ ООО \"ГАЗПРОМБАНК ЛИЗИНГ\" ДОГОВОР")]
    [TestCase("Special_marks", "СОБСТВЕННИК ТС 000 \"\"\"\"\"\"\"АЛЬФА-ЛИЗИНГ\"\"\"\"\"\" ЛИЗИНГОПОЛУЧАТЕЛЬ",
        "СОБСТВЕННИК ТС ООО \"АЛЬФА-ЛИЗИНГ\" ЛИЗИНГОПОЛУЧАТЕЛЬ")]
    [TestCase("Special_marks", "ДОГОВОР 000 ОТ 01.01.2020", "ДОГОВОР 000 ОТ 01.01.2020")]
    [TestCase("Last_name_ru", "ГК \"А\" \"\"\"\"\"\"\"РОМАШКА\"\"\"\"\"\"\"", "ГК \"А\" \"РОМАШКА\"")]
    [TestCase("Issue_date", "\"\"\"28\"\"2019", "28 2019")]
    [TestCase("Issue_date", "05.03.2025", "05.03.2025")]
    [TestCase("Last_name_ru", "ИВАНОВ", "ИВАНОВ")]
    [TestCase("Last_name_en", "\"OOO\"\"ROMASHKA\"\"\"", "\"OOO\"ROMASHKA\"")]
    public void CleanStsOcrField_CleansQuoteRunsAndOoo(string field, string src, string expected) =>
        Assert.That(MixedScript.CleanStsOcrField(field, src), Is.EqualTo(expected));

    [TestCase("INTPASSPORT_1997", true)]
    [TestCase("INTPASSPORT_2011", true)]
    [TestCase("INTPASSPORTADDR_ALL", true)]
    [TestCase("EXTPASSPORT_2003", true)]
    [TestCase("EXTPASSPORTBIO_2007", true)]
    [TestCase("extpassport_2003", true)]
    [TestCase("DL_2011", false)]
    [TestCase("DLBACK_ALL", false)]
    [TestCase("SNILS_1996", false)]
    [TestCase("BIRTHCERT_2018", false)]
    [TestCase("STS_2019", false)]
    [TestCase("STSBACK_2019", false)]
    [TestCase("MIGRATIONCARD_ALL", false)]
    [TestCase("NONE", false)]
    [TestCase("", false)]
    [TestCase(null, false)]
    public void IsSpreadDocType_MatchesInternalAndExternalPassports(string? docType, bool expected) =>
        Assert.That(Recognizer.IsSpreadDocType(docType), Is.EqualTo(expected));
}
