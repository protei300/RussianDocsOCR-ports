using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Postprocess;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// Russian INN certificate &amp; 2026 EGRN extract support:
/// <list type="bullet">
/// <item><see cref="OcrOptions.For"/> routing for all 4 generations (<c>INN_1999</c>, <c>INN_2011</c>,
/// <c>INN_2017</c>, <c>INN_EGRN_2026</c>).</item>
/// <item><see cref="FieldChecks"/> 12-digit FNS checksum validation (<c>INN-1</c>, <c>INN-2</c>,
/// <c>INN-3</c>, <c>GEN-1</c>, <c>GEN-2</c>).</item>
/// <item><see cref="SplitWords.Run"/> duplicate header/table box deduplication on <c>INN_EGRN*</c>.</item>
/// <item><see cref="ViewModel.Labels.OrderFields"/> canonical reading order for <c>INN</c> and <c>INN_EGRN</c>.</item>
/// </list>
/// Mirrors <c>tests/test_inn_support.py</c>.
/// </summary>
[TestFixture]
public class InnSupportTests
{
    private static readonly DateOnly Today = new(2026, 12, 22);

    private static readonly string[] ExpectedNeededSplit =
    [
        "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
        "Birth_date", "Birth_place_ru", "Issue_date", "Issue_organization_ru",
    ];

    private static readonly string[] ExpectedRuFields =
    [
        "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
        "Birth_date", "Birth_place_ru", "Licence_number", "Issue_date",
        "Issue_organization_ru", "Issue_organisation_code",
    ];

    private static readonly Dictionary<string, string> BaseOcr = new(StringComparer.Ordinal)
    {
        ["Licence_number"] = "001234567887",
        ["Last_name_ru"] = "ТЕСТОВ",
        ["First_name_ru"] = "ИВАН",
        ["Birth_date"] = "15.04.1990",
        ["Issue_date"] = "07.05.2022",
        ["Issue_organisation_code"] = "0012",
    };

    private static Dictionary<string, string> With(params (string Key, string Value)[] changes)
    {
        var copy = new Dictionary<string, string>(BaseOcr, StringComparer.Ordinal);
        foreach ((string key, string value) in changes)
        {
            copy[key] = value;
        }
        return copy;
    }

    [TestCase("INN_1999")]
    [TestCase("INN_2011")]
    [TestCase("INN_2017")]
    [TestCase("INN_EGRN_2026")]
    [TestCase("inn_2017")]
    [TestCase("inn_egrn_2026")]
    public void OptionsAndFamily_CoverAllFourGenerationsCaseInsensitively(string docType)
    {
        (string bare, _) = OcrOptions.SplitDocType(docType);
        OcrOptions optsFromBare = OcrOptions.For(bare);
        OcrOptions optsFromFull = OcrOptions.For(docType);

        Assert.Multiple(() =>
        {
            Assert.That(FieldChecks.Family(docType), Is.EqualTo("INN"));
            Assert.That(optsFromBare.NeededSplit, Is.EqualTo(ExpectedNeededSplit));
            Assert.That(optsFromBare.EnFields, Is.Empty);
            Assert.That(optsFromBare.RuFields, Is.EqualTo(ExpectedRuFields));
            Assert.That(optsFromBare.NeedsLicenceRotation, Is.False);
            Assert.That(optsFromBare.HasAddress, Is.False);

            // Licence_number and Issue_organisation_code are NOT split so boxed digit cells stay intact.
            Assert.That(optsFromBare.NeededSplit, Does.Not.Contain("Licence_number"));
            Assert.That(optsFromBare.NeededSplit, Does.Not.Contain("Issue_organisation_code"));

            // Full docType with year suffix resolves identically.
            Assert.That(optsFromFull.NeededSplit, Is.EqualTo(ExpectedNeededSplit));
            Assert.That(optsFromFull.EnFields, Is.Empty);
            Assert.That(optsFromFull.RuFields, Is.EqualTo(ExpectedRuFields));
        });
    }

    [Test]
    public void Inn12Validation_VerifiesValidAndCatchesSingleDigitAndFormatErrors()
    {
        // Valid 12-digit synthetic test INN (region 00, valid FNS check digits 87).
        Dictionary<string, FieldVerdict> valid = FieldChecks.Compute(BaseOcr, "INN_2017", Today);
        FieldVerdict num = valid["Licence_number"];
        Assert.Multiple(() =>
        {
            Assert.That(num.Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(num.Checks.Select(c => c.Id), Is.EqualTo(new[] { "INN-1", "INN-2" }));
            Assert.That(num.Checks.First(c => c.Id == "INN-1").Result, Is.EqualTo("ok"));
            Assert.That(num.Checks.First(c => c.Id == "INN-1").Kind, Is.EqualTo(FieldChecks.Refuting));
            Assert.That(num.Checks.First(c => c.Id == "INN-2").Result, Is.EqualTo("ok"));
            Assert.That(num.Checks.First(c => c.Id == "INN-2").Kind, Is.EqualTo(FieldChecks.Confirming));
            Assert.That(num.Checks.First(c => c.Id == "INN-2").Reference, Is.EqualTo("87"));
            Assert.That(num.Notes, Is.Empty);
            Assert.That(valid["Birth_date"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(valid["Issue_date"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(valid["Issue_organisation_code"].Notes, Is.Empty);
        });

        // Single-digit corruption in check digit (87 -> 88) must be caught as MISMATCH.
        Dictionary<string, FieldVerdict> bad = FieldChecks.Compute(
            With(("Licence_number", "001234567888")), "INN_2011", Today);
        FieldVerdict badNum = bad["Licence_number"];
        Assert.Multiple(() =>
        {
            Assert.That(badNum.Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(badNum.Checks.First(c => c.Id == "INN-1").Result, Is.EqualTo("ok"));
            Assert.That(badNum.Checks.First(c => c.Id == "INN-2").Result, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(badNum.Checks.First(c => c.Id == "INN-2").Reference, Is.EqualTo("87"));
        });

        // Mod-11 remainder 10 wraps to 0: 0012345670 -> sum11=164 (164%11=10 -> d11=0), sum12=159 (159%11=5 -> d12=5).
        Dictionary<string, FieldVerdict> wrap = FieldChecks.Compute(
            With(("Licence_number", "001234567005")), "INN_1999", Today);
        Assert.Multiple(() =>
        {
            Assert.That(wrap["Licence_number"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(wrap["Licence_number"].Checks.First(c => c.Id == "INN-2").Reference, Is.EqualTo("05"));
        });

        // Non-digit OCR noise (Cyrillic О) must fail INN-1 format.
        Dictionary<string, FieldVerdict> noisy = FieldChecks.Compute(
            With(("Licence_number", "00123456788О")), "INN_EGRN_2026", Today);
        Assert.Multiple(() =>
        {
            Assert.That(noisy["Licence_number"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(noisy["Licence_number"].Checks.First(c => c.Id == "INN-1").Result,
                Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(noisy["Licence_number"].Checks.Any(c => c.Id == "INN-2"), Is.False);
        });

        // Spaced 12-cell OCR output with valid check digits must still verify cleanly.
        Dictionary<string, FieldVerdict> spaced = FieldChecks.Compute(
            With(("Licence_number", "0 0 1 2 3 4 5 6 7 8 8 7")), "INN_1999", Today);
        Assert.That(spaced["Licence_number"].Status, Is.EqualTo(FieldChecks.Verified));
    }

    [Test]
    public void Inn3SoftNote_AttachedToBothFieldsWithoutDowngradingVerdict()
    {
        // Different tax office region produces soft note INN-3 on both fields without changing verdicts.
        Dictionary<string, FieldVerdict> moved = FieldChecks.Compute(
            With(("Issue_organisation_code", "7701")), "INN_2017", Today);
        Assert.Multiple(() =>
        {
            Assert.That(moved["Licence_number"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(moved["Issue_organisation_code"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(moved["Licence_number"].Notes, Has.Count.EqualTo(1));
            Assert.That(moved["Licence_number"].Notes[0].Id, Is.EqualTo("INN-3"));
            Assert.That(moved["Licence_number"].Notes[0].Text,
                Is.EqualTo("INN region 00 differs from tax office code 7701"));
            Assert.That(moved["Issue_organisation_code"].Notes, Has.Count.EqualTo(1));
            Assert.That(moved["Issue_organisation_code"].Notes[0].Id, Is.EqualTo("INN-3"));
            Assert.That(moved["Issue_organisation_code"].Notes[0].Text,
                Is.EqualTo("INN region 00 differs from tax office code 7701"));
        });

        // Negative control: non-4-digit code must not emit INN-3.
        Dictionary<string, FieldVerdict> shortCode = FieldChecks.Compute(
            With(("Issue_organisation_code", "770")), "INN_2017", Today);
        Assert.Multiple(() =>
        {
            Assert.That(shortCode["Licence_number"].Notes, Is.Empty);
            Assert.That(shortCode["Issue_organisation_code"].Notes, Is.Empty);
        });
    }

    [Test]
    public void InnDates_RunGen1AndGen2Checks()
    {
        // Impossible chronology (issue before birth) flagged by GEN-2.
        Dictionary<string, FieldVerdict> reversed = FieldChecks.Compute(
            With(("Birth_date", "15.04.2024"), ("Issue_date", "07.05.2022")), "INN_2017", Today);
        Assert.Multiple(() =>
        {
            Assert.That(reversed["Birth_date"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(reversed["Issue_date"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(reversed["Birth_date"].Checks.Any(c => c.Id == "GEN-2" && c.Result == FieldChecks.Mismatch),
                Is.True);
        });

        // Invalid calendar date flagged by GEN-1.
        Dictionary<string, FieldVerdict> invalidCal = FieldChecks.Compute(
            With(("Birth_date", "31.02.1990")), "INN_EGRN_2026", Today);
        Assert.Multiple(() =>
        {
            Assert.That(invalidCal["Birth_date"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(invalidCal["Birth_date"].Checks.Any(c => c.Id == "GEN-1" && c.Result == FieldChecks.Mismatch),
                Is.True);
        });

        // Future issue date flagged by GEN-2.
        Dictionary<string, FieldVerdict> future = FieldChecks.Compute(
            With(("Issue_date", "01.01.2030")), "INN_2011", Today);
        Assert.That(future["Issue_date"].Status, Is.EqualTo(FieldChecks.Mismatch));
    }

    [TestCase("INN_EGRN")]
    [TestCase("INN_EGRN_2026")]
    [TestCase("inn_egrn")]
    public void InnEgrn_DeduplicatesHeaderAndTableBoxesKeepingHighestConfidence(string docType)
    {
        OcrOptions opts = OcrOptions.For(docType);
        using var hdrLast = new Field(
            new Box { X1 = 100, Y1 = 150, X2 = 220, Y2 = 180, Conf = 0.72, Cls = 0, Label = "Last_name_ru" },
            Io.NewFilled(30, 120, 10, 10, 10));
        using var tblLast = new Field(
            new Box { X1 = 300, Y1 = 420, X2 = 420, Y2 = 450, Conf = 0.95, Cls = 0, Label = "Last_name_ru" },
            Io.NewFilled(30, 120, 20, 20, 20));
        using var hdrFirst = new Field(
            new Box { X1 = 100, Y1 = 185, X2 = 220, Y2 = 210, Conf = 0.93, Cls = 1, Label = "First_name_ru" },
            Io.NewFilled(30, 120, 25, 25, 25));
        using var tblFirst = new Field(
            new Box { X1 = 300, Y1 = 455, X2 = 420, Y2 = 480, Conf = 0.61, Cls = 1, Label = "First_name_ru" },
            Io.NewFilled(30, 120, 28, 28, 28));
        using var hdrMid = new Field(
            new Box { X1 = 100, Y1 = 215, X2 = 220, Y2 = 240, Conf = 0.70, Cls = 2, Label = "Middle_name_ru" },
            Io.NewFilled(30, 120, 31, 31, 31));
        using var tblMid = new Field(
            new Box { X1 = 300, Y1 = 485, X2 = 420, Y2 = 510, Conf = 0.88, Cls = 2, Label = "Middle_name_ru" },
            Io.NewFilled(30, 120, 32, 32, 32));
        using var hdrBirth = new Field(
            new Box { X1 = 100, Y1 = 245, X2 = 220, Y2 = 270, Conf = 0.84, Cls = 3, Label = "Birth_date" },
            Io.NewFilled(30, 120, 41, 41, 41));
        using var tblBirth = new Field(
            new Box { X1 = 300, Y1 = 515, X2 = 420, Y2 = 540, Conf = 0.77, Cls = 3, Label = "Birth_date" },
            Io.NewFilled(30, 120, 42, 42, 42));
        using var hdrInn = new Field(
            new Box { X1 = 100, Y1 = 275, X2 = 260, Y2 = 305, Conf = 0.91, Cls = 4, Label = "Licence_number" },
            Io.NewFilled(30, 160, 50, 50, 50));
        using var tblInn = new Field(
            new Box { X1 = 300, Y1 = 545, X2 = 460, Y2 = 575, Conf = 0.80, Cls = 4, Label = "Licence_number" },
            Io.NewFilled(30, 160, 60, 60, 60));

        List<Field> fields = [hdrLast, tblLast, hdrFirst, tblFirst, hdrMid, tblMid, hdrBirth, tblBirth, hdrInn, tblInn];

        static (List<Box>, List<Image>) StubSplit(Image patch) =>
            ([new Box { X1 = 0, Y1 = 0, X2 = patch.Width, Y2 = patch.Height, Conf = 0.99, Label = "Word" }],
             [patch.Clone()]);

        SplitOutcome outcome = SplitWords.Run(fields, opts, StubSplit, docType);
        try
        {
            FieldWords ByLabel(string label) => outcome.Fields.Single(fw => fw.Label == label);
            byte Pixel(FieldWords fw) => fw.Patches[0].ToArray().AsUInt8()[0];

            Assert.Multiple(() =>
            {
                Assert.That(ByLabel("Last_name_ru").Patches, Has.Count.EqualTo(1));
                Assert.That(Pixel(ByLabel("Last_name_ru")), Is.EqualTo(20));

                Assert.That(ByLabel("First_name_ru").Patches, Has.Count.EqualTo(1));
                Assert.That(Pixel(ByLabel("First_name_ru")), Is.EqualTo(25));

                Assert.That(ByLabel("Middle_name_ru").Patches, Has.Count.EqualTo(1));
                Assert.That(Pixel(ByLabel("Middle_name_ru")), Is.EqualTo(32));

                Assert.That(ByLabel("Birth_date").Patches, Has.Count.EqualTo(1));
                Assert.That(Pixel(ByLabel("Birth_date")), Is.EqualTo(41));

                Assert.That(ByLabel("Licence_number").Patches, Has.Count.EqualTo(1));
                Assert.That(Pixel(ByLabel("Licence_number")), Is.EqualTo(50));
            });
        }
        finally
        {
            SplitWords.CloseAll(outcome.Fields);
        }
    }

    [Test]
    public void NonEgrnInn_DoesNotDeduplicateNameBoxes()
    {
        // Negative control: standard INN_2017 does NOT collapse multiple Last_name_ru boxes,
        // while Licence_number still deduplicates.
        OcrOptions opts = OcrOptions.For("INN");
        using var line1 = new Field(
            new Box { X1 = 100, Y1 = 150, X2 = 220, Y2 = 180, Conf = 0.72, Cls = 0, Label = "Last_name_ru" },
            Io.NewFilled(30, 120, 10, 10, 10));
        using var line2 = new Field(
            new Box { X1 = 100, Y1 = 185, X2 = 220, Y2 = 215, Conf = 0.95, Cls = 0, Label = "Last_name_ru" },
            Io.NewFilled(30, 120, 20, 20, 20));
        using var inn1 = new Field(
            new Box { X1 = 100, Y1 = 220, X2 = 260, Y2 = 250, Conf = 0.91, Cls = 1, Label = "Licence_number" },
            Io.NewFilled(30, 160, 30, 30, 30));
        using var inn2 = new Field(
            new Box { X1 = 100, Y1 = 260, X2 = 260, Y2 = 290, Conf = 0.80, Cls = 1, Label = "Licence_number" },
            Io.NewFilled(30, 160, 40, 40, 40));

        static (List<Box>, List<Image>) StubSplit(Image patch) =>
            ([new Box { X1 = 0, Y1 = 0, X2 = patch.Width, Y2 = patch.Height, Conf = 0.99, Label = "Word" }],
             [patch.Clone()]);

        SplitOutcome outcome = SplitWords.Run([line1, line2, inn1, inn2], opts, StubSplit, "INN");
        try
        {
            Assert.Multiple(() =>
            {
                Assert.That(outcome.Fields.Single(fw => fw.Label == "Last_name_ru").Patches, Has.Count.EqualTo(2));
                Assert.That(outcome.Fields.Single(fw => fw.Label == "Licence_number").Patches, Has.Count.EqualTo(1));
            });
        }
        finally
        {
            SplitWords.CloseAll(outcome.Fields);
        }
    }

    [TestCase("INN_1999")]
    [TestCase("INN_2011")]
    [TestCase("INN_2017")]
    [TestCase("INN_EGRN_2026")]
    public void Labels_OrderFieldsMatchesPythonInnOrder(string docType)
    {
        string[] shuffled =
        [
            "Issue_organisation_code", "Issue_date", "Birth_place_ru",
            "Licence_number", "Sex_ru", "Last_name_ru", "Issue_organization_ru",
            "Middle_name_ru", "Birth_date", "First_name_ru",
        ];
        string[] expected =
        [
            "Last_name_ru", "First_name_ru", "Middle_name_ru", "Sex_ru",
            "Birth_date", "Birth_place_ru",
            "Licence_number", "Issue_date",
            "Issue_organization_ru", "Issue_organisation_code",
        ];

        Assert.That(ViewModel.Labels.OrderFields(docType, shuffled), Is.EqualTo(expected));
    }
}
