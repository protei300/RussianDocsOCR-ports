using OpenCvSharp;
using RussianDocs.DocumentProcessing.Imaging;
using RussianDocs.DocumentProcessing.Modules;
using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.Postprocess;
using RussianDocs.DocumentProcessing.Tensors;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// Line-level space-capable Cyrillic OCR (models-v18): space emission/suppression in
/// <see cref="OcrProbs"/> and whole-line routing in <see cref="SplitWords"/>.
/// Mirrors <c>tests/test_ocr_v2.py</c> and <c>tests/test_words_splitting.py</c>.
/// </summary>
[TestFixture]
public class WholeLineOcrTests
{
    [Test]
    public void OcrProbs_SupportsSpaceReflectsAlphabet()
    {
        var withSpace = new OcrProbs("АБ ", new HashSet<string> { "А", "Б" }, blankIndex: 0);
        var withoutSpace = new OcrProbs("АБ", new HashSet<string> { "А", "Б" }, blankIndex: 0);

        Assert.Multiple(() =>
        {
            Assert.That(withSpace.SupportsSpace, Is.True);
            Assert.That(withoutSpace.SupportsSpace, Is.False);
        });
    }

    [Test]
    public void OcrProbs_SpaceEmittedWhenAllowed_AndSuppressedToBlankWhenOff()
    {
        // alphabet: 1='А', 2='Б', 3=' '. Even though ' ' is not in allowed={'А','Б'},
        // it is a separator, never a diacritic:
        //   allowSpace=true  -> "А Б"
        //   allowSpace=false -> space suppressed BEFORE argmax, so blank wins -> "АБ" (no stray letter).
        var post = new OcrProbs("АБ ", new HashSet<string> { "А", "Б" }, blankIndex: 0);
        var probs = NdArray.FromFloat32(
            [
                0.05f, 0.90f, 0.03f, 0.02f, // А
                0.30f, 0.05f, 0.05f, 0.60f, // space > blank > letters
                0.05f, 0.03f, 0.90f, 0.02f, // Б
            ],
            1, 3, 4);

        Assert.Multiple(() =>
        {
            Assert.That(post.Decode(probs, allowSpace: true), Is.EqualTo("А Б"));
            Assert.That(post.Decode(probs, allowSpace: false), Is.EqualTo("АБ"));
        });
    }

    [Test]
    public void OcrProbs_DisallowedDiacriticFallback_NeverPicksSuppressedSpace()
    {
        // alphabet: 1='А', 2='Б', 3='Ä' (disallowed), 4=' '.
        var post = new OcrProbs("АБÄ ", new HashSet<string> { "А", "Б" }, blankIndex: 0);
        var probs = NdArray.FromFloat32(
            [
                // Step 0: space > blank > letters -> with allowSpace=false, blank wins (not substituted)
                0.30f, 0.05f, 0.04f, 0.01f, 0.60f,
                // Step 1: disallowed Ä wins; space is 2nd highest -> with allowSpace=false, 'А' wins
                0.05f, 0.10f, 0.05f, 0.50f, 0.30f,
                // Step 2: 'Б'
                0.05f, 0.02f, 0.90f, 0.01f, 0.02f,
            ],
            1, 3, 5);

        Assert.Multiple(() =>
        {
            Assert.That(post.Decode(probs, allowSpace: false), Is.EqualTo("АБ"));
            Assert.That(post.Decode(probs, allowSpace: true), Is.EqualTo(" Б"));
        });
    }

    [Test]
    public void OcrProbs_LatinAlphabetWithSpace_MasksSpaceWhenOff_AndEmitsWhenOn()
    {
        // Matches models-v19 OCR/latin_accurate alphabet (space at last position, class 148).
        const string latinAlphabet =
            "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~" +
            "AÀÁÂÃĀĂÄÅǍĄBCĆČÇDĐĎEÈÉÊĒĖËĚĘFGĞĢHIıÌÍÎĪİÏǏĮJKĶLŁĹĽĻMNŃÑŇŅOÒÓÔÕŌÖŐǑPQRŔŘSŚŠȘŞTŤȚUÙÚÛŪÜŮŰǓŲVWXYÝZŹŻŽÆÞẞðØŒƏ ";
        var allowed = new HashSet<string>(
            ("0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            .Select(c => c.ToString()));
        var post = new OcrProbs(latinAlphabet, allowed, blankIndex: 0);

        int classes = post.Alphabet.Count + 1;
        int idxB = latinAlphabet.IndexOf('B') + 1;
        int idx1 = latinAlphabet.IndexOf('1') + 1;
        int idxM = latinAlphabet.IndexOf('M') + 1;
        int idxSpace = latinAlphabet.IndexOf(' ') + 1;

        Assert.Multiple(() =>
        {
            Assert.That(post.SupportsSpace, Is.True);
            Assert.That(classes, Is.EqualTo(149));
            Assert.That(idxSpace, Is.EqualTo(148));
        });

        // Sequence: 'B', ' ', 'B', '1', ' ', 'M' (with blank as 2nd-best at space timesteps)
        var data = new float[6 * classes];
        void SetStep(int t, int top, float topVal, int second = -1, float secondVal = 0f)
        {
            data[t * classes + top] = topVal;
            if (second >= 0)
            {
                data[t * classes + second] = secondVal;
            }
        }
        SetStep(0, idxB, 0.90f);
        SetStep(1, idxSpace, 0.65f, 0, 0.25f);
        SetStep(2, idxB, 0.90f);
        SetStep(3, idx1, 0.90f);
        SetStep(4, idxSpace, 0.65f, 0, 0.25f);
        SetStep(5, idxM, 0.90f);

        var probs = NdArray.FromFloat32(data, 1, 6, classes);
        Assert.Multiple(() =>
        {
            Assert.That(post.Decode(probs, allowSpace: true), Is.EqualTo("B B1 M"));
            Assert.That(post.Decode(probs, allowSpace: false), Is.EqualTo("BB1M"));
        });
    }

    private static Image InkedLine(int width = 100, int height = 20, int step = 5)
    {
        Image img = Io.NewFilled(height, width, 235, 235, 235);
        for (int x = 2; x < width - 2; x += step)
        {
            Cv2.Rectangle(img.Mat, new Rect(x, 3, 2, height - 6), new Scalar(0, 0, 0), -1);
        }
        return img;
    }

    private static (int DetectorCalls, int PatchCount, bool IsWholeLine, bool WordBoxesAreNull) RunSplitCase(
        string docType, string field, bool cyrSupportsSpace, bool latSupportsSpace = false,
        string[]? ruFields = null, string[]? enFields = null)
    {
        int calls = 0;
        var options = new OcrOptions
        {
            RuFields = ruFields ?? [field],
            EnFields = enFields ?? [],
            NeededSplit = [field],
            NeedsLicenceRotation = false,
        };
        var fieldBox = new Box { X1 = 0, Y1 = 0, X2 = 100, Y2 = 20, Conf = 0.9, Cls = 0, Label = field };
        using var f = new Field(fieldBox, InkedLine());

        (List<Box>, List<Image>) FakeSplit(Image patch)
        {
            calls++;
            var boxes = new List<Box>
            {
                new() { X1 = 0, Y1 = 0, X2 = 45, Y2 = 20, Conf = 0.9, Label = "Word" },
                new() { X1 = 55, Y1 = 0, X2 = 100, Y2 = 20, Conf = 0.8, Label = "Word" },
            };
            var words = new List<Image>
            {
                Crop.ClampedCrop(patch, 0, 0, 45, 20),
                Crop.ClampedCrop(patch, 55, 0, 100, 20),
            };
            return (boxes, words);
        }

        SplitOutcome outcome = SplitWords.Run([f], options, FakeSplit, docType,
            cyrSupportsSpace, latSupportsSpace);
        try
        {
            FieldWords fw = outcome.Fields.Single(x => x.Label == field);
            return (
                calls,
                fw.Patches.Count,
                outcome.WholeLineFields.Contains(field),
                fw.WordBoxes.Count == 1 && fw.WordBoxes[0] is null);
        }
        finally
        {
            SplitWords.CloseAll(outcome.Fields);
        }
    }

    [Test]
    public void SpaceCapableCyrillic_BypassesWordsDetectorOnEligibleAndSnilsFields_AndSplitsExcludedOnes()
    {
        Assert.Multiple(() =>
        {
            // Eligible pure-Cyrillic multi-word fields bypass WordsDetector
            Assert.That(RunSplitCase("INTPASSPORT", "Issue_organization_ru", cyrSupportsSpace: true),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("BIRTHCERT", "Issue_organization_ru", cyrSupportsSpace: true),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("STSBACK", "Special_marks", cyrSupportsSpace: true),
                Is.EqualTo((0, 1, true, true)));

            // supportsSpace=false (fast tier / v17) keeps WordsDetector
            Assert.That(RunSplitCase("INTPASSPORT", "Issue_organization_ru", cyrSupportsSpace: false),
                Is.EqualTo((1, 2, false, false)));

            // Wave 2.1: SNILS fields (including worded dates & Licence_number) bypass WordsDetector when space-capable
            Assert.That(RunSplitCase("SNILS", "Birth_place_ru", cyrSupportsSpace: true),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("SNILS_1996", "Birth_date", cyrSupportsSpace: true,
                ruFields: [], enFields: ["Birth_date"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("SNILS", "Licence_number", cyrSupportsSpace: true,
                ruFields: [], enFields: ["Licence_number"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("SNILS", "Birth_place_ru", cyrSupportsSpace: false),
                Is.EqualTo((1, 2, false, false)));

            // Excluded by construction: non-SNILS Licence_number, BIRTHCERT dates, en_fields overlap
            Assert.That(RunSplitCase("INTPASSPORT", "Licence_number", cyrSupportsSpace: true),
                Is.EqualTo((1, 2, false, false)));
            Assert.That(RunSplitCase("BIRTHCERT", "Issue_date", cyrSupportsSpace: true),
                Is.EqualTo((1, 2, false, false)));
            Assert.That(RunSplitCase("BIRTHCERT_2018", "Father_birth_date", cyrSupportsSpace: true),
                Is.EqualTo((1, 2, false, false)));
            Assert.That(RunSplitCase("STS", "Living_region_ru", cyrSupportsSpace: true,
                enFields: ["Living_region_ru"]),
                Is.EqualTo((1, 2, false, false)));
        });
    }

    [Test]
    public void SpaceCapableLatin_BypassesWordsDetectorOnEligibleFields_AndSplitsExcludedOnes()
    {
        Assert.Multiple(() =>
        {
            Assert.That(RunSplitCase("DL_2011", "Birth_place_en", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Birth_place_en"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("DL_2011", "Birth_place_en", cyrSupportsSpace: true,
                latSupportsSpace: false, ruFields: [], enFields: ["Birth_place_en"]),
                Is.EqualTo((1, 2, false, false)));
            Assert.That(RunSplitCase("DL_2011", "Driver_class", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Driver_class"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("DL_2020", "Licence_number", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Licence_number"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("EXTPASSPORT_2003", "Birth_place_en", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Birth_place_en"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("STS_1996", "Vehicle_make_en", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Vehicle_make_en"]),
                Is.EqualTo((0, 1, true, true)));
            Assert.That(RunSplitCase("EXTPASSPORT_2003", "Licence_number", cyrSupportsSpace: true,
                latSupportsSpace: true, ruFields: [], enFields: ["Licence_number"]),
                Is.EqualTo((1, 2, false, false)));
        });
    }

    [Test]
    public void CheckDriverClass_PreservesSpacesBetweenTokens()
    {
        Assert.Multiple(() =>
        {
            Assert.That(OcrCorrections.CheckDriverClass("B B1 M"), Is.EqualTo("B B1 M"));
            Assert.That(OcrCorrections.CheckDriverClass("B1"), Is.EqualTo("B1"));
            Assert.That(OcrCorrections.CheckDriverClass(" A  B1  X  M "), Is.EqualTo("A B1 M"));
            Assert.That(OcrCorrections.CheckDriverClass("   "), Is.EqualTo(""));
        });
    }

    [Test]
    public void IntPassportOptions_RoutesNumericFieldsToCyrillic_AndLeavesOnlyMrzInEnFields()
    {
        OcrOptions opts = OcrOptions.For("INTPASSPORT_2011");
        Assert.Multiple(() =>
        {
            Assert.That(opts.EnFields, Is.EqualTo(new[] { "MRZ" }));
            Assert.That(opts.RuFields, Does.Contain("Issue_date"));
            Assert.That(opts.RuFields, Does.Contain("Expiration_date"));
            Assert.That(opts.RuFields, Does.Contain("Birth_date"));
            Assert.That(opts.RuFields, Does.Contain("Issue_organisation_code"));
            Assert.That(opts.RuFields, Does.Contain("Licence_number"));
        });
    }
}
