using RussianDocs.DocumentProcessing.Pipeline;

namespace RussianDocs.DocumentProcessing.Tests;

[TestFixture]
public class LinkedDocumentsTests
{
    private static Results MakeResults(
        string docType,
        Dictionary<string, string>? ocr = null,
        Dictionary<string, string>? ocrNormalized = null,
        Dictionary<string, FieldVerdict>? fieldChecks = null,
        bool leasing = false)
    {
        var results = new Results
        {
            DocType = docType,
            Leasing = leasing,
        };
        if (ocr is not null)
        {
            foreach ((string k, string v) in ocr)
            {
                results.Ocr[k] = v;
            }
        }
        if (ocrNormalized is not null)
        {
            results.OcrNormalized = new Dictionary<string, string>(ocrNormalized, StringComparer.Ordinal);
        }
        if (fieldChecks is not null)
        {
            results.FieldChecks = new Dictionary<string, FieldVerdict>(fieldChecks, StringComparer.Ordinal);
        }
        return results;
    }

    private static FieldVerdict Verdict(string status) => new(status, [], []);

    [TestCase("INTPASSPORT", "INTPASSPORT")]
    [TestCase("INTPASSPORT_1997", "INTPASSPORT")]
    [TestCase("INTPASSPORT_2011", "INTPASSPORT")]
    [TestCase("intpassport_2021", "INTPASSPORT")]
    [TestCase("INTPASSPORTADDR", "INTPASSPORTADDR")]
    [TestCase("INTPASSPORTADDR_1997", "INTPASSPORTADDR")]
    [TestCase("INTPASSPORTADDR_2011", "INTPASSPORTADDR")]
    [TestCase("DL", "DL")]
    [TestCase("DL_2011", "DL")]
    [TestCase("DL_2020", "DL")]
    [TestCase("DLBACK", "DLBACK")]
    [TestCase("DLBACK_2011", "DLBACK")]
    [TestCase("DLBACK_2020", "DLBACK")]
    [TestCase("STS", "STS")]
    [TestCase("STS_1992", "STS")]
    [TestCase("STS_2019", "STS")]
    [TestCase("STSBACK", "STSBACK")]
    [TestCase("STSBACK_2019", "STSBACK")]
    [TestCase("EXTPASSPORT_2003", "")]
    [TestCase("SNILS", "")]
    [TestCase("BIRTHCERT", "")]
    [TestCase("NONE", "")]
    [TestCase("", "")]
    [TestCase(null, "")]
    [TestCase("INTPASSPORTFOO", "")]
    [TestCase("DLFOO", "")]
    [TestCase("STSFOO", "")]
    public void DocSideFamilyClassifiesKnownAndUnknownTypes(string? docType, string expected)
    {
        Assert.That(LinkedDocuments.DocSideFamily(docType), Is.EqualTo(expected));
    }

    [TestCase("INTPASSPORT_2021", "INTPASSPORTADDR")]
    [TestCase("INTPASSPORTADDR_2011", "INTPASSPORT")]
    [TestCase("DL_2014", "DLBACK")]
    [TestCase("DLBACK_2020", "DL")]
    [TestCase("STS_2019", "STSBACK")]
    [TestCase("STSBACK_1992", "STS")]
    [TestCase("EXTPASSPORT_2003", "")]
    [TestCase("NONE", "")]
    public void CompanionFamilyReturnsComplementarySide(string docType, string expected)
    {
        Assert.That(LinkedDocuments.CompanionFamily(docType), Is.EqualTo(expected));
    }

    [TestCase("INTPASSPORT_2021", "INTPASSPORTADDR_2021", true)]
    [TestCase("INTPASSPORTADDR_1997", "INTPASSPORT_2011", true)]
    [TestCase("DL_2014", "DLBACK_2014", true)]
    [TestCase("DLBACK_2011", "DL_2020", true)]
    [TestCase("STS_2019", "STSBACK_2019", true)]
    [TestCase("STSBACK_1992", "STS_2019", true)]
    [TestCase("INTPASSPORT_2021", "INTPASSPORT_2021", false)]
    [TestCase("INTPASSPORT_2021", "STSBACK_2019", false)]
    [TestCase("DL_2014", "INTPASSPORTADDR_2011", false)]
    [TestCase("STS_2019", "DLBACK_2014", false)]
    [TestCase("EXTPASSPORT_2003", "EXTPASSPORT_2003", false)]
    [TestCase("SNILS", "INTPASSPORTADDR", false)]
    [TestCase("NONE", "NONE", false)]
    public void CanLinkChecksCompatibility(string a, string b, bool expected)
    {
        Assert.That(LinkedDocuments.CanLink(a, b), Is.EqualTo(expected));
        Assert.That(LinkedDocuments.CanLink(b, a), Is.EqualTo(expected));
    }

    [Test]
    public void MergePassportPreservesIssuerAndRemapsRegistrationAuthority()
    {
        Results passport = MakeResults(
            "INTPASSPORT_2021",
            ocr: new()
            {
                ["Last_name_ru"] = "ИВАНОВ",
                ["Issue_organization_ru"] = "ГУ МВД РОССИИ ПО Г. МОСКВЕ",
                ["Issue_organisation_code"] = "770-021",
                ["Issue_date"] = "15.05.2020",
            },
            ocrNormalized: new()
            {
                ["Issue_date"] = "15.05.2020",
            },
            fieldChecks: new()
            {
                ["Issue_organisation_code"] = Verdict("verified"),
            });

        Results addr = MakeResults(
            "INTPASSPORTADDR_2021",
            ocr: new()
            {
                ["Issue_organization_ru"] = "ОУФМС РОССИИ ПО МОСКОВСКОЙ ОБЛ.",
                ["Issue_organisation_code"] = "500-010",
                ["Address_ru"] = "Г. ХИМКИ, УЛ. ЛЕНИНА, Д. 1",
                ["Reg_date"] = "01.02.2022",
            },
            ocrNormalized: new()
            {
                ["Reg_date"] = "01.02.2022",
                ["Issue_organisation_code"] = "500-010",
            },
            fieldChecks: new()
            {
                ["Issue_organization_ru"] = Verdict("unchecked"),
                ["Issue_organisation_code"] = Verdict("unchecked"),
                ["Address_ru"] = Verdict("unchecked"),
            });

        LinkedDocumentResult merged = LinkedDocuments.Merge(passport, addr);

        Assert.That(merged.Primary, Is.SameAs(passport));
        Assert.That(merged.Secondary, Is.SameAs(addr));
        Assert.That(merged.PrimaryFamily, Is.EqualTo("INTPASSPORT"));
        Assert.That(merged.SecondaryFamily, Is.EqualTo("INTPASSPORTADDR"));
        Assert.That(merged.LicenceNumberMatch, Is.EqualTo("not_applicable"));

        Assert.That(merged.Ocr["Issue_organization_ru"], Is.EqualTo("ГУ МВД РОССИИ ПО Г. МОСКВЕ"));
        Assert.That(merged.Ocr["Issue_organisation_code"], Is.EqualTo("770-021"));
        Assert.That(merged.Ocr["Reg_organization_ru"], Is.EqualTo("ОУФМС РОССИИ ПО МОСКОВСКОЙ ОБЛ."));
        Assert.That(merged.Ocr["Reg_organisation_code"], Is.EqualTo("500-010"));
        Assert.That(merged.Ocr["Address_ru"], Is.EqualTo("Г. ХИМКИ, УЛ. ЛЕНИНА, Д. 1"));

        Assert.That(merged.OcrNormalized["Issue_date"], Is.EqualTo("15.05.2020"));
        Assert.That(merged.OcrNormalized["Reg_date"], Is.EqualTo("01.02.2022"));
        Assert.That(merged.OcrNormalized["Reg_organisation_code"], Is.EqualTo("500-010"));
        Assert.That(merged.OcrNormalized.ContainsKey("Issue_organisation_code"), Is.False);

        Assert.That(merged.FieldChecks["Issue_organisation_code"].Status, Is.EqualTo("verified"));
        Assert.That(merged.FieldChecks["Reg_organization_ru"].Status, Is.EqualTo("unchecked"));
        Assert.That(merged.FieldChecks["Reg_organisation_code"].Status, Is.EqualTo("unchecked"));
        Assert.That(merged.FieldChecks.ContainsKey("Issue_organization_ru"), Is.False);

        // Input objects must remain untouched.
        Assert.That(passport.Ocr.ContainsKey("Reg_organization_ru"), Is.False);
        Assert.That(addr.Ocr["Issue_organization_ru"], Is.EqualTo("ОУФМС РОССИИ ПО МОСКОВСКОЙ ОБЛ."));
    }

    [Test]
    public void MergePassportDoesNotPopulateIssuerFromAddressPageWhenPrimaryLacksIssuer()
    {
        Results passport = MakeResults("INTPASSPORT_2011", ocr: new() { ["Last_name_ru"] = "ПЕТРОВ" });
        Results addr = MakeResults(
            "INTPASSPORTADDR",
            ocr: new()
            {
                ["Issue_organization_ru"] = "ОТДЕЛ УФМС",
                ["Issue_organisation_code"] = "770-099",
            });

        LinkedDocumentResult merged = LinkedDocuments.Merge(addr, passport);

        Assert.That(merged.Primary, Is.SameAs(passport));
        Assert.That(merged.Secondary, Is.SameAs(addr));
        Assert.That(merged.Ocr.ContainsKey("Issue_organization_ru"), Is.False);
        Assert.That(merged.Ocr.ContainsKey("Issue_organisation_code"), Is.False);
        Assert.That(merged.Ocr["Reg_organization_ru"], Is.EqualTo("ОТДЕЛ УФМС"));
        Assert.That(merged.Ocr["Reg_organisation_code"], Is.EqualTo("770-099"));
    }

    [Test]
    public void MergeCanonicalizesReverseScanOrderForAllPairs()
    {
        Results addr = MakeResults("INTPASSPORTADDR_2021");
        Results passport = MakeResults("INTPASSPORT_2021");
        LinkedDocumentResult p = LinkedDocuments.Merge(addr, passport);
        Assert.That(p.Primary, Is.SameAs(passport));
        Assert.That(p.Secondary, Is.SameAs(addr));

        Results dlBack = MakeResults("DLBACK_2014");
        Results dlFront = MakeResults("DL_2014");
        LinkedDocumentResult d = LinkedDocuments.Merge(dlBack, dlFront);
        Assert.That(d.Primary, Is.SameAs(dlFront));
        Assert.That(d.Secondary, Is.SameAs(dlBack));

        Results stsBack = MakeResults("STSBACK_2019");
        Results stsFront = MakeResults("STS_2019");
        LinkedDocumentResult s = LinkedDocuments.Merge(stsBack, stsFront);
        Assert.That(s.Primary, Is.SameAs(stsFront));
        Assert.That(s.Secondary, Is.SameAs(stsBack));
    }

    [Test]
    public void MergeDlComputesLicenceNumberMatchMismatchAndNotApplicable()
    {
        Results front = MakeResults("DL_2020", ocr: new() { ["Licence_number"] = "99 12 345678", ["Last_name_ru"] = "СИДОРОВ" });
        Results backMatch = MakeResults("DLBACK_2020", ocr: new() { ["Licence_number"] = "9912-345678", ["Categories"] = "B" });
        Results backMismatch = MakeResults("DLBACK_2020", ocr: new() { ["Licence_number"] = "99 12 345679" });
        Results backNoNumber = MakeResults("DLBACK_2020", ocr: new() { ["Categories"] = "B" });

        LinkedDocumentResult matched = LinkedDocuments.Merge(front, backMatch);
        Assert.That(matched.LicenceNumberMatch, Is.EqualTo("matched"));
        Assert.That(matched.Ocr["Categories"], Is.EqualTo("B"));
        Assert.That(matched.Ocr["Licence_number"], Is.EqualTo("99 12 345678"));

        LinkedDocumentResult mismatch = LinkedDocuments.Merge(front, backMismatch);
        Assert.That(mismatch.LicenceNumberMatch, Is.EqualTo("mismatch"));

        LinkedDocumentResult notApplicable = LinkedDocuments.Merge(front, backNoNumber);
        Assert.That(notApplicable.LicenceNumberMatch, Is.EqualTo("not_applicable"));
    }

    [Test]
    public void MergeStsFoldsCyrillicHomoglyphsForLicenceNumberMatchAndReportsMismatch()
    {
        // Cyrillic "АВСЕТ" / "99АВ" vs Latin "ABCET" / "99AB"
        Results front = MakeResults("STS_2019", ocr: new() { ["Licence_number"] = "99 АВ 123456", ["Plate_number"] = "А001АА77" });
        Results backHomoglyph = MakeResults("STSBACK_2019", ocr: new() { ["Licence_number"] = "99ab-123456", ["Owner_ru"] = "ИВАНОВ" });
        Results backMismatch = MakeResults("STSBACK_2019", ocr: new() { ["Licence_number"] = "99 AC 123456" });
        Results backPunctuationOnly = MakeResults("STSBACK_2019", ocr: new() { ["Licence_number"] = " --- " });

        LinkedDocumentResult matched = LinkedDocuments.Merge(front, backHomoglyph);
        Assert.That(matched.LicenceNumberMatch, Is.EqualTo("matched"));
        Assert.That(matched.Ocr["Plate_number"], Is.EqualTo("А001АА77"));
        Assert.That(matched.Ocr["Owner_ru"], Is.EqualTo("ИВАНОВ"));

        LinkedDocumentResult mismatch = LinkedDocuments.Merge(front, backMismatch);
        Assert.That(mismatch.LicenceNumberMatch, Is.EqualTo("mismatch"));

        LinkedDocumentResult na = LinkedDocuments.Merge(front, backPunctuationOnly);
        Assert.That(na.LicenceNumberMatch, Is.EqualTo("not_applicable"));
    }

    [Test]
    public void MergeStsOrMergesLeasingFlag()
    {
        Results frontFalse = MakeResults("STS_2019", leasing: false);
        Results backTrue = MakeResults("STSBACK_2019", leasing: true);
        Assert.That(LinkedDocuments.Merge(frontFalse, backTrue).Leasing, Is.True);

        Results frontTrue = MakeResults("STS_2019", leasing: true);
        Results backFalse = MakeResults("STSBACK_2019", leasing: false);
        Assert.That(LinkedDocuments.Merge(frontTrue, backFalse).Leasing, Is.True);

        Assert.That(LinkedDocuments.Merge(frontFalse, backFalse).Leasing, Is.False);
    }

    [Test]
    public void MergeRejectsIncompatiblePairsAndNulls()
    {
        Results passport = MakeResults("INTPASSPORT_2021");
        Results stsBack = MakeResults("STSBACK_2019");
        Results snils = MakeResults("SNILS");

        Assert.Throws<ArgumentException>(() => LinkedDocuments.Merge(passport, stsBack));
        Assert.Throws<ArgumentException>(() => LinkedDocuments.Merge(passport, passport));
        Assert.Throws<ArgumentException>(() => LinkedDocuments.Merge(snils, MakeResults("INTPASSPORTADDR")));
        Assert.Throws<ArgumentNullException>(() => LinkedDocuments.Merge(null!, passport));
        Assert.Throws<ArgumentNullException>(() => LinkedDocuments.Merge(passport, null!));
    }

    [Test]
    public void MergeFillsEmptyPrimaryValuesWithoutOverwritingNonEmptyPrimaryValues()
    {
        Results front = MakeResults(
            "STS_2019",
            ocr: new()
            {
                ["Brand"] = "TOYOTA",
                ["Color"] = "",
            });
        Results back = MakeResults(
            "STSBACK_2019",
            ocr: new()
            {
                ["Brand"] = "OTHER",
                ["Color"] = "БЕЛЫЙ",
            });

        LinkedDocumentResult merged = LinkedDocuments.Merge(front, back);
        Assert.That(merged.Ocr["Brand"], Is.EqualTo("TOYOTA"));
        Assert.That(merged.Ocr["Color"], Is.EqualTo("БЕЛЫЙ"));
    }
}
