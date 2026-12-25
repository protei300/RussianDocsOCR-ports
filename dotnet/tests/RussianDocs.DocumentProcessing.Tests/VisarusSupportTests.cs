using RussianDocs.DocumentProcessing.Pipeline;
using RussianDocs.DocumentProcessing.ViewModel;

namespace RussianDocs.DocumentProcessing.Tests;

/// <summary>
/// Russian visa (<c>VISARUS_ALL</c>) support:
/// <list type="bullet">
/// <item><see cref="OcrOptions.For"/> routing (<c>OCROptionsVISARUS</c>), <c>NeededSplit</c>,
/// <c>ExtraDates</c>, engine lists.</item>
/// <item><see cref="VisaMrz"/> zone detection, 5 check digits, <c>0/1 -&gt; O/I</c> name repair,
/// Cyrillic decoding (<see cref="MrzChecks.ZoneLetters"/>), <c>DDMMYY</c> birth date,
/// <see cref="VisaMrz.VisaDate"/> 2-digit stay year expansion, <see cref="VisaMrz.CrossCheck"/>,
/// and <see cref="MrzChecks.Validate(IReadOnlyDictionary{string, string}?, DateOnly?)"/> dispatch.</item>
/// <item><see cref="FieldChecks"/> verdicts for the <c>VISARUS</c> family (<c>VISA-1..VISA-6</c>,
/// <c>GEN-1</c>, <c>GEN-2</c>).</item>
/// <item><see cref="Labels"/> display names, monospace scripts, and canonical reading order.</item>
/// </list>
/// Mirrors <c>tests/test_visarus_support.py</c> and <c>tests/test_visa_mrz.py</c>.
/// </summary>
[TestFixture]
public class VisarusSupportTests
{
    private static readonly DateOnly Today = new(2026, 12, 1);

    private static string MakeZone(
        string name = "OBRAZEC<<IM8",
        string passport = "E00000000",
        string nationality = "CHN",
        string birth = "010190",
        string sex = "M",
        string invitation = "",
        string visaId = "D2P000000")
    {
        static string Digit(string s) => MrzChecks.CheckDigit(s)!.Value.ToString();
        string area = name.PadRight(42, '<');
        string number = passport.PadRight(12, '<');
        string invited = invitation.PadRight(9, '<');
        return $"V{area}{Digit(area)}\n"
               + $"{number}{Digit(number)}{nationality}{birth}{Digit(birth)}{sex}"
               + $"{invited}{Digit(invited)}{visaId}{Digit(visaId)}";
    }

    private static readonly string Visa = MakeZone();

    private static readonly Dictionary<string, string> Page = new(StringComparer.Ordinal)
    {
        ["MRZ"] = Visa,
        ["Visa_number"] = "Д2П000000",
        ["Licence_number"] = "E00000000",
        ["Citizenship"] = "КИТАЙ",
        ["Last_name_en"] = "OBRAZETS",
        ["First_name_en"] = "IMIA",
        ["Birth_date"] = "01.01.1990",
        ["Sex_en"] = "МУЖ",
        ["Stay_from"] = "24.05.2025",
        ["Stay_to"] = "24.12.2025",
    };

    private static Dictionary<string, string> With(
        Dictionary<string, string> source,
        params (string Key, string Value)[] changes)
    {
        var copy = new Dictionary<string, string>(source, StringComparer.Ordinal);
        foreach ((string key, string value) in changes)
        {
            copy[key] = value;
        }
        return copy;
    }

    // ---- OcrOptions ------------------------------------------------------------------------------

    [TestCase("VISARUS_ALL")]
    [TestCase("VISARUS")]
    [TestCase("visarus_all")]
    public void MakeOptions_RoutesVisarusCaseInsensitively(string docType)
    {
        OcrOptions opts = OcrOptions.For(docType);

        Assert.Multiple(() =>
        {
            Assert.That(opts.NeededSplit, Is.EqualTo(new[]
            {
                "Last_name_ru", "First_name_ru", "Last_name_en", "First_name_en",
                "Citizenship", "Visit_purpose", "Inviting_party",
            }));
            Assert.That(opts.ExtraDates, Is.EqualTo(new[] { "Stay_from", "Stay_to" }));
            Assert.That(opts.EnFields, Is.EqualTo(new[]
            {
                "Last_name_en", "First_name_en", "Licence_number", "Issue_date",
                "Birth_date", "Stay_from", "Stay_to", "Invitation_number", "MRZ",
            }));
            Assert.That(opts.RuFields, Is.EqualTo(new[]
            {
                "Last_name_ru", "First_name_ru", "Citizenship", "Visa_number",
                "Sex_ru", "Visit_purpose", "Inviting_party",
            }));
            Assert.That(opts.RuFields, Does.Contain("Visa_number"));
            Assert.That(opts.NeededSplit, Does.Not.Contain("Visa_number"));
            Assert.That(opts.EnFields, Does.Contain("Licence_number"));
            Assert.That(opts.NeededSplit, Does.Not.Contain("Licence_number"));
            Assert.That(opts.EnFields, Does.Contain("MRZ"));
            Assert.That(opts.NeededSplit, Does.Not.Contain("MRZ"));
            Assert.That(opts.NeedsLicenceRotation, Is.False);
            Assert.That(opts.HasAddress, Is.False);
        });
    }

    [Test]
    public void NormalizeDates_UsesExtraDatesForFourDigitStayDatesAndLeavesTwoDigitUnresolved()
    {
        OcrOptions opts = OcrOptions.For("VISARUS_ALL");
        var ocr = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["Birth_date"] = "31.03.1997",
            ["Issue_date"] = "28.04.25",
            ["Stay_from"] = "12.05.25",
            ["Stay_to"] = "11.06.2025",
        };

        Dictionary<string, string> normalized = Dates.NormalizeDates(ocr, ocr.Keys, opts.ExtraDates);

        Assert.Multiple(() =>
        {
            Assert.That(normalized.GetValueOrDefault("Birth_date"), Is.EqualTo("31.03.1997"));
            Assert.That(normalized.GetValueOrDefault("Stay_to"), Is.EqualTo("11.06.2025"));
            Assert.That(normalized.ContainsKey("Issue_date"), Is.False);
            Assert.That(normalized.ContainsKey("Stay_from"), Is.False);
        });
    }

    // ---- VisaMrz ---------------------------------------------------------------------------------

    [Test]
    public void LayoutIsPinnedByLiteralZone()
    {
        const string literal = "VOBRAZEC<<IM8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<1\n"
                               + "E00000000<<<8CHN0101907M<<<<<<<<<0D2P0000002";
        Assert.That(Visa, Is.EqualTo(literal));

        MrzChecks.Validation result = VisaMrz.Validate(literal, Today);
        Assert.Multiple(() =>
        {
            Assert.That(result.Ok, Is.True);
            Assert.That(result.Error, Is.Null);
            Assert.That(result.Lines, Is.EqualTo(2));
            Assert.That(result.NameRepaired, Is.False);
            Assert.That(result.Checks, Is.EquivalentTo(new Dictionary<string, string>
            {
                ["name"] = "ok",
                ["passport_number"] = "ok",
                ["birth_date"] = "ok",
                ["invitation_number"] = "ok",
                ["visa_id"] = "ok",
            }));
        });
    }

    [Test]
    public void ParseFields_ExtractsEveryZonePartAndDecodesCyrillic()
    {
        Dictionary<string, string?> fields = VisaMrz.Parse(
            MakeZone(invitation: "2F0000001", sex: "F"), Today);

        Assert.That(fields, Is.EquivalentTo(new Dictionary<string, string?>
        {
            ["document_type"] = "V",
            ["surname"] = "OBRAZEC",
            ["given_names"] = "IM8",
            ["surname_ru"] = "ОБРАЗЕЦ",
            ["given_names_ru"] = "ИМЯ",
            ["passport_number"] = "E00000000",
            ["nationality"] = "CHN",
            ["birth_date"] = "01.01.1990",
            ["sex"] = "F",
            ["invitation_number"] = "2F0000001",
            ["visa_id"] = "D2P000000",
        }));
    }

    [Test]
    public void BirthDate_IsDayFirst()
    {
        Assert.That(VisaMrz.Parse(MakeZone(birth: "310785"), Today)["birth_date"], Is.EqualTo("31.07.1985"));
        Assert.That(VisaMrz.Parse(MakeZone(birth: "850731"), Today)["birth_date"], Is.Null);
    }

    [Test]
    public void Names_DecodeCyrillicOrder279Digits()
    {
        Dictionary<string, string?> fields = VisaMrz.Parse(MakeZone("47KIN9<<6L9VIRA<73ENOVNA"), Today);
        Assert.Multiple(() =>
        {
            Assert.That(fields["surname_ru"], Is.EqualTo("ШЮКИНЬ"));
            Assert.That(fields["given_names_ru"], Is.EqualTo("ЭЛЬВИРА ЮЧЕНОВНА"));
        });
    }

    [TestCase(0, 2, "name")]
    [TestCase(1, 1, "passport_number")]
    [TestCase(1, 16, "birth_date")]
    [TestCase(1, 24, "invitation_number")]
    [TestCase(1, 40, "visa_id")]
    public void OneWrongCharacter_FailsItsOwnDigitOnly(int lineIndex, int position, string expectedPart)
    {
        string[] lines = Visa.Split('\n');
        char oldChar = lines[lineIndex][position];
        char newChar = oldChar != '7' ? '7' : '8';
        lines[lineIndex] = lines[lineIndex][..position] + newChar + lines[lineIndex][(position + 1)..];

        MrzChecks.Validation result = VisaMrz.Validate(string.Join('\n', lines), Today);
        string[] failed = [.. result.Checks.Where(kv => kv.Value == "failed").Select(kv => kv.Key)];

        Assert.Multiple(() =>
        {
            Assert.That(result.Ok, Is.False);
            Assert.That(failed, Is.EqualTo(new[] { expectedPart }));
        });
    }

    [Test]
    public void NameRepair_AcceptsZeroOneToOIAfterCheckDigitProofOnly()
    {
        string misread = Visa.Replace("OBRAZEC<<IM8", "0BRAZEC<<1M8");
        MrzChecks.Validation repaired = VisaMrz.Validate(misread, Today);
        Assert.Multiple(() =>
        {
            Assert.That(repaired.Checks["name"], Is.EqualTo("failed"));
            Assert.That(repaired.Ok, Is.False);
            Assert.That(repaired.NameRepaired, Is.True);
            Assert.That(repaired.Fields!["surname"], Is.EqualTo("OBRAZEC"));
            Assert.That(repaired.Fields["given_names"], Is.EqualTo("IM8"));
            Assert.That(repaired.Fields["surname_ru"], Is.EqualTo("ОБРАЗЕЦ"));
            Assert.That(repaired.Fields["given_names_ru"], Is.EqualTo("ИМЯ"));
        });

        string hopeless = Visa.Replace("OBRAZEC<<IM8", "0BRAZEK<<1M8");
        MrzChecks.Validation notRepaired = VisaMrz.Validate(hopeless, Today);
        Assert.Multiple(() =>
        {
            Assert.That(notRepaired.Ok, Is.False);
            Assert.That(notRepaired.NameRepaired, Is.False);
            Assert.That(notRepaired.Fields!["surname"], Is.EqualTo("0BRAZEK"));
        });
    }

    [Test]
    public void MalformedZone_ReportsExactError()
    {
        Assert.Multiple(() =>
        {
            MrzChecks.Validation short2 = VisaMrz.Validate(Visa[..^1], Today);
            Assert.That(short2.Ok, Is.False);
            Assert.That(short2.Error, Is.EqualTo("line 2 malformed (len=43)"));

            MrzChecks.Validation short1 = VisaMrz.Validate(Visa[1..], Today);
            Assert.That(short1.Ok, Is.False);
            Assert.That(short1.Error, Is.EqualTo("line 1 malformed (len=43)"));

            MrzChecks.Validation oneLine = VisaMrz.Validate(Visa.Split('\n')[0], Today);
            Assert.That(oneLine.Ok, Is.False);
            Assert.That(oneLine.Error, Is.EqualTo("expected 2 lines"));

            MrzChecks.Validation empty = VisaMrz.Validate("", Today);
            Assert.That(empty.Ok, Is.False);
            Assert.That(empty.Error, Is.EqualTo("expected 2 lines"));
        });
    }

    [Test]
    public void IsVisaZone_DistinguishesRussianVisaFromIcaoAndPassports()
    {
        const string icao2 = "L000000000UTO9001011M3001011<<<<<<<<<<<<<<<<";
        Assert.Multiple(() =>
        {
            Assert.That(VisaMrz.IsVisaZone(Visa), Is.True);
            Assert.That(VisaMrz.IsVisaZone(MakeZone("NUSA<<IM8")), Is.True);
            Assert.That(VisaMrz.IsVisaZone("V<UTOSPECIMEN<<ANNA".PadRight(44, '<') + "\n" + icao2), Is.False);
            Assert.That(VisaMrz.IsVisaZone("VNUTOSPECIMEN<<ANNA".PadRight(44, '<') + "\n" + icao2), Is.False);
            Assert.That(VisaMrz.IsVisaZone("P<RUSROGOVA<<IRINA".PadRight(44, '<')), Is.False);
            Assert.That(VisaMrz.IsVisaZone(""), Is.False);
            Assert.That(VisaMrz.IsVisaZone(null), Is.False);
        });
    }

    [Test]
    public void CrossCheckVisa_ComparesSharedFieldsAndIgnoresOfficeLetters()
    {
        MrzChecks.CrossCheckResult allOk = VisaMrz.CrossCheck(Visa, Page, Today);
        Assert.Multiple(() =>
        {
            Assert.That(allOk.Ok, Is.True);
            Assert.That(allOk.Checks, Is.EquivalentTo(new Dictionary<string, string>
            {
                ["Licence_number"] = "ok",
                ["Birth_date"] = "ok",
                ["Visa_number"] = "ok",
                ["Sex_en"] = "ok",
            }));
        });

        var mutated = With(Page, ("Visa_number", "Д2П000001"));
        mutated.Remove("Birth_date");
        MrzChecks.CrossCheckResult mismatch = VisaMrz.CrossCheck(Visa, mutated, Today);
        Assert.Multiple(() =>
        {
            Assert.That(mismatch.Ok, Is.False);
            Assert.That(mismatch.Checks, Is.EquivalentTo(new Dictionary<string, string>
            {
                ["Licence_number"] = "ok",
                ["Visa_number"] = "mismatch",
                ["Sex_en"] = "ok",
            }));
        });

        MrzChecks.CrossCheckResult nothingCompared = VisaMrz.CrossCheck(
            Visa, new Dictionary<string, string> { ["MRZ"] = Visa }, Today);
        Assert.Multiple(() =>
        {
            Assert.That(nothingCompared.Ok, Is.Null);
            Assert.That(nothingCompared.Checks, Is.Empty);
        });

        string officeZone = MakeZone(visaId: "CAN000123");
        MrzChecks.CrossCheckResult office = VisaMrz.CrossCheck(
            officeZone, new Dictionary<string, string> { ["Visa_number"] = "ГНЧ 000123" }, Today);
        Assert.That(office.Ok, Is.True);
    }

    [Test]
    public void MrzChecksValidate_DispatchesVisaAndPassportLayouts()
    {
        MrzChecks.DocumentValidation? visaResult = MrzChecks.Validate(Page, Today);
        Assert.That(visaResult, Is.Not.Null);
        Assert.Multiple(() =>
        {
            Assert.That(visaResult!.MrzChecksum.Ok, Is.True);
            Assert.That(visaResult.MrzChecksum.Fields!["visa_id"], Is.EqualTo("D2P000000"));
            Assert.That(visaResult.MrzVsVisual.Ok, Is.True);
        });

        var extPassport = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["MRZ"] = "P<RUSROGOVA<<IRINA<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
                      + "7648201572RUS8803148F3105205<<<<<<<<<<<<<<04",
            ["Licence_number"] = "76 4820157",
            ["Birth_date"] = "14.03.1988",
            ["Expiration_date"] = "20.05.2031",
            ["Last_name_en"] = "ROGOVA",
            ["First_name_en"] = "IRINA",
            ["Sex_en"] = "F",
        };
        MrzChecks.DocumentValidation? passportResult = MrzChecks.Validate(extPassport, Today);
        Assert.That(passportResult, Is.Not.Null);
        Assert.Multiple(() =>
        {
            Assert.That(passportResult!.MrzChecksum.Ok, Is.True);
            Assert.That(passportResult.MrzChecksum.Checks.ContainsKey("composite"), Is.True);
            Assert.That(passportResult.MrzVsVisual.Ok, Is.True);
        });

        Assert.That(MrzChecks.Validate(new Dictionary<string, string> { ["Visa_number"] = "Д2П000000" }, Today),
            Is.Null);
    }

    // ---- FieldChecks (VISARUS family) ------------------------------------------------------------

    [Test]
    public void FieldChecks_VerifiesConsistentVisaPageAndMarksOtherFieldsUnchecked()
    {
        Assert.That(FieldChecks.Family("VISARUS_ALL"), Is.EqualTo("VISARUS"));

        Dictionary<string, string> statuses = FieldChecks.Compute(Page, "VISARUS_ALL", Today)
            .ToDictionary(kv => kv.Key, kv => kv.Value.Status);

        Assert.That(statuses, Is.EquivalentTo(new Dictionary<string, string>
        {
            ["MRZ"] = FieldChecks.Unchecked,
            ["Visa_number"] = FieldChecks.Verified,
            ["Licence_number"] = FieldChecks.Verified,
            ["Citizenship"] = FieldChecks.Unchecked,
            ["Last_name_en"] = FieldChecks.Unchecked,
            ["First_name_en"] = FieldChecks.Unchecked,
            ["Birth_date"] = FieldChecks.Verified,
            ["Sex_en"] = FieldChecks.Verified,
            ["Stay_from"] = FieldChecks.Unchecked,
            ["Stay_to"] = FieldChecks.Unchecked,
        }));
    }

    [Test]
    public void FieldChecks_FailedDigitTakesZonePartOutOfPlay()
    {
        string broken = Visa.Replace("D2P0000002", "D2P0000012");
        Dictionary<string, FieldVerdict> verdicts = FieldChecks.Compute(
            With(Page, ("MRZ", broken)), "VISARUS_ALL", Today);

        Assert.Multiple(() =>
        {
            Assert.That(verdicts["MRZ"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(verdicts["MRZ"].Checks.Single().Id, Is.EqualTo("VISA-1"));
            Assert.That(verdicts["Visa_number"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(verdicts["Licence_number"].Status, Is.EqualTo(FieldChecks.Verified));
        });
    }

    [Test]
    public void FieldChecks_RepairedNameIsNotedNotRefuted_AndDoesNotExcuseOtherErrors()
    {
        string misread = Visa.Replace("OBRAZEC<<IM8", "0BRAZEC<<1M8");
        FieldVerdict zone = FieldChecks.Compute(With(Page, ("MRZ", misread)), "VISARUS_ALL", Today)["MRZ"];

        Assert.Multiple(() =>
        {
            Assert.That(zone.Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(zone.Checks.Count, Is.EqualTo(1));
            Assert.That(zone.Checks[0].Id, Is.EqualTo("VISA-1"));
            Assert.That(zone.Checks[0].Kind, Is.EqualTo(FieldChecks.Refuting));
            Assert.That(zone.Checks[0].Result, Is.EqualTo("ok"));
            Assert.That(zone.Notes.Select(n => n.Id), Is.EqualTo(new[] { "VISA-1" }));
            Assert.That(zone.Notes[0].Text,
                Is.EqualTo("name area read with 0/1 for O/I; its check digit holds after the replacement"));
            // Raw validation still reports the zone as failed.
            Assert.That(VisaMrz.Validate(misread, Today).Ok, Is.False);
            Assert.That(FieldChecks.Compute(Page, "VISARUS_ALL", Today)["MRZ"].Notes, Is.Empty);
        });

        string[] badZones =
        [
            Visa.Replace("OBRAZEC<<IM8", "0BRAZEK<<1M8"),
            misread.Replace("D2P0000002", "D2P0000012"),
        ];
        foreach (string bad in badZones)
        {
            FieldVerdict entry = FieldChecks.Compute(With(Page, ("MRZ", bad)), "VISARUS_ALL", Today)["MRZ"];
            Assert.Multiple(() =>
            {
                Assert.That(entry.Status, Is.EqualTo(FieldChecks.Mismatch));
                Assert.That(entry.Notes, Is.Empty);
            });
        }
    }

    [Test]
    public void FieldChecks_HandlesCyrillicSexAndTwoDigitSeries24StayDates()
    {
        var ocr = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["MRZ"] = Visa,
            ["Visa_number"] = "Д2П000000",
            ["Licence_number"] = "E00000000",
            ["Birth_date"] = "01.01.1990",
            ["Sex_ru"] = "МУЖ",
            ["Stay_from"] = "21.08.25",
            ["Stay_to"] = "20.08.28",
        };
        Dictionary<string, FieldVerdict> verdicts = FieldChecks.Compute(ocr, "VISARUS_ALL", new DateOnly(2026, 12, 23));

        Assert.Multiple(() =>
        {
            Assert.That(verdicts["Visa_number"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(verdicts["Licence_number"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(verdicts["Birth_date"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(verdicts["Sex_ru"].Status, Is.EqualTo(FieldChecks.Verified));
            Assert.That(verdicts["Stay_from"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(verdicts["Stay_to"].Status, Is.EqualTo(FieldChecks.Unchecked));
            Assert.That(verdicts["Stay_from"].Checks.Select(c => c.Id),
                Is.EqualTo(new[] { "GEN-1", "GEN-2", "VISA-6" }));
            Assert.That(verdicts["Stay_to"].Checks.Select(c => c.Id),
                Is.EqualTo(new[] { "GEN-1", "VISA-6" }));
        });

        Dictionary<string, FieldVerdict> badStay = FieldChecks.Compute(
            With(ocr, ("Stay_from", "21.08.28"), ("Stay_to", "20.08.25")),
            "VISARUS_ALL", new DateOnly(2026, 12, 23));
        Assert.Multiple(() =>
        {
            Assert.That(badStay["Stay_from"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(badStay["Stay_to"].Status, Is.EqualTo(FieldChecks.Mismatch));
            Assert.That(badStay["Stay_to"].Checks[^1].Id, Is.EqualTo("VISA-6"));
            Assert.That(badStay["Stay_to"].Checks[^1].Result, Is.EqualTo(FieldChecks.Mismatch));
        });

        // Migration card keeps refusing a two-digit year; Birth_date is never century-expanded.
        Dictionary<string, FieldVerdict> card = FieldChecks.Compute(
            new Dictionary<string, string> { ["Stay_from"] = "24.05.25" }, "MIGRATIONCARD_ALL", Today);
        Assert.That(card["Stay_from"].Status, Is.EqualTo(FieldChecks.Mismatch));
        Assert.That(VisaMrz.VisaDate("Birth_date", "01.01.90"), Is.EqualTo("01.01.90"));
        Assert.That(VisaMrz.VisaDate("Stay_from", "24.05.25"), Is.EqualTo("24.05.2025"));
    }

    // ---- Labels ----------------------------------------------------------------------------------

    [Test]
    public void Labels_DisplayScriptAndReadingOrderMatchReference()
    {
        Assert.Multiple(() =>
        {
            Assert.That(Labels.FieldDisplay("Stay_from"), Is.EqualTo("Entry from"));
            Assert.That(Labels.FieldDisplay("Stay_to"), Is.EqualTo("Stay until"));
            Assert.That(Labels.FieldDisplay("Citizenship"), Is.EqualTo("Citizenship"));
            Assert.That(Labels.FieldDisplay("Visa_number"), Is.EqualTo("Visa ID"));
            Assert.That(Labels.FieldDisplay("Visit_purpose"), Is.EqualTo("Purpose of entry"));
            Assert.That(Labels.FieldDisplay("Inviting_party"), Is.EqualTo("Invited by"));
            Assert.That(Labels.FieldDisplay("Invitation_number"), Is.EqualTo("Invitation number"));
            Assert.That(Labels.FieldDisplay("MRZ"), Is.EqualTo("MRZ"));

            Assert.That(Labels.FieldScript("Visa_number"), Is.EqualTo("num"));
            Assert.That(Labels.FieldScript("Stay_from"), Is.EqualTo("num"));
            Assert.That(Labels.FieldScript("Stay_to"), Is.EqualTo("num"));
            Assert.That(Labels.FieldScript("Invitation_number"), Is.EqualTo("num"));
            Assert.That(Labels.FieldScript("Citizenship"), Is.EqualTo("ru"));
            Assert.That(Labels.FieldScript("Visit_purpose"), Is.EqualTo("ru"));
            Assert.That(Labels.FieldScript("Inviting_party"), Is.EqualTo("ru"));
            Assert.That(Labels.FieldScript("MRZ"), Is.EqualTo("ru"));

            List<string> ordered = Labels.OrderFields(
                "VISARUS_ALL",
                ["MRZ", "Stay_to", "Visa_number", "Last_name_ru", "Stay_from", "Licence_number"]);
            Assert.That(ordered, Is.EqualTo(new[]
            {
                "Last_name_ru", "Licence_number", "Visa_number", "Stay_from", "Stay_to", "MRZ",
            }));
        });
    }
}
