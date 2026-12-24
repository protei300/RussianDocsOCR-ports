using System.Text;
using System.Text.RegularExpressions;

namespace RussianDocs.DocumentProcessing.Pipeline;

/// <summary>
/// Agreement between one visual field on a Russian visa sticker and the corresponding MRZ value.
/// </summary>
/// <param name="Agrees">Whether the page field agrees with the zone value.</param>
/// <param name="Reference">The value from the zone.</param>
/// <param name="ZonePart">Name of the check digit covering the value, or null for sex (which has none).</param>
public sealed record VisaPageAgreement(bool Agrees, string Reference, string? ZonePart);

/// <summary>
/// Machine-readable zone of the Russian visa sticker (VISA-1 .. VISA-6). Port of
/// <c>validation/visa_mrz.py</c>.
///
/// <para>
/// Two lines of 44 characters, but NOT the ICAO MRV-A layout:
/// </para>
/// <list type="bullet">
/// <item>
/// Line 1: <c>V</c>, then <c>surname&lt;&lt;given&lt;names</c> (42 chars), then a check digit over the
/// name area. Names are the RUSSIAN spelling written with the order No. 279 table
/// (<see cref="MrzChecks.ZoneLetters"/>), not the Latin name printed on the sticker.
/// </item>
/// <item>
/// Line 2: passport number (12) + digit, nationality (3), birth date DDMMYY + digit, sex (1),
/// invitation number (9) + digit, visa ID (9) + digit. No composite check digit.
/// </item>
/// </list>
/// </summary>
public static class VisaMrz
{
    /// <summary>Line-2 layout: (name, payload start, payload end, check-digit position).</summary>
    private static readonly (string Name, int Start, int End, int DigitPos)[] Line2Fields =
    [
        ("passport_number", 0, 12, 12),
        ("birth_date", 16, 22, 22),
        ("invitation_number", 24, 33, 33),
        ("visa_id", 34, 43, 43),
    ];

    private const int NameStart = 1;
    private const int NameEnd = 43;
    private const int NameDigitPos = 43;

    private static readonly Regex ShortStayDate = new(
        @"\A([0-9]{2}\.[0-9]{2}\.)([0-9]{2})\z",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Zone characters to Cyrillic (one-to-one inverse of <see cref="MrzChecks.ZoneLetters"/>).</summary>
    private static readonly Dictionary<char, char> Cyrillic =
        MrzChecks.ZoneLetters.ToDictionary(kv => kv.Value, kv => kv.Key);

    /// <summary>
    /// Whether the zone is a Russian visa's rather than an ICAO one.
    ///
    /// <para>
    /// ICAO visas also start with <c>V</c>. They either continue with a filler (<c>V&lt;</c>) or, with a
    /// subtype letter, still have the birth date at positions 13-18 of line 2, where this layout has the
    /// nationality.
    /// </para>
    /// </summary>
    public static bool IsVisaZone(string? mrzText)
    {
        List<string> lines = MrzChecks.SplitLines(mrzText);
        if (lines.Count == 0 || lines[0][0] != 'V' || (lines[0].Length > 1 && lines[0][1] == MrzChecks.Filler))
        {
            return false;
        }
        return !(lines.Count > 1 && lines[1].Length == MrzChecks.LineLen && MrzChecks.IsAsciiDigit(lines[1][13]));
    }

    private static bool DigitOk(string payload, char digit)
    {
        int? expected = MrzChecks.CheckDigit(payload);
        return expected is not null && expected.Value.ToString() == digit.ToString();
    }

    /// <summary>
    /// The table has no 0 and no 1, so in the name area they can only be a misread O and I. A repair is
    /// accepted ONLY when the check digit proves it; otherwise the reading is returned untouched.
    /// </summary>
    private static (string Area, bool Repaired) NameArea(string line1)
    {
        string area = line1[NameStart..NameEnd];
        char digit = line1[NameDigitPos];
        if (!DigitOk(area, digit))
        {
            string repaired = area.Replace('0', 'O').Replace('1', 'I');
            if (repaired != area && DigitOk(repaired, digit))
            {
                return (repaired, true);
            }
        }
        return (area, false);
    }

    private static string TranslateToCyrillic(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            sb.Append(Cyrillic.TryGetValue(c, out char cyr) ? cyr : c);
        }
        return sb.ToString();
    }

    private static string? StripFillers(string text) =>
        MrzChecks.NullIfEmpty(MrzChecks.PyStrip(text.Replace(MrzChecks.Filler, ' ')));

    /// <summary>
    /// Verify the five check digits. Same shape as <see cref="MrzChecks.Validate(string, DateOnly?)"/>.
    ///
    /// <para>
    /// <see cref="MrzChecks.Validation.Checks"/> are about the zone AS READ: a name area that passes only
    /// after <c>0/1 -&gt; O/I</c> is still <c>failed</c> there. <see cref="MrzChecks.Validation.NameRepaired"/>
    /// tells that case apart, and <see cref="MrzChecks.Validation.Fields"/> then carries the repaired names.
    /// </para>
    /// </summary>
    public static MrzChecks.Validation Validate(string? mrzText, DateOnly? today = null)
    {
        List<string> lines = MrzChecks.SplitLines(mrzText);
        var checks = new Dictionary<string, string>(StringComparer.Ordinal);
        if (lines.Count != 2)
        {
            return new MrzChecks.Validation(false, checks, lines.Count, "expected 2 lines");
        }
        for (int number = 1; number <= 2; number++)
        {
            string line = lines[number - 1];
            if (line.Length != MrzChecks.LineLen || !line.All(MrzChecks.IsMrzChar))
            {
                return new MrzChecks.Validation(false, checks, lines.Count,
                    $"line {number} malformed (len={line.Length})");
            }
        }

        string line1 = lines[0];
        string line2 = lines[1];
        checks["name"] = DigitOk(line1[NameStart..NameEnd], line1[NameDigitPos]) ? MrzChecks.Ok : "failed";
        foreach ((string name, int start, int end, int digitPos) in Line2Fields)
        {
            checks[name] = DigitOk(line2[start..end], line2[digitPos]) ? MrzChecks.Ok : "failed";
        }

        (_, bool nameRepaired) = NameArea(line1);
        bool ok = checks.Values.All(v => v == MrzChecks.Ok);
        Dictionary<string, string?> fields = Parse(mrzText, today);
        return new MrzChecks.Validation(ok, checks, lines.Count, null, fields, nameRepaired);
    }

    /// <summary>
    /// Field values carried by the zone. Missing/malformed parts come back null.
    /// <c>surname</c>/<c>given_names</c> are as the zone writes them; <c>*_ru</c> are the same names turned
    /// back into Cyrillic. <c>given_names</c> includes the patronymic when there is one.
    /// </summary>
    public static Dictionary<string, string?> Parse(string? mrzText, DateOnly? today = null)
    {
        List<string> lines = MrzChecks.SplitLines(mrzText);
        var fields = new Dictionary<string, string?>(StringComparer.Ordinal);
        if (lines.Count > 0 && lines[0].Length == MrzChecks.LineLen)
        {
            (string area, _) = NameArea(lines[0]);
            int split = area.IndexOf("<<", StringComparison.Ordinal);
            string surnameRaw = split < 0 ? area : area[..split];
            string givenRaw = split < 0 ? "" : area[(split + 2)..];
            fields["document_type"] = lines[0][0].ToString();
            string? surname = StripFillers(surnameRaw);
            string? given = StripFillers(givenRaw);
            fields["surname"] = surname;
            fields["given_names"] = given;
            fields["surname_ru"] = surname is not null ? TranslateToCyrillic(surname) : null;
            fields["given_names_ru"] = given is not null ? TranslateToCyrillic(given) : null;
        }
        if (lines.Count > 1 && lines[1].Length == MrzChecks.LineLen)
        {
            string line2 = lines[1];
            string birth = line2[16..22];
            int currentYear = (today ?? DateOnly.FromDateTime(DateTime.Now)).Year;
            fields["passport_number"] = MrzChecks.NullIfEmpty(line2[0..12].Replace("<", ""));
            fields["nationality"] = MrzChecks.NullIfEmpty(line2[13..16].Replace("<", ""));
            // DDMMYY here, YYMMDD in every ICAO zone.
            fields["birth_date"] = MrzChecks.MrzDate(
                string.Concat(birth.AsSpan(4, 2), birth.AsSpan(2, 2), birth.AsSpan(0, 2)),
                "past", currentYear);
            fields["sex"] = line2[23] is 'M' or 'F' ? line2[23].ToString() : null;
            fields["invitation_number"] = MrzChecks.NullIfEmpty(line2[24..33].Replace("<", ""));
            fields["visa_id"] = MrzChecks.NullIfEmpty(line2[34..43].Replace("<", ""));
        }
        return fields;
    }

    /// <summary>
    /// A visa's stay date with the century written out (<c>dd.mm.yy -&gt; dd.mm.20yy</c>); anything else
    /// unchanged. The «24» series of the blank prints <c>24.05.25</c>; a stay period on this sticker is
    /// always 20xx. The birth date is left alone: its century is not known from the field.
    /// </summary>
    public static string VisaDate(string field, string text)
    {
        if (field is "Stay_from" or "Stay_to")
        {
            Match match = ShortStayDate.Match(MrzChecks.PyStrip(text));
            if (match.Success)
            {
                return $"{match.Groups[1].Value}20{match.Groups[2].Value}";
            }
        }
        return text;
    }

    private static string Alnum(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char c in text.ToUpperInvariant())
        {
            if (c is >= 'A' and <= 'Z' or >= '0' and <= '9')
            {
                sb.Append(c);
            }
        }
        return sb.ToString();
    }

    /// <summary>
    /// The number after the office's letters: <c>Д2П000000 -&gt; 000000</c>. The office part may itself
    /// hold a digit, and its letters are read by different alphabets on the two sides, so only the closing
    /// run is used.
    /// </summary>
    private static string LastDigits(string text)
    {
        var compact = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            if (!MrzChecks.IsPySpace(c) && c != MrzChecks.Filler)
            {
                compact.Append(c);
            }
        }
        int end = compact.Length;
        int start = end;
        while (start > 0 && MrzChecks.IsAsciiDigit(compact[start - 1]))
        {
            start--;
        }
        return start < end ? compact.ToString(start, end - start) : "";
    }

    /// <summary>
    /// Zone against page: <c>{page field: (agrees, zone value, zone part)}</c>. Only fields present on
    /// both sides. <c>ZonePart</c> names the check digit that covers the value, null for sex (which has
    /// none).
    /// </summary>
    public static Dictionary<string, VisaPageAgreement> PageAgreement(
        IReadOnlyDictionary<string, string?> fields,
        IReadOnlyDictionary<string, string>? ocr)
    {
        var result = new Dictionary<string, VisaPageAgreement>(StringComparer.Ordinal);

        string? Page(string name)
        {
            if (ocr is null || !ocr.TryGetValue(name, out string? value) || value is null)
            {
                return null;
            }
            string stripped = MrzChecks.PyStrip(value);
            return stripped.Length == 0 ? null : stripped;
        }

        string? number = fields.GetValueOrDefault("passport_number");
        string? visaId = fields.GetValueOrDefault("visa_id");
        string? birthDate = fields.GetValueOrDefault("birth_date");
        string? sex = fields.GetValueOrDefault("sex");

        string? text = Page("Licence_number");
        if (!string.IsNullOrEmpty(number) && text is not null)
        {
            result["Licence_number"] = new VisaPageAgreement(Alnum(text) == number, number, "passport_number");
        }
        text = Page("Birth_date");
        if (!string.IsNullOrEmpty(birthDate) && text is not null)
        {
            result["Birth_date"] = new VisaPageAgreement(
                Dates.CanonicalDate("Birth_date", text) == birthDate, birthDate, "birth_date");
        }
        text = Page("Visa_number");
        if (!string.IsNullOrEmpty(visaId))
        {
            string zoneDigits = LastDigits(visaId);
            if (zoneDigits.Length > 0 && text is not null)
            {
                result["Visa_number"] = new VisaPageAgreement(
                    LastDigits(text) == zoneDigits, visaId, "visa_id");
            }
        }
        foreach (string name in new[] { "Sex_en", "Sex_ru" })
        {
            text = Page(name);
            if (!string.IsNullOrEmpty(sex) && text is not null)
            {
                bool agrees = MrzChecks.SexTokens.TryGetValue(text.ToUpperInvariant(), out string? letter)
                              && letter == sex;
                result[name] = new VisaPageAgreement(agrees, sex, null);
            }
        }
        return result;
    }

    /// <summary>
    /// The zone against the printed fields. Same shape as <see cref="MrzChecks.CrossCheck"/>.
    /// <c>Last_name_en</c>/<c>First_name_en</c> are not compared: the zone holds the Russian spelling, so a
    /// correctly read Latin name never matches it.
    /// </summary>
    public static MrzChecks.CrossCheckResult CrossCheck(
        string? mrzText,
        IReadOnlyDictionary<string, string>? ocr,
        DateOnly? today = null)
    {
        Dictionary<string, VisaPageAgreement> agreement = PageAgreement(Parse(mrzText, today), ocr);
        var checks = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach ((string name, VisaPageAgreement entry) in agreement)
        {
            checks[name] = entry.Agrees ? MrzChecks.Ok : "mismatch";
        }
        bool? ok = checks.Count > 0 ? checks.Values.All(v => v == MrzChecks.Ok) : null;
        return new MrzChecks.CrossCheckResult(ok, checks);
    }
}
