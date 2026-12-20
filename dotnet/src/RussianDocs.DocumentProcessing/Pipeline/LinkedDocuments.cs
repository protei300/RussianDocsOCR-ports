using System.Text;

namespace RussianDocs.DocumentProcessing.Pipeline;

/// <summary>
/// Canonical merged view of two complementary sides of the same document produced by
/// <see cref="LinkedDocuments.Merge"/>.
/// </summary>
/// <param name="Primary">Front / main data page (<c>INTPASSPORT</c>, <c>DL</c>, or <c>STS</c>).</param>
/// <param name="Secondary">Back / companion page (<c>INTPASSPORTADDR</c>, <c>DLBACK</c>, or <c>STSBACK</c>).</param>
/// <param name="PrimaryFamily">Normalized side family of <paramref name="Primary"/>.</param>
/// <param name="SecondaryFamily">Normalized side family of <paramref name="Secondary"/>.</param>
/// <param name="Ocr">Merged OCR dictionary (new copy; neither input is mutated).</param>
/// <param name="OcrNormalized">Merged normalized OCR dictionary (new copy).</param>
/// <param name="FieldChecks">Merged field check verdicts (new copy).</param>
/// <param name="Leasing">OR-merged leasing flag across both sides.</param>
/// <param name="LicenceNumberMatch">
/// Cross-side <c>Licence_number</c> comparison for <c>DL</c>+<c>DLBACK</c> and <c>STS</c>+<c>STSBACK</c>:
/// <c>"matched"</c>, <c>"mismatch"</c>, or <c>"not_applicable"</c>.
/// </param>
public sealed record LinkedDocumentResult(
    Results Primary,
    Results Secondary,
    string PrimaryFamily,
    string SecondaryFamily,
    Dictionary<string, string> Ocr,
    Dictionary<string, string> OcrNormalized,
    Dictionary<string, FieldVerdict> FieldChecks,
    bool Leasing,
    string LicenceNumberMatch);

/// <summary>
/// Multi-side document linking helper for pairing complementary document sides:
/// <c>INTPASSPORT</c> &lt;-&gt; <c>INTPASSPORTADDR</c>,
/// <c>DL</c> &lt;-&gt; <c>DLBACK</c>, and
/// <c>STS</c> &lt;-&gt; <c>STSBACK</c>.
/// </summary>
public static class LinkedDocuments
{
    public const string IntPassport = "INTPASSPORT";
    public const string IntPassportAddr = "INTPASSPORTADDR";
    public const string Dl = "DL";
    public const string DlBack = "DLBACK";
    public const string Sts = "STS";
    public const string StsBack = "STSBACK";

    public const string LicenceMatchMatched = "matched";
    public const string LicenceMatchMismatch = "mismatch";
    public const string LicenceMatchNotApplicable = "not_applicable";

    private static readonly Dictionary<string, string> PassportAddrKeyMap = new(StringComparer.Ordinal)
    {
        ["Issue_organization_ru"] = "Reg_organization_ru",
        ["Issue_organisation_code"] = "Reg_organisation_code",
    };

    /// <summary>
    /// Returns the normalized side family for <paramref name="docType"/>, or <c>""</c> if it is not
    /// part of a linkable multi-side pair.
    /// </summary>
    public static string DocSideFamily(string? docType)
    {
        if (string.IsNullOrWhiteSpace(docType))
        {
            return "";
        }

        string upper = docType.Trim().ToUpperInvariant();

        // Check companion suffixes before base prefixes because INTPASSPORTADDR / DLBACK / STSBACK
        // start with INTPASSPORT / DL / STS.
        if (upper.StartsWith(IntPassportAddr, StringComparison.Ordinal))
        {
            return IntPassportAddr;
        }
        if (upper.Equals(IntPassport, StringComparison.Ordinal)
            || upper.StartsWith("INTPASSPORT_", StringComparison.Ordinal))
        {
            return IntPassport;
        }

        if (upper.StartsWith(DlBack, StringComparison.Ordinal))
        {
            return DlBack;
        }
        if (upper.Equals(Dl, StringComparison.Ordinal)
            || upper.StartsWith("DL_", StringComparison.Ordinal))
        {
            return Dl;
        }

        if (upper.StartsWith(StsBack, StringComparison.Ordinal))
        {
            return StsBack;
        }
        if (upper.Equals(Sts, StringComparison.Ordinal)
            || upper.StartsWith("STS_", StringComparison.Ordinal))
        {
            return Sts;
        }

        return "";
    }

    /// <summary>
    /// Returns the complementary side family for <paramref name="docType"/>, or <c>""</c> if none exists.
    /// </summary>
    public static string CompanionFamily(string? docType) => DocSideFamily(docType) switch
    {
        IntPassport => IntPassportAddr,
        IntPassportAddr => IntPassport,
        Dl => DlBack,
        DlBack => Dl,
        Sts => StsBack,
        StsBack => Sts,
        _ => "",
    };

    /// <summary>
    /// Returns <see langword="true"/> iff <paramref name="docTypeA"/> and <paramref name="docTypeB"/>
    /// are complementary sides of the same linkable document family.
    /// </summary>
    public static bool CanLink(string? docTypeA, string? docTypeB)
    {
        string companion = CompanionFamily(docTypeA);
        return companion.Length > 0
            && string.Equals(companion, DocSideFamily(docTypeB), StringComparison.Ordinal);
    }

    /// <summary>
    /// Merges two complementary document recognition results without mutating either input.
    /// Canonicalizes order so <c>INTPASSPORT</c>, <c>DL</c>, or <c>STS</c> is always
    /// <see cref="LinkedDocumentResult.Primary"/>.
    /// </summary>
    /// <exception cref="ArgumentNullException">Thrown when either result is <see langword="null"/>.</exception>
    /// <exception cref="ArgumentException">Thrown when the two document types cannot be linked.</exception>
    public static LinkedDocumentResult Merge(Results first, Results second)
    {
        ArgumentNullException.ThrowIfNull(first);
        ArgumentNullException.ThrowIfNull(second);

        if (!CanLink(first.DocType, second.DocType))
        {
            throw new ArgumentException(
                $"Cannot link document types '{first.DocType}' and '{second.DocType}'.");
        }

        string firstFamily = DocSideFamily(first.DocType);
        (Results primary, Results secondary) = IsPrimaryFamily(firstFamily)
            ? (first, second)
            : (second, first);

        string primaryFamily = DocSideFamily(primary.DocType);
        string secondaryFamily = DocSideFamily(secondary.DocType);

        Dictionary<string, string> ocr = MergeStrings(primary.Ocr, secondary.Ocr, primaryFamily);
        Dictionary<string, string> ocrNormalized = MergeStrings(
            primary.OcrNormalized, secondary.OcrNormalized, primaryFamily);
        Dictionary<string, FieldVerdict> fieldChecks = MergeFieldChecks(
            primary.FieldChecks, secondary.FieldChecks, primaryFamily);

        bool leasing = primary.Leasing || secondary.Leasing;
        string licenceNumberMatch = ComputeLicenceNumberMatch(primary, secondary, primaryFamily);

        return new LinkedDocumentResult(
            Primary: primary,
            Secondary: secondary,
            PrimaryFamily: primaryFamily,
            SecondaryFamily: secondaryFamily,
            Ocr: ocr,
            OcrNormalized: ocrNormalized,
            FieldChecks: fieldChecks,
            Leasing: leasing,
            LicenceNumberMatch: licenceNumberMatch);
    }

    private static bool IsPrimaryFamily(string family) =>
        family is IntPassport or Dl or Sts;

    private static string MapSecondaryKey(string primaryFamily, string key)
    {
        if (primaryFamily == IntPassport && PassportAddrKeyMap.TryGetValue(key, out string? mapped))
        {
            return mapped;
        }
        return key;
    }

    private static Dictionary<string, string> MergeStrings(
        IReadOnlyDictionary<string, string> primary,
        IReadOnlyDictionary<string, string> secondary,
        string primaryFamily)
    {
        var merged = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach ((string key, string value) in primary)
        {
            merged[key] = value;
        }

        foreach ((string key, string value) in secondary)
        {
            string targetKey = MapSecondaryKey(primaryFamily, key);
            if (primaryFamily == IntPassport && PassportAddrKeyMap.ContainsKey(targetKey))
            {
                // Passport issuer fields are never overwritten by the registration page.
                continue;
            }

            if (!merged.TryGetValue(targetKey, out string? existing))
            {
                merged[targetKey] = value;
            }
            else if (string.IsNullOrWhiteSpace(existing) && !string.IsNullOrWhiteSpace(value))
            {
                merged[targetKey] = value;
            }
        }

        return merged;
    }

    private static Dictionary<string, FieldVerdict> MergeFieldChecks(
        IReadOnlyDictionary<string, FieldVerdict> primary,
        IReadOnlyDictionary<string, FieldVerdict> secondary,
        string primaryFamily)
    {
        var merged = new Dictionary<string, FieldVerdict>(StringComparer.Ordinal);
        foreach ((string key, FieldVerdict verdict) in primary)
        {
            merged[key] = verdict;
        }

        foreach ((string key, FieldVerdict verdict) in secondary)
        {
            string targetKey = MapSecondaryKey(primaryFamily, key);
            if (primaryFamily == IntPassport && PassportAddrKeyMap.ContainsKey(targetKey))
            {
                continue;
            }

            merged.TryAdd(targetKey, verdict);
        }

        return merged;
    }

    private static string ComputeLicenceNumberMatch(Results primary, Results secondary, string primaryFamily)
    {
        if (primaryFamily is not (Dl or Sts))
        {
            return LicenceMatchNotApplicable;
        }

        if (!primary.Ocr.TryGetValue("Licence_number", out string? primaryRaw)
            || !secondary.Ocr.TryGetValue("Licence_number", out string? secondaryRaw))
        {
            return LicenceMatchNotApplicable;
        }

        bool foldHomoglyphs = primaryFamily == Sts;
        string normPrimary = NormalizeLicenceNumber(primaryRaw, foldHomoglyphs);
        string normSecondary = NormalizeLicenceNumber(secondaryRaw, foldHomoglyphs);

        if (normPrimary.Length == 0 || normSecondary.Length == 0)
        {
            return LicenceMatchNotApplicable;
        }

        return string.Equals(normPrimary, normSecondary, StringComparison.Ordinal)
            ? LicenceMatchMatched
            : LicenceMatchMismatch;
    }

    private static string NormalizeLicenceNumber(string? raw, bool foldHomoglyphs)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            return "";
        }

        string upper = raw.ToUpperInvariant();
        var sb = new StringBuilder(upper.Length);
        foreach (char ch in upper)
        {
            if (!char.IsLetterOrDigit(ch))
            {
                continue;
            }

            sb.Append(foldHomoglyphs ? FoldCyrillicHomoglyph(ch) : ch);
        }

        return sb.ToString();
    }

    private static char FoldCyrillicHomoglyph(char ch) => ch switch
    {
        'А' => 'A',
        'В' => 'B',
        'Е' => 'E',
        'К' => 'K',
        'М' => 'M',
        'Н' => 'H',
        'О' => 'O',
        'Р' => 'P',
        'С' => 'C',
        'Т' => 'T',
        'У' => 'Y',
        'Х' => 'X',
        _ => ch,
    };
}
