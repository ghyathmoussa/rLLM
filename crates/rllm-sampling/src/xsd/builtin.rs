//! Lexical spaces of the XSD built-in datatypes as EBNF, plus exact integer
//! range grammars used for bounded integer types and range facets.
//!
//! Where XSD allows several lexical forms for one value (leading zeros, `+`,
//! surrounding whitespace on collapsed types), we emit the canonical subset:
//! every generated value is valid, which is what constrained decoding needs.

use super::ebnf::{EbnfBuilder, repeat};

/// Where a simple value appears. Attribute values are double-quoted, so `"`
/// must be excluded (or escaped as `&quot;`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ctx {
    Text,
    Attr,
}

impl Ctx {
    pub fn suffix(self) -> &'static str {
        match self {
            Ctx::Text => "t",
            Ctx::Attr => "a",
        }
    }

    /// One XML character of a string value.
    pub fn char_rule(self) -> &'static str {
        match self {
            Ctx::Text => "([^<&] | xml-ref)",
            Ctx::Attr => "([^<&\"] | xml-ref)",
        }
    }
}

/// Primitive family a built-in type belongs to, which decides which facets
/// can be enforced by the grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    String,
    Token,
    Integer,
    Decimal,
    Float,
    Boolean,
    HexBinary,
    Base64Binary,
    List,
    Other,
}

/// Inherent value range of the built-in integer types.
pub fn integer_bounds(name: &str) -> Option<(Option<i128>, Option<i128>)> {
    Some(match name {
        "integer" => (None, None),
        "nonPositiveInteger" => (None, Some(0)),
        "negativeInteger" => (None, Some(-1)),
        "nonNegativeInteger" => (Some(0), None),
        "positiveInteger" => (Some(1), None),
        "long" => (Some(i64::MIN as i128), Some(i64::MAX as i128)),
        "int" => (Some(i32::MIN as i128), Some(i32::MAX as i128)),
        "short" => (Some(i16::MIN as i128), Some(i16::MAX as i128)),
        "byte" => (Some(i8::MIN as i128), Some(i8::MAX as i128)),
        "unsignedLong" => (Some(0), Some(u64::MAX as i128)),
        "unsignedInt" => (Some(0), Some(u32::MAX as i128)),
        "unsignedShort" => (Some(0), Some(u16::MAX as i128)),
        "unsignedByte" => (Some(0), Some(u8::MAX as i128)),
        _ => return None,
    })
}

pub fn family(name: &str) -> Option<Family> {
    if integer_bounds(name).is_some() {
        return Some(Family::Integer);
    }
    Some(match name {
        "string" | "anySimpleType" | "anyAtomicType" | "anyType" | "anyURI" => Family::String,
        "normalizedString" | "token" | "language" | "Name" | "NCName" | "ID" | "IDREF"
        | "ENTITY" | "NMTOKEN" | "QName" | "NOTATION" => Family::Token,
        "decimal" => Family::Decimal,
        "float" | "double" => Family::Float,
        "boolean" => Family::Boolean,
        "hexBinary" => Family::HexBinary,
        "base64Binary" => Family::Base64Binary,
        "IDREFS" | "ENTITIES" | "NMTOKENS" => Family::List,
        "duration" | "yearMonthDuration" | "dayTimeDuration" | "dateTime" | "dateTimeStamp"
        | "time" | "date" | "gYearMonth" | "gYear" | "gMonthDay" | "gDay" | "gMonth" => {
            Family::Other
        }
        _ => return None,
    })
}

fn define_common(b: &mut EbnfBuilder) {
    if b.is_defined("xs-month") {
        return;
    }
    b.define("xs-digits", "[0-9]+");
    // XML Schema has no year zero.  The first branch covers years with five
    // or more digits; the three alternatives cover 0001..0999.
    b.define(
        "xs-year",
        "\"-\"? ([1-9] [0-9]{3,} | \"0\" ( [0-9]{2} [1-9] | [0-9] [1-9] [0-9] | [1-9] [0-9]{2} ))",
    );
    b.define("xs-month", "\"0\" [1-9] | \"1\" [0-2]");
    b.define("xs-day", "\"0\" [1-9] | [12] [0-9] | \"3\" [01]");
    // Keep full dates in the calendar-valid subset.  Leap day is omitted
    // because checking Gregorian leap years would require a larger value
    // grammar; omission remains safe (it cannot admit an invalid date).
    b.define(
        "xs-date-month-day",
        "(\"0\" [13578] | \"1\" [02]) \"-\" xs-day | (\"0\" [469] | \"1\" [1]) \"-\" (\"0\" [1-9] | [12] [0-9] | \"3\" [0]) | \"02-\" (\"0\" [1-9] | [12] [0-8])",
    );
    b.define("xs-hour", "[01] [0-9] | \"2\" [0-3]");
    b.define("xs-minute", "[0-5] [0-9]");
    b.define("xs-second", "[0-5] [0-9] (\".\" [0-9]+)?");
    b.define("xs-tz", "\"Z\" | [+\\-] ((\"0\" [0-9] | \"1\" [0-3]) \":\" [0-5] [0-9] | \"14:00\")");
    b.define("xs-time-body", "xs-hour \":\" xs-minute \":\" xs-second");
    b.define("xs-date-body", "xs-year \"-\" xs-date-month-day");
    b.define(
        "xs-gmonth-day",
        "(\"0\" [13578] | \"1\" [02]) \"-\" xs-day | (\"0\" [469] | \"1\" [1]) \"-\" (\"0\" [1-9] | [12] [0-9] | \"3\" [0]) | \"02-\" (\"0\" [1-9] | [12] [0-9])",
    );
    b.define(
        "xs-ncname",
        "[A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD] [A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD.0-9\\u00B7\\u0300-\\u036F\\u203F-\\u2040\\-]*",
    );
    b.define(
        "xs-nmtoken",
        "[:A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD.0-9\\u00B7\\u0300-\\u036F\\u203F-\\u2040\\-]+",
    );
    b.define("xs-dur-s", "[0-9]+ (\".\" [0-9]+)? \"S\"");
    b.define(
        "xs-dur-time",
        "\"T\" ([0-9]+ \"H\" ([0-9]+ \"M\")? xs-dur-s? | [0-9]+ \"M\" xs-dur-s? | xs-dur-s)",
    );
    b.define("xs-dur-ym", "[0-9]+ \"Y\" ([0-9]+ \"M\")? | [0-9]+ \"M\"");
    b.define(
        "xs-float-num",
        "\"-\"? ([0-9]+ (\".\" [0-9]*)? | \".\" [0-9]+) ([eE] [+\\-]? [0-9]+)?",
    );
}

/// Returns the EBNF rule name for a built-in type's lexical space.
pub fn builtin_rule(b: &mut EbnfBuilder, name: &str, ctx: Ctx) -> Option<String> {
    define_common(b);
    let ch = ctx.char_rule();
    // Non-whitespace char in this context (for token-like types).
    let tok_ch = match ctx {
        Ctx::Text => "([^<& \\t\\n\\r] | xml-ref)",
        Ctx::Attr => "([^<&\" \\t\\n\\r] | xml-ref)",
    };
    if let Some((lo, hi)) = integer_bounds(name) {
        return Some(int_range_rule(b, lo, hi));
    }
    let (rule, body): (String, String) = match name {
        "string" | "anySimpleType" | "anyAtomicType" | "anyType" => {
            (format!("xs-string-{}", ctx.suffix()), format!("{ch}*"))
        }
        "normalizedString" => (
            format!("xs-normalized-{}", ctx.suffix()),
            match ctx {
                Ctx::Text => "([^<&\\t\\n\\r] | xml-ref)*".into(),
                Ctx::Attr => "([^<&\"\\t\\n\\r] | xml-ref)*".into(),
            },
        ),
        "token" => {
            (format!("xs-token-{}", ctx.suffix()), format!("({tok_ch}+ (\" \" {tok_ch}+)*)?"))
        }
        "anyURI" => (format!("xs-anyuri-{}", ctx.suffix()), format!("{tok_ch}*")),
        "language" => ("xs-language".into(), "[a-zA-Z]{1,8} (\"-\" [a-zA-Z0-9]{1,8})*".into()),
        "Name" => ("xs-name".into(), "xml-name".into()),
        "NCName" | "ID" | "IDREF" | "ENTITY" => ("xs-ncname-ref".into(), "xs-ncname".into()),
        "NMTOKEN" => ("xs-nmtoken-ref".into(), "xs-nmtoken".into()),
        "QName" | "NOTATION" => ("xs-qname".into(), "(xs-ncname \":\")? xs-ncname".into()),
        "IDREFS" | "ENTITIES" => ("xs-ncnames".into(), "xs-ncname (\" \" xs-ncname)*".into()),
        "NMTOKENS" => ("xs-nmtokens".into(), "xs-nmtoken (\" \" xs-nmtoken)*".into()),
        "boolean" => ("xs-boolean".into(), "\"true\" | \"false\" | \"1\" | \"0\"".into()),
        "decimal" => ("xs-decimal".into(), "\"-\"? [0-9]+ (\".\" [0-9]+)?".into()),
        "float" | "double" => {
            ("xs-float".into(), "xs-float-num | \"INF\" | \"-INF\" | \"NaN\"".into())
        }
        "duration" => (
            "xs-duration".into(),
            "\"-\"? \"P\" ((xs-dur-ym ([0-9]+ \"D\")? | [0-9]+ \"D\") xs-dur-time? | xs-dur-time)"
                .into(),
        ),
        "yearMonthDuration" => ("xs-ymduration".into(), "\"-\"? \"P\" xs-dur-ym".into()),
        "dayTimeDuration" => (
            "xs-dtduration".into(),
            "\"-\"? \"P\" ([0-9]+ \"D\" xs-dur-time? | xs-dur-time)".into(),
        ),
        "dateTime" => ("xs-datetime".into(), "xs-date-body \"T\" xs-time-body xs-tz?".into()),
        "dateTimeStamp" => {
            ("xs-datetimestamp".into(), "xs-date-body \"T\" xs-time-body xs-tz".into())
        }
        "time" => ("xs-time".into(), "xs-time-body xs-tz?".into()),
        "date" => ("xs-date".into(), "xs-date-body xs-tz?".into()),
        "gYearMonth" => ("xs-gyearmonth".into(), "xs-year \"-\" xs-month xs-tz?".into()),
        "gYear" => ("xs-gyear".into(), "xs-year xs-tz?".into()),
        "gMonthDay" => ("xs-gmonthday".into(), "\"--\" xs-gmonth-day xs-tz?".into()),
        "gDay" => ("xs-gday".into(), "\"---\" xs-day xs-tz?".into()),
        "gMonth" => ("xs-gmonth".into(), "\"--\" xs-month xs-tz?".into()),
        "hexBinary" => ("xs-hexbinary".into(), "([0-9a-fA-F]{2})*".into()),
        "base64Binary" => (
            "xs-base64".into(),
            "([A-Za-z0-9+/]{4})* ([A-Za-z0-9+/]{2} \"==\" | [A-Za-z0-9+/]{3} \"=\")?".into(),
        ),
        _ => return None,
    };
    if !b.is_defined(&rule) {
        b.define(&rule, &body);
    }
    Some(rule)
}

/// String value with a character-count range.
pub fn length_rule(b: &mut EbnfBuilder, ctx: Ctx, min: u64, max: Option<u64>) -> String {
    b.intern("xs-len", repeat(ctx.char_rule(), min, max))
}

/// Exact grammar for canonical integers in `[lo, hi]` (either bound open).
pub fn int_range_rule(b: &mut EbnfBuilder, lo: Option<i128>, hi: Option<i128>) -> String {
    let mut alts = Vec::new();
    // Negative part: values in [lo, min(hi, -1)] → "-" magnitude in [-(min(hi,-1)), -lo].
    let neg_hi = hi.map_or(-1, |h| h.min(-1));
    if lo.is_none_or(|l| l <= neg_hi) {
        let mag_lo = (-neg_hi) as u128;
        let mag_hi = lo.map(|l| (-l) as u128);
        alts.push(format!("\"-\" ({})", uint_range(mag_lo, mag_hi)));
    }
    // Non-negative part: [max(lo,0), hi].
    let pos_lo = lo.map_or(0, |l| l.max(0));
    if hi.is_none_or(|h| h >= pos_lo) {
        alts.push(format!("({})", uint_range(pos_lo as u128, hi.map(|h| h as u128))));
    }
    if alts.is_empty() {
        // Empty range: unsatisfiable; caller validated facets so this is a schema error.
        alts.push("[^\\x00-\\U0010FFFF]".into());
    }
    b.intern("xs-int", alts.join(" | "))
}

/// Canonical unsigned integers in `[lo, hi]` (`hi = None` → unbounded).
fn uint_range(lo: u128, hi: Option<u128>) -> String {
    let lo_s = lo.to_string();
    let mut alts = Vec::new();
    match hi {
        Some(hi) => {
            let hi_s = hi.to_string();
            for len in lo_s.len()..=hi_s.len() {
                let a = if len == lo_s.len() { lo_s.clone() } else { min_of_len(len) };
                let z = if len == hi_s.len() { hi_s.clone() } else { "9".repeat(len) };
                if a.len() == z.len() && a <= z {
                    alts.push(same_len_range(&a, &z));
                }
            }
        }
        None => {
            let len = lo_s.len();
            alts.push(same_len_range(&lo_s, &"9".repeat(len)));
            alts.push(format!("[1-9] [0-9]{{{len},}}"));
        }
    }
    alts.join(" | ")
}

fn min_of_len(len: usize) -> String {
    if len == 1 { "0".into() } else { format!("1{}", "0".repeat(len - 1)) }
}

/// Grammar for digit strings of equal length between `a` and `b` inclusive.
fn same_len_range(a: &str, b: &str) -> String {
    debug_assert_eq!(a.len(), b.len());
    if a == b {
        return format!("\"{a}\"");
    }
    let (a0, ar) = (a.as_bytes()[0], &a[1..]);
    let (b0, br) = (b.as_bytes()[0], &b[1..]);
    let n = ar.len();
    let digit_class = |x: u8, y: u8| {
        if x == y { format!("\"{}\"", x as char) } else { format!("[{}-{}]", x as char, y as char) }
    };
    if n == 0 {
        return digit_class(a0, b0);
    }
    if a0 == b0 {
        return format!("\"{}\" ({})", a0 as char, same_len_range(ar, br));
    }
    let any = format!("[0-9]{{{n}}}");
    if ar.bytes().all(|c| c == b'0') && br.bytes().all(|c| c == b'9') {
        return format!("{} {any}", digit_class(a0, b0));
    }
    let mut parts = Vec::new();
    let mut lo_first = a0;
    if !ar.bytes().all(|c| c == b'0') {
        parts.push(format!("\"{}\" ({})", a0 as char, same_len_range(ar, &"9".repeat(n))));
        lo_first = a0 + 1;
    }
    let mut hi_first = b0;
    let tail_hi = if br.bytes().all(|c| c == b'9') {
        None
    } else {
        hi_first = b0 - 1;
        Some(format!("\"{}\" ({})", b0 as char, same_len_range(&"0".repeat(n), br)))
    };
    if lo_first <= hi_first {
        parts.push(format!("{} {any}", digit_class(lo_first, hi_first)));
    }
    parts.extend(tail_hi);
    parts.join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny matcher for the subset of EBNF produced by `uint_range`, used to
    /// brute-force check ranges without XGrammar.
    fn matches_uint(lo: u128, hi: Option<u128>, v: u128) -> bool {
        let g = uint_range(lo, hi);
        let re = g.replace(" | ", "|").replace(['"', ' '], "").replace("(", "(?:");
        regex_lite_match(&format!("^(?:{re})$"), &v.to_string())
    }

    // `regex` isn't a dependency; use regex-syntax + a naive backtracking
    // check via `regex_automata` is overkill — instead compare with a
    // simple recursive interpreter of the HIR.
    fn regex_lite_match(pattern: &str, s: &str) -> bool {
        use regex_syntax::hir::{Hir, HirKind, Look};
        fn m<'a>(h: &Hir, s: &'a [u8], k: &mut dyn FnMut(&'a [u8]) -> bool) -> bool {
            match h.kind() {
                HirKind::Empty => k(s),
                HirKind::Look(Look::Start) | HirKind::Look(Look::End) => {
                    if matches!(h.kind(), HirKind::Look(Look::End)) && !s.is_empty() {
                        return false;
                    }
                    k(s)
                }
                HirKind::Look(_) => k(s),
                HirKind::Literal(l) => s.starts_with(&l.0) && k(&s[l.0.len()..]),
                HirKind::Class(regex_syntax::hir::Class::Unicode(c)) => {
                    !s.is_empty()
                        && c.ranges()
                            .iter()
                            .any(|r| (r.start() as u8) <= s[0] && s[0] <= (r.end() as u8))
                        && k(&s[1..])
                }
                HirKind::Class(_) => false,
                HirKind::Capture(c) => m(&c.sub, s, k),
                HirKind::Concat(items) => {
                    fn seq<'a>(
                        items: &[Hir],
                        s: &'a [u8],
                        k: &mut dyn FnMut(&'a [u8]) -> bool,
                    ) -> bool {
                        match items.split_first() {
                            None => k(s),
                            Some((h, rest)) => m(h, s, &mut |r| seq(rest, r, k)),
                        }
                    }
                    seq(items, s, k)
                }
                HirKind::Alternation(items) => items.iter().any(|h| m(h, s, k)),
                HirKind::Repetition(rep) => {
                    fn rep_m<'a>(
                        rep: &regex_syntax::hir::Repetition,
                        n: u32,
                        s: &'a [u8],
                        k: &mut dyn FnMut(&'a [u8]) -> bool,
                    ) -> bool {
                        if n >= rep.min && k(s) {
                            return true;
                        }
                        if rep.max.is_some_and(|mx| n >= mx) {
                            return false;
                        }
                        m(&rep.sub, s, &mut |r| r.len() < s.len() && rep_m(rep, n + 1, r, k))
                    }
                    rep_m(rep, 0, s, k)
                }
            }
        }
        let hir = regex_syntax::parse(pattern).unwrap();
        m(&hir, s.as_bytes(), &mut |r| r.is_empty())
    }

    #[test]
    fn uint_ranges_exact() {
        for (lo, hi) in [(0, 255), (7, 7), (13, 4096), (1, 99), (100, 100_000), (5, 10)] {
            for v in 0..=(hi + 50) {
                let expect = v >= lo && v <= hi;
                assert_eq!(matches_uint(lo, Some(hi), v), expect, "lo={lo} hi={hi} v={v}");
            }
        }
    }

    #[test]
    fn uint_unbounded() {
        for v in 0..3000u128 {
            assert_eq!(matches_uint(42, None, v), v >= 42, "v={v}");
        }
    }

    #[test]
    fn int_range_handles_signs() {
        let mut b = EbnfBuilder::new();
        let r = int_range_rule(&mut b, Some(-128), Some(127));
        let ebnf = b.finish(&r);
        assert!(ebnf.contains("\"-\""), "{ebnf}");
    }

    #[test]
    fn every_builtin_has_a_rule() {
        let mut b = EbnfBuilder::new();
        for name in [
            "string",
            "boolean",
            "decimal",
            "float",
            "double",
            "duration",
            "dateTime",
            "time",
            "date",
            "gYearMonth",
            "gYear",
            "gMonthDay",
            "gDay",
            "gMonth",
            "hexBinary",
            "base64Binary",
            "anyURI",
            "QName",
            "NOTATION",
            "normalizedString",
            "token",
            "language",
            "NMTOKEN",
            "NMTOKENS",
            "Name",
            "NCName",
            "ID",
            "IDREF",
            "IDREFS",
            "ENTITY",
            "ENTITIES",
            "integer",
            "nonPositiveInteger",
            "negativeInteger",
            "long",
            "int",
            "short",
            "byte",
            "nonNegativeInteger",
            "unsignedLong",
            "unsignedInt",
            "unsignedShort",
            "unsignedByte",
            "positiveInteger",
            "yearMonthDuration",
            "dayTimeDuration",
            "dateTimeStamp",
            "anySimpleType",
        ] {
            assert!(builtin_rule(&mut b, name, Ctx::Text).is_some(), "{name}");
            assert!(family(name).is_some(), "{name}");
        }
    }
}
