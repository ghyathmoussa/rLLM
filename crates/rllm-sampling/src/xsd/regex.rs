//! Translate XSD `pattern` facet regular expressions into EBNF expressions.
//!
//! XSD regexes (XML Schema Part 2, Appendix F) are implicitly anchored and
//! use a dialect close to Perl regexes, with XML-specific escapes (`\i`, `\c`)
//! and character-class subtraction (`[a-z-[aeiou]]`). We pre-process those
//! XSD-only constructs, parse the result with `regex-syntax`, and lower the
//! HIR into EBNF.
//!
//! The produced EBNF is matched against the *lexical* value. XML escaping of
//! `<` and `&` is handled by the caller (see [`super::ebnf::EbnfBuilder`]),
//! so any literal `<`/`&` in the pattern is excluded here.

use anyhow::{Result, bail};
use regex_syntax::hir::{Class, Hir, HirKind, Repetition};

use super::ebnf::{char_class, char_range_item};

/// Name-start characters (`\i`), XML 1.0 5th edition.
const NAME_START: &[(char, char)] = &[
    (':', ':'),
    ('A', 'Z'),
    ('_', '_'),
    ('a', 'z'),
    ('\u{C0}', '\u{D6}'),
    ('\u{D8}', '\u{F6}'),
    ('\u{F8}', '\u{2FF}'),
    ('\u{370}', '\u{37D}'),
    ('\u{37F}', '\u{1FFF}'),
    ('\u{200C}', '\u{200D}'),
    ('\u{2070}', '\u{218F}'),
    ('\u{2C00}', '\u{2FEF}'),
    ('\u{3001}', '\u{D7FF}'),
    ('\u{F900}', '\u{FDCF}'),
    ('\u{FDF0}', '\u{FFFD}'),
    ('\u{10000}', '\u{EFFFF}'),
];

/// Extra name characters (`\c` = name-start + these).
const NAME_EXTRA: &[(char, char)] = &[
    ('-', '-'),
    ('.', '.'),
    ('0', '9'),
    ('\u{B7}', '\u{B7}'),
    ('\u{300}', '\u{36F}'),
    ('\u{203F}', '\u{2040}'),
];

fn ranges_to_class_body(ranges: &[(char, char)]) -> String {
    ranges.iter().map(|&(a, b)| char_range_item(a, b)).collect()
}

/// Rewrites XSD-only syntax into `regex-syntax` compatible syntax:
/// `\i`, `\I`, `\c`, `\C` and `[base-[sub]]` subtraction (→ `[base&&[^sub]]`).
fn preprocess(pattern: &str) -> Result<String> {
    let name_start = ranges_to_class_body(NAME_START);
    let name_char = format!("{name_start}{}", ranges_to_class_body(NAME_EXTRA));
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() * 2);
    let mut i = 0;
    // Depth of character classes, so `\i` inside `[...]` expands without brackets.
    let mut class_depth = 0usize;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' if i + 1 < chars.len() => {
                let n = chars[i + 1];
                let body = match n {
                    'i' => Some((false, &name_start)),
                    'I' => Some((true, &name_start)),
                    'c' => Some((false, &name_char)),
                    'C' => Some((true, &name_char)),
                    _ => None,
                };
                match body {
                    Some((negated, body)) => {
                        if class_depth > 0 && !negated {
                            out.push_str(body);
                        } else if class_depth > 0 {
                            bail!("negated \\I or \\C inside a character class is not supported");
                        } else {
                            out.push('[');
                            if negated {
                                out.push('^');
                            }
                            out.push_str(body);
                            out.push(']');
                        }
                    }
                    None => {
                        out.push(c);
                        out.push(n);
                    }
                }
                i += 2;
            }
            '[' => {
                class_depth += 1;
                out.push('[');
                i += 1;
                // A leading `^` or `]` belongs to the class.
                if i < chars.len() && chars[i] == '^' {
                    out.push('^');
                    i += 1;
                }
            }
            // XSD subtraction: `-[` inside a class.
            '-' if class_depth > 0 && i + 1 < chars.len() && chars[i + 1] == '[' => {
                out.push_str("&&[^");
                i += 2;
                class_depth += 1;
                if i < chars.len() && chars[i] == '^' {
                    // `-[^x]` subtracts the complement, i.e. intersects with x.
                    out.truncate(out.len() - 1);
                    i += 1;
                }
            }
            ']' if class_depth > 0 => {
                class_depth -= 1;
                out.push(']');
                i += 1;
            }
            // In XSD `^` and `$` are ordinary characters outside classes.
            '^' | '$' if class_depth == 0 => {
                out.push('\\');
                out.push(c);
                i += 1;
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Converts an XSD pattern into an EBNF expression (no rule name).
pub fn xsd_pattern_to_ebnf(pattern: &str) -> Result<String> {
    let rewritten = preprocess(pattern)?;
    let hir = regex_syntax::ParserBuilder::new()
        .unicode(true)
        .utf8(true)
        .dot_matches_new_line(false)
        .build()
        .parse(&rewritten)
        .map_err(|e| anyhow::anyhow!("invalid XSD pattern {pattern:?}: {e}"))?;
    lower(&hir)
}

fn lower(hir: &Hir) -> Result<String> {
    Ok(match hir.kind() {
        HirKind::Empty => "\"\"".to_string(),
        HirKind::Literal(lit) => {
            let s = std::str::from_utf8(&lit.0)
                .map_err(|_| anyhow::anyhow!("non-UTF-8 literal in XSD pattern"))?;
            if s.contains(['<', '&']) {
                bail!(
                    "XSD pattern literal contains `<` or `&`, which cannot appear unescaped in XML text"
                );
            }
            super::ebnf::string_literal(s)
        }
        HirKind::Class(Class::Unicode(cls)) => {
            let ranges: Vec<(char, char)> =
                cls.ranges().iter().flat_map(|r| exclude_markup(r.start(), r.end())).collect();
            if ranges.is_empty() {
                bail!("XSD pattern character class matches nothing");
            }
            char_class(&ranges, false)
        }
        HirKind::Class(Class::Bytes(_)) => bail!("byte classes are not supported in XSD patterns"),
        HirKind::Look(_) => bail!("anchors and lookarounds are not part of XSD patterns"),
        HirKind::Repetition(rep) => lower_repetition(rep)?,
        HirKind::Capture(cap) => format!("({})", lower(&cap.sub)?),
        HirKind::Concat(items) => {
            let parts: Result<Vec<_>> = items.iter().map(lower).collect();
            format!("({})", parts?.join(" "))
        }
        HirKind::Alternation(items) => {
            let parts: Result<Vec<_>> = items.iter().map(lower).collect();
            format!("({})", parts?.join(" | "))
        }
    })
}

fn lower_repetition(rep: &Repetition) -> Result<String> {
    let sub = lower(&rep.sub)?;
    let sub = format!("({sub})");
    Ok(match (rep.min, rep.max) {
        (0, None) => format!("{sub}*"),
        (1, None) => format!("{sub}+"),
        (0, Some(1)) => format!("{sub}?"),
        (min, None) => format!("{sub}{{{min},}}"),
        (min, Some(max)) if min == max => format!("{sub}{{{min}}}"),
        (min, Some(max)) => format!("{sub}{{{min},{max}}}"),
    })
}

/// Removes `<` and `&` from a code-point range; those must be escaped in XML
/// text, and escaped forms are not part of the pattern's lexical space.
fn exclude_markup(start: char, end: char) -> Vec<(char, char)> {
    let mut out = vec![(start, end)];
    for bad in ['&', '<'] {
        out = out
            .into_iter()
            .flat_map(|(a, b)| {
                if bad < a || bad > b {
                    vec![(a, b)]
                } else {
                    let mut v = Vec::new();
                    if a < bad {
                        v.push((a, prev_char(bad)));
                    }
                    if bad < b {
                        v.push((next_char(bad), b));
                    }
                    v
                }
            })
            .collect();
    }
    out
}

fn prev_char(c: char) -> char {
    char::from_u32(c as u32 - 1).unwrap_or(c)
}

fn next_char(c: char) -> char {
    char::from_u32(c as u32 + 1).unwrap_or(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_pattern() {
        let e = xsd_pattern_to_ebnf("[A-Z]{3}-\\d{2}").unwrap();
        assert!(e.contains("{3}"), "{e}");
        assert!(e.contains("{2}"), "{e}");
    }

    #[test]
    fn caret_and_dollar_are_literals() {
        let e = xsd_pattern_to_ebnf("a^b$").unwrap();
        assert!(e.contains("\"a^b$\""), "{e}");
    }

    #[test]
    fn name_escapes_and_subtraction() {
        xsd_pattern_to_ebnf("\\i\\c*").unwrap();
        let e = xsd_pattern_to_ebnf("[a-z-[aeiou]]+").unwrap();
        // Vowel 'a' must be excluded: class starts at 'b'.
        assert!(e.starts_with("(["), "{e}");
        assert!(!e.contains("[a-z]"), "{e}");
    }

    #[test]
    fn markup_chars_excluded_from_dot() {
        let e = xsd_pattern_to_ebnf(".").unwrap();
        assert!(!e.contains("\\x26-") && !e.contains("<"), "{e}");
    }

    #[test]
    fn rejects_literal_lt() {
        assert!(xsd_pattern_to_ebnf("a<b").is_err());
    }
}
