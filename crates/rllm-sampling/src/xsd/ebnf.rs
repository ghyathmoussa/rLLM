//! Small EBNF writer targeting the XGrammar / GBNF dialect.

use std::collections::{BTreeMap, HashMap};

/// Escapes a code point for use inside an EBNF string literal or class.
fn escape_char(c: char, in_class: bool) -> String {
    match c {
        '"' if !in_class => "\\\"".into(),
        '\\' => "\\\\".into(),
        '\n' => "\\n".into(),
        '\r' => "\\r".into(),
        '\t' => "\\t".into(),
        ']' | '[' | '-' | '^' if in_class => format!("\\{c}"),
        c if (c as u32) < 0x20 || c as u32 == 0x7F => format!("\\x{:02X}", c as u32),
        c if (c as u32) > 0xFFFF => format!("\\U{:08X}", c as u32),
        c if (c as u32) > 0x7E => format!("\\u{:04X}", c as u32),
        c => c.to_string(),
    }
}

/// `"..."` literal.
pub fn string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        out.push_str(&escape_char(c, false));
    }
    out.push('"');
    out
}

/// One item of a character class body (`a` or `a-z`).
pub fn char_range_item(a: char, b: char) -> String {
    if a == b {
        escape_char(a, true)
    } else {
        format!("{}-{}", escape_char(a, true), escape_char(b, true))
    }
}

/// `[...]` / `[^...]` character class.
pub fn char_class(ranges: &[(char, char)], negated: bool) -> String {
    let body: String = ranges.iter().map(|&(a, b)| char_range_item(a, b)).collect();
    format!("[{}{}]", if negated { "^" } else { "" }, body)
}

/// Collects named rules, deduplicating identical bodies.
#[derive(Default)]
pub struct EbnfBuilder {
    rules: BTreeMap<String, String>,
    by_body: HashMap<String, String>,
    counter: usize,
}

impl EbnfBuilder {
    pub fn new() -> Self {
        let mut b = Self::default();
        // XML lexical building blocks shared by all schemas.
        b.define("xml-ws", "[ \\t\\n\\r]*");
        b.define("xml-ws1", "[ \\t\\n\\r]+");
        // Character data: any char except markup, or a predefined/char reference.
        b.define(
            "xml-ref",
            "\"&\" (\"lt\" | \"gt\" | \"amp\" | \"quot\" | \"apos\" | \"#\" [0-9]+ | \"#x\" [0-9a-fA-F]+) \";\"",
        );
        b.define("xml-text", "([^<&] | xml-ref)*");
        b.define("xml-attr-text-dq", "([^<&\"] | xml-ref)*");
        b.define(
            "xml-name",
            "[:A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD] [:A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD.0-9\\u00B7\\u0300-\\u036F\\u203F-\\u2040\\-]*",
        );
        b
    }

    /// Defines (or overwrites) a rule with a fixed name.
    pub fn define(&mut self, name: &str, body: &str) {
        self.rules.insert(name.to_string(), body.to_string());
    }

    pub fn is_defined(&self, name: &str) -> bool {
        self.rules.contains_key(name)
    }

    /// Returns a rule name for `body`, creating `prefix-N` if new.
    pub fn intern(&mut self, prefix: &str, body: String) -> String {
        if let Some(name) = self.by_body.get(&body) {
            return name.clone();
        }
        self.counter += 1;
        let name = format!("{}-{}", sanitize(prefix), self.counter);
        self.rules.insert(name.clone(), body.clone());
        self.by_body.insert(body, name.clone());
        name
    }

    /// Reserves a unique rule name (body filled in later via `define`).
    pub fn reserve(&mut self, prefix: &str) -> String {
        self.counter += 1;
        let name = format!("{}-{}", sanitize(prefix), self.counter);
        self.rules.insert(name.clone(), "\"\"".into());
        name
    }

    pub fn finish(self, root_body: &str) -> String {
        let mut out = format!("root ::= {root_body}\n");
        for (name, body) in &self.rules {
            out.push_str(&format!("{name} ::= {body}\n"));
        }
        out
    }
}

/// Makes a string usable as an EBNF rule name (`[A-Za-z_.-][A-Za-z0-9_.-]*`).
pub fn sanitize(s: &str) -> String {
    let mut out: String = s
        .chars()
        // No `.`: valid in XGrammar EBNF but not in Lark rule names.
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') { c } else { '_' })
        .collect();
    if out.chars().next().is_none_or(|c| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// `expr{min,max}` with XSD occurrence semantics (`max = None` = unbounded).
pub fn repeat(expr: &str, min: u64, max: Option<u64>) -> String {
    match (min, max) {
        (1, Some(1)) => expr.to_string(),
        (0, Some(0)) => "\"\"".into(),
        (0, Some(1)) => format!("({expr})?"),
        (0, None) => format!("({expr})*"),
        (1, None) => format!("({expr})+"),
        (n, None) => format!("({expr}){{{n},}}"),
        (n, Some(m)) if n == m => format!("({expr}){{{n}}}"),
        (n, Some(m)) => format!("({expr}){{{n},{m}}}"),
    }
}

/// Converts EBNF produced by [`EbnfBuilder`] into llguidance Lark.
///
/// Only the constructs this module emits are handled: one `name ::= body`
/// rule per line, `"..."` literals, `[...]` classes, and the GBNF operators
/// that Lark shares (`| ( ) ? * + {n,m}`). Classes become `/[...]/` regex
/// terminals (all escapes we emit are valid there); `root` becomes `start`.
pub fn ebnf_to_lark(ebnf: &str) -> String {
    let mut out = String::with_capacity(ebnf.len() + ebnf.len() / 8);
    for line in ebnf.lines() {
        let Some((name, body)) = line.split_once(" ::= ") else {
            continue;
        };
        let name = if name == "root" { "start" } else { name };
        out.push_str(name);
        out.push_str(": ");
        let mut chars = body.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' => {
                    out.push('"');
                    while let Some(c) = chars.next() {
                        out.push(c);
                        if c == '\\' {
                            if let Some(n) = chars.next() {
                                out.push(n);
                            }
                        } else if c == '"' {
                            break;
                        }
                    }
                }
                '[' => {
                    out.push_str("/[");
                    while let Some(c) = chars.next() {
                        match c {
                            '\\' => {
                                out.push('\\');
                                if let Some(n) = chars.next() {
                                    out.push(n);
                                }
                            }
                            '/' => out.push_str("\\/"),
                            ']' => {
                                out.push_str("]/");
                                break;
                            }
                            c => out.push(c),
                        }
                    }
                }
                // Bare identifiers: `root` references become `start`.
                c if c.is_ascii_alphabetic() || c == '_' => {
                    let mut ident = String::from(c);
                    while let Some(&n) = chars.peek() {
                        if n.is_ascii_alphanumeric() || n == '_' || n == '-' {
                            ident.push(n);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    out.push_str(if ident == "root" { "start" } else { &ident });
                }
                c => out.push(c),
            }
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes() {
        assert_eq!(string_literal("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(char_class(&[('a', 'z'), ('-', '-')], false), "[a-z\\-]");
        assert_eq!(string_literal("é"), "\"\\u00E9\"");
    }

    #[test]
    fn repeat_forms() {
        assert_eq!(repeat("x", 1, Some(1)), "x");
        assert_eq!(repeat("x", 0, None), "(x)*");
        assert_eq!(repeat("x", 2, Some(5)), "(x){2,5}");
        assert_eq!(repeat("x", 3, None), "(x){3,}");
    }

    #[test]
    fn converts_to_lark() {
        let ebnf =
            "root ::= \"<a\\\"[]>\" x-1 [a-z\\-/] | root\nx-1 ::= ([^<&] | \"&lt;\")* \"\"\n";
        let lark = ebnf_to_lark(ebnf);
        assert_eq!(
            lark,
            "start: \"<a\\\"[]>\" x-1 /[a-z\\-\\/]/ | start\nx-1: (/[^<&]/ | \"&lt;\")* \"\"\n"
        );
    }

    #[test]
    fn interning_dedupes() {
        let mut b = EbnfBuilder::new();
        let a = b.intern("t", "\"a\"".into());
        let c = b.intern("t", "\"a\"".into());
        assert_eq!(a, c);
    }
}
