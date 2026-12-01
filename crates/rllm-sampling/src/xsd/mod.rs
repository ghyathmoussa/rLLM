//! XML Schema (XSD 1.0) support for structured outputs.
//!
//! [`xsd_to_ebnf`] compiles a self-contained schema into an EBNF grammar that
//! the structured-output backends enforce during decoding. See
//! [`compiler`] for the exact subset of XSD semantics that is enforced.

mod builtin;
pub mod compiler;
mod ebnf;
mod regex;

pub use compiler::{XSD_NS, xsd_to_ebnf};
pub use ebnf::ebnf_to_lark;

/// Returns true when `spec` looks like an XSD document rather than raw EBNF.
pub fn looks_like_xsd(spec: &str) -> bool {
    let s = spec.trim_start();
    s.starts_with('<') && s.contains(XSD_NS)
}
