//! Structured outputs: per-request grammar matchers that mask logits during
//! decoding.
//!
//! Two interchangeable backends implement [`GrammarBackend`], mirroring
//! vLLM's structured-output backends:
//!
//! - **XGrammar** (`structured-outputs` feature): JSON Schema, regex, choice,
//!   EBNF, and XML (XSD compiled to EBNF).
//! - **Guidance / llguidance** (`guidance` feature): JSON Schema, regex,
//!   choice, Lark (also accepted as `grammar`), and XML (XSD compiled to Lark).
//!
//! [`StructuredOutputBackend::Auto`] picks XGrammar when it is built in,
//! uses Guidance for Lark, and falls back to Guidance for constraints that
//! XGrammar fails to compile.

#[cfg(feature = "guidance")]
mod guidance;
#[cfg(feature = "structured-outputs")]
mod xgrammar;

use std::{
    collections::{HashMap, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, bail};
use rllm_core::{
    ids::RequestId,
    request::{StructuredOutputBackend, StructuredOutputParams},
};

/// Number of XSD → grammar translations kept in memory. Translation runs once
/// at validation and once at registration, and agents usually reuse schemas.
const XSD_CACHE_ENTRIES: usize = 64;

/// Compiles constraints into per-request matchers for one tokenizer.
trait GrammarBackend: Send + Sync {
    fn name(&self) -> &'static str;
    /// Fails if the constraint is not supported or does not compile.
    fn compile(&self, params: &StructuredOutputParams) -> Result<Box<dyn RequestMatcher>>;
}

/// Grammar state of one request.
trait RequestMatcher: Send + Sync {
    /// Token bitmask for the next step (bit `t` of word `t / 32` set = token
    /// `t` allowed), or `None` when every token is allowed.
    fn fill_mask(&mut self) -> Result<Option<&[u32]>>;
    fn accept_token(&mut self, token_id: u32) -> Result<()>;
    fn is_completed(&mut self) -> bool;
}

/// Tokenizer-aware, per-request structured output state for constrained
/// decoding.
pub struct StructuredOutputManager {
    primary: Box<dyn GrammarBackend>,
    /// Guidance, used for Lark and as the `auto` fallback when XGrammar is
    /// the primary backend.
    fallback: Option<Box<dyn GrammarBackend>>,
    vocab_size: usize,
    requests: HashMap<RequestId, Box<dyn RequestMatcher>>,
}

impl StructuredOutputManager {
    pub fn new(tokenizer_backend: &str, vocab_size: usize, eos_token_id: u32) -> Result<Self> {
        Self::new_with_stop_token_ids(tokenizer_backend, vocab_size, &[eos_token_id])
    }

    pub fn new_with_stop_token_ids(
        tokenizer_backend: &str,
        vocab_size: usize,
        stop_token_ids: &[u32],
    ) -> Result<Self> {
        Self::with_backend(
            StructuredOutputBackend::Auto,
            tokenizer_backend,
            vocab_size,
            stop_token_ids,
        )
    }

    /// Builds the manager for `backend`. `tokenizer_backend` is the HF
    /// `tokenizer.json` content.
    pub fn with_backend(
        backend: StructuredOutputBackend,
        tokenizer_backend: &str,
        vocab_size: usize,
        stop_token_ids: &[u32],
    ) -> Result<Self> {
        if stop_token_ids.is_empty() {
            bail!("structured outputs require at least one stop token ID");
        }
        if let Some(&bad) = stop_token_ids.iter().find(|&&t| t as usize >= vocab_size) {
            bail!(
                "structured outputs require valid stop token IDs, got {bad} for vocabulary size {vocab_size}"
            );
        }
        let mut stop_ids = stop_token_ids.to_vec();
        stop_ids.dedup();
        let build = |kind| build_backend(kind, tokenizer_backend, vocab_size, &stop_ids);
        let (primary, fallback) = match resolve_backend(backend)? {
            StructuredOutputBackend::Guidance => (build(StructuredOutputBackend::Guidance)?, None),
            _ => {
                let primary = build(StructuredOutputBackend::XGrammar)?;
                let fallback =
                    if cfg!(feature = "guidance") && backend == StructuredOutputBackend::Auto {
                        Some(build(StructuredOutputBackend::Guidance)?)
                    } else {
                        None
                    };
                (primary, fallback)
            }
        };
        Ok(Self { primary, fallback, vocab_size, requests: HashMap::new() })
    }

    /// Name of the backend that serves non-Lark constraints.
    pub fn backend_name(&self) -> &'static str {
        self.primary.name()
    }

    pub fn register(
        &mut self,
        request_id: RequestId,
        params: &StructuredOutputParams,
    ) -> Result<()> {
        params.validate().context("invalid structured output parameters")?;
        let matcher = if params.lark.is_some() && self.primary.name() != "guidance" {
            match &self.fallback {
                Some(guidance) => guidance.compile(params)?,
                None => bail!(lark_unsupported()),
            }
        } else {
            match (self.primary.compile(params), &self.fallback) {
                (Ok(m), _) => m,
                (Err(primary_err), Some(guidance)) => {
                    guidance.compile(params).map_err(|fallback_err| {
                        primary_err
                            .context(format!("guidance fallback also failed: {fallback_err:#}"))
                    })?
                }
                (Err(e), None) => return Err(e),
            }
        };
        self.requests.insert(request_id, matcher);
        Ok(())
    }

    /// Applies the current grammar bitmask directly to CPU logits.
    pub fn mask_logits(&mut self, request_id: &RequestId, logits: &mut [f32]) -> Result<()> {
        let Some(matcher) = self.requests.get_mut(request_id) else {
            return Ok(());
        };
        if logits.len() < self.vocab_size {
            bail!(
                "logits vocabulary size {} is smaller than tokenizer vocabulary size {}",
                logits.len(),
                self.vocab_size
            );
        }
        if let Some(words) = matcher.fill_mask()? {
            if !apply_bitmask(words, &mut logits[..self.vocab_size]) {
                bail!("structured output constraint rejected every token");
            }
        }
        Ok(())
    }

    pub fn accept_token(&mut self, request_id: &RequestId, token_id: u32) -> Result<()> {
        match self.requests.get_mut(request_id) {
            Some(matcher) => matcher.accept_token(token_id),
            None => Ok(()),
        }
    }

    /// Whether the request's grammar has reached an accepting state.
    pub fn is_completed(&mut self, request_id: &RequestId) -> Option<bool> {
        self.requests.get_mut(request_id).map(|m| m.is_completed())
    }

    pub fn remove(&mut self, request_id: &RequestId) {
        self.requests.remove(request_id);
    }
}

fn lark_unsupported() -> String {
    "Lark grammars require the guidance structured outputs backend \
     (build with --features guidance and use --structured-outputs-backend auto or guidance)"
        .into()
}

/// Maps the configured backend onto one that is compiled in.
fn resolve_backend(backend: StructuredOutputBackend) -> Result<StructuredOutputBackend> {
    use StructuredOutputBackend::*;
    let xgrammar = cfg!(feature = "structured-outputs");
    let guidance = cfg!(feature = "guidance");
    Ok(match backend {
        Auto if xgrammar => XGrammar,
        Auto if guidance => Guidance,
        XGrammar if xgrammar => XGrammar,
        Guidance if guidance => Guidance,
        Auto => bail!("no structured outputs backend is compiled in"),
        XGrammar => bail!("the xgrammar backend requires the structured-outputs build feature"),
        Guidance => bail!("the guidance backend requires the guidance build feature"),
    })
}

fn build_backend(
    kind: StructuredOutputBackend,
    tokenizer_json: &str,
    vocab_size: usize,
    stop_token_ids: &[u32],
) -> Result<Box<dyn GrammarBackend>> {
    let _ = (tokenizer_json, vocab_size, stop_token_ids);
    match kind {
        #[cfg(feature = "structured-outputs")]
        StructuredOutputBackend::XGrammar => Ok(Box::new(xgrammar::XGrammarBackend::new(
            tokenizer_json,
            vocab_size,
            stop_token_ids,
        )?)),
        #[cfg(feature = "guidance")]
        StructuredOutputBackend::Guidance => Ok(Box::new(guidance::GuidanceBackend::new(
            tokenizer_json,
            vocab_size,
            stop_token_ids,
        )?)),
        other => bail!("structured outputs backend {other} is not compiled in"),
    }
}

/// Tokenizer-free validation, run at request admission so invalid
/// constraints fail with a client error before reaching the engine.
pub fn validate_structured_output(params: &StructuredOutputParams) -> Result<()> {
    validate_structured_output_with(params, StructuredOutputBackend::Auto)
}

/// Like [`validate_structured_output`] for a specific configured backend.
pub fn validate_structured_output_with(
    params: &StructuredOutputParams,
    backend: StructuredOutputBackend,
) -> Result<()> {
    params.validate().context("invalid structured output parameters")?;
    let resolved = resolve_backend(backend)?;
    let has_guidance = cfg!(feature = "guidance");
    if params.lark.is_some() {
        if resolved == StructuredOutputBackend::Guidance
            || (backend == StructuredOutputBackend::Auto && has_guidance)
        {
            return validate_guidance(params);
        }
        bail!(lark_unsupported());
    }
    match resolved {
        StructuredOutputBackend::Guidance => validate_guidance(params),
        _ => match validate_xgrammar(params) {
            Ok(()) => Ok(()),
            Err(e) if backend == StructuredOutputBackend::Auto && has_guidance => {
                validate_guidance(params)
                    .map_err(|g| e.context(format!("guidance fallback also failed: {g:#}")))
            }
            Err(e) => Err(e),
        },
    }
}

fn validate_xgrammar(params: &StructuredOutputParams) -> Result<()> {
    #[cfg(feature = "structured-outputs")]
    {
        xgrammar::validate(params)
    }
    #[cfg(not(feature = "structured-outputs"))]
    {
        let _ = params;
        bail!("the xgrammar backend requires the structured-outputs build feature")
    }
}

fn validate_guidance(params: &StructuredOutputParams) -> Result<()> {
    #[cfg(feature = "guidance")]
    {
        guidance::validate(params)
    }
    #[cfg(not(feature = "guidance"))]
    {
        let _ = params;
        bail!("the guidance backend requires the guidance build feature")
    }
}

// ── Shared helpers ─────────────────────────────────────────────────────────

/// JSON schema text for a `json` constraint (object or JSON-encoded string).
fn json_schema_text(schema: &serde_json::Value) -> String {
    match schema {
        serde_json::Value::String(schema) => schema.clone(),
        schema => schema.to_string(),
    }
}

/// Compact separators when whitespace is disabled; XGrammar's defaults
/// (`", "`, `": "`) otherwise.
pub fn json_separators(params: &StructuredOutputParams) -> Option<(String, String)> {
    params.disable_any_whitespace.then(|| (",".to_string(), ":".to_string()))
}

/// Grammar text for an `xml` constraint: XSD documents are compiled, anything
/// else is passed through as backend grammar text.
fn xml_constraint_ebnf(xml: &str, root: Option<&str>) -> Result<Arc<str>> {
    if crate::xsd::looks_like_xsd(xml) {
        cached_xsd_to_ebnf(xml, root)
    } else if root.is_some() {
        bail!("structured_outputs.xml_root is only valid when xml is an XSD schema")
    } else {
        Ok(xml.into())
    }
}

/// Small FIFO-evicting cache of XSD → EBNF translations.
#[derive(Default)]
struct XsdCache {
    entries: HashMap<u64, Arc<str>>,
    order: VecDeque<u64>,
}

fn xsd_cache() -> &'static Mutex<XsdCache> {
    static CACHE: OnceLock<Mutex<XsdCache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

fn cached_xsd_to_ebnf(xsd: &str, root: Option<&str>) -> Result<Arc<str>> {
    let mut hasher = DefaultHasher::new();
    (xsd, root).hash(&mut hasher);
    let key = hasher.finish();
    if let Some(hit) = xsd_cache().lock().ok().and_then(|c| c.entries.get(&key).cloned()) {
        return Ok(hit);
    }
    let ebnf: Arc<str> =
        crate::xsd::xsd_to_ebnf(xsd, root).context("compiling XSD to a grammar")?.into();
    if let Ok(mut cache) = xsd_cache().lock() {
        let XsdCache { entries, order } = &mut *cache;
        if entries.insert(key, ebnf.clone()).is_none() {
            order.push_back(key);
            while order.len() > XSD_CACHE_ENTRIES {
                if let Some(old) = order.pop_front() {
                    entries.remove(&old);
                }
            }
        }
    }
    Ok(ebnf)
}

/// Sets logits of tokens whose bit is clear to `-inf`, word by word.
/// All-ones words (common when most tokens are allowed) are skipped, and
/// only the zero bits of the other words are visited. Returns whether at
/// least one allowed token has a finite logit.
fn apply_bitmask(words: &[u32], logits: &mut [f32]) -> bool {
    let mut any_allowed = false;
    for (word_idx, chunk) in logits.chunks_mut(32).enumerate() {
        let word = words.get(word_idx).copied().unwrap_or(0);
        let valid = if chunk.len() == 32 { u32::MAX } else { (1u32 << chunk.len()) - 1 };
        let allowed = word & valid;
        if allowed != valid {
            let mut blocked = !allowed & valid;
            while blocked != 0 {
                let bit = blocked.trailing_zeros() as usize;
                chunk[bit] = f32::NEG_INFINITY;
                blocked &= blocked - 1;
            }
        }
        if !any_allowed && allowed != 0 {
            let mut bits = allowed;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                if chunk[bit].is_finite() {
                    any_allowed = true;
                    break;
                }
                bits &= bits - 1;
            }
        }
    }
    any_allowed
}

fn regex_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

/// Regex accepting exactly one of `choices`.
fn choice_regex(choices: &[String]) -> String {
    let alts = choices.iter().map(|choice| regex_escape(choice)).collect::<Vec<_>>().join("|");
    format!("(?:{alts})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_bitmask_matches_scalar_reference() {
        let mut state = 0x9E37_79B9u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for vocab in [1usize, 31, 32, 33, 100, 1000] {
            for _ in 0..20 {
                let words: Vec<u32> = (0..vocab.div_ceil(32)).map(|_| next()).collect();
                let original: Vec<f32> = (0..vocab).map(|i| i as f32).collect();
                let mut fast = original.clone();
                let any = apply_bitmask(&words, &mut fast);
                let mut slow = original.clone();
                for (t, logit) in slow.iter_mut().enumerate() {
                    if words[t / 32] & (1 << (t % 32)) == 0 {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                assert_eq!(fast, slow, "vocab={vocab}");
                assert_eq!(any, slow.iter().any(|l| l.is_finite()));
            }
        }
        let mut all_blocked = vec![1.0; 40];
        assert!(!apply_bitmask(&[0, 0], &mut all_blocked));
    }

    #[test]
    fn xsd_translation_is_cached() {
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="cached" type="xs:string"/></xs:schema>"#;
        let a = cached_xsd_to_ebnf(xsd, None).unwrap();
        let b = cached_xsd_to_ebnf(xsd, None).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn xml_root_requires_xsd() {
        let params = StructuredOutputParams {
            xml: Some("root ::= \"<a/>\"".into()),
            xml_root: Some("a".into()),
            ..Default::default()
        };
        assert!(validate_structured_output(&params).is_err());
    }

    #[test]
    fn resolve_backend_respects_build_features() {
        let auto = resolve_backend(StructuredOutputBackend::Auto).unwrap();
        if cfg!(feature = "structured-outputs") {
            assert_eq!(auto, StructuredOutputBackend::XGrammar);
        } else {
            assert_eq!(auto, StructuredOutputBackend::Guidance);
        }
        assert_eq!(
            resolve_backend(StructuredOutputBackend::Guidance).is_ok(),
            cfg!(feature = "guidance")
        );
        assert_eq!(
            resolve_backend(StructuredOutputBackend::XGrammar).is_ok(),
            cfg!(feature = "structured-outputs")
        );
    }

    #[test]
    fn lark_rejected_without_guidance() {
        let params =
            StructuredOutputParams { lark: Some("start: \"a\"".into()), ..Default::default() };
        let result = validate_structured_output(&params);
        assert_eq!(result.is_ok(), cfg!(feature = "guidance"), "{result:?}");
    }
}
