//! Guidance (llguidance) backend.
//!
//! llguidance is a pure-Rust Earley parser with a token trie, which handles
//! large and highly recursive grammars well and adds Lark grammars. Grammars
//! are compiled lazily per request (llguidance has no ahead-of-time compile
//! step to cache), which is cheap for typical constraints.

use anyhow::{Context, Result, anyhow, bail};
use llguidance::{
    Matcher, ParserFactory,
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    earley::ValidationResult,
    toktrie::{SimpleVob, TokEnv},
};
use rllm_core::request::StructuredOutputParams;
use serde_json::{Value, json};
use toktrie_hf_tokenizers::ByteTokenizer;

use super::{GrammarBackend, RequestMatcher, choice_regex, json_schema_text, xml_constraint_ebnf};

pub(super) struct GuidanceBackend {
    factory: ParserFactory,
    stop_ids: Vec<u32>,
}

impl GuidanceBackend {
    pub(super) fn new(tokenizer_json: &str, vocab_size: usize, stop_ids: &[u32]) -> Result<Self> {
        let mut tokenizer = ByteTokenizer::from_json_bytes(tokenizer_json.as_bytes())
            .map_err(|e| anyhow!("building llguidance tokenizer: {e}"))?;
        tokenizer.set_eos_tokens(stop_ids);
        let env: TokEnv = tokenizer
            .into_tok_env(Some(vocab_size))
            .map_err(|e| anyhow!("building llguidance token environment: {e}"))?;
        let mut factory = ParserFactory::new_simple(&env)
            .map_err(|e| anyhow!("building llguidance parser factory: {e}"))?;
        // Parser errors are surfaced as request errors; don't dump parser
        // state to stderr.
        factory.quiet();
        factory.set_stderr_log_level(0);
        Ok(Self { factory, stop_ids: stop_ids.to_vec() })
    }
}

impl GrammarBackend for GuidanceBackend {
    fn name(&self) -> &'static str {
        "guidance"
    }

    fn compile(&self, params: &StructuredOutputParams) -> Result<Box<dyn RequestMatcher>> {
        let grammar = top_level_grammar(params)?;
        let parser = self.factory.create_parser(grammar).map_err(|e| anyhow!(first_line(&e)))?;
        let matcher = Matcher::new(Ok(parser));
        if let Some(error) = matcher.get_error() {
            bail!("compiling constraint with llguidance: {}", first_line(&error));
        }
        Ok(Box::new(GuidanceMatcher { matcher, stop_ids: self.stop_ids.clone(), mask: None }))
    }
}

/// Tokenizer-free llguidance validation.
pub(super) fn validate(params: &StructuredOutputParams) -> Result<()> {
    let grammar = top_level_grammar(params)?;
    match GrammarInit::Serialized(grammar).validate(None, ParserLimits::default()) {
        ValidationResult::Error(e) => {
            bail!("invalid constraint for llguidance: {}", first_line(&e))
        }
        ValidationResult::Valid | ValidationResult::Warnings(_) => Ok(()),
    }
}

/// Maps a constraint onto an llguidance grammar.
fn top_level_grammar(params: &StructuredOutputParams) -> Result<TopLevelGrammar> {
    if let Some(schema) = &params.json_schema {
        let mut schema: Value = serde_json::from_str(&json_schema_text(schema))
            .context("JSON schema is not valid JSON")?;
        if !schema.is_object() && !schema.is_boolean() {
            bail!("JSON schema must be an object or boolean");
        }
        if params.json_strict() {
            forbid_additional_properties(&mut schema);
        }
        if let Value::Object(obj) = &mut schema {
            obj.insert("x-guidance".into(), json_options(params));
        }
        return Ok(TopLevelGrammar::from_json_schema(schema));
    }
    if params.json_object == Some(true) {
        let mut schema = json!({"type": "object"});
        schema["x-guidance"] = json_options(params);
        return Ok(TopLevelGrammar::from_json_schema(schema));
    }
    if let Some(regex) = &params.regex {
        return Ok(TopLevelGrammar::from_regex(regex));
    }
    if let Some(choices) = &params.choice {
        return Ok(TopLevelGrammar::from_regex(&choice_regex(choices)));
    }
    if let Some(lark) = &params.lark {
        return Ok(TopLevelGrammar::from_lark(lark.clone()));
    }
    if let Some(xml) = &params.xml {
        if !crate::xsd::looks_like_xsd(xml) {
            bail!(
                "the guidance backend supports XML constraints given as an XSD schema; \
                 raw XGrammar EBNF requires the xgrammar backend"
            );
        }
        let ebnf = xml_constraint_ebnf(xml, params.xml_root.as_deref())?;
        return Ok(TopLevelGrammar::from_lark(crate::xsd::ebnf_to_lark(&ebnf)));
    }
    if let Some(grammar) = &params.grammar {
        // vLLM's guidance backend accepts Lark here. GBNF-style `::=` rules
        // are XGrammar's dialect.
        if grammar.contains("::=") {
            bail!(
                "the guidance backend expects `grammar` in Lark syntax (`rule: ...`); \
                 GBNF/EBNF `::=` grammars require the xgrammar backend"
            );
        }
        return Ok(TopLevelGrammar::from_lark(grammar.clone()));
    }
    bail!("structured output parameters did not contain a constraint")
}

/// llguidance JSON compile options (`x-guidance`).
fn json_options(params: &StructuredOutputParams) -> Value {
    // With flexible whitespace, llguidance allows any whitespace around the
    // separators; without it, output is compact.
    json!({
        "whitespace_flexible": !params.disable_any_whitespace,
        "item_separator": ",",
        "key_separator": ":",
    })
}

/// Sets `additionalProperties: false` on every object subschema that leaves
/// it unspecified, matching XGrammar's strict mode / OpenAI `strict: true`.
fn forbid_additional_properties(schema: &mut Value) {
    match schema {
        Value::Object(obj) => {
            let is_object_schema = obj.get("type").is_some_and(|t| {
                t == "object" || t.as_array().is_some_and(|a| a.iter().any(|v| v == "object"))
            }) || obj.contains_key("properties");
            if is_object_schema
                && !obj.contains_key("additionalProperties")
                && !obj.contains_key("patternProperties")
                && !obj.contains_key("unevaluatedProperties")
            {
                obj.insert("additionalProperties".into(), Value::Bool(false));
            }
            for (key, value) in obj.iter_mut() {
                // Don't rewrite literal values.
                if matches!(key.as_str(), "const" | "enum" | "default" | "examples") {
                    continue;
                }
                forbid_additional_properties(value);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(forbid_additional_properties),
        _ => {}
    }
}

fn first_line(e: &impl ToString) -> String {
    e.to_string().lines().next().unwrap_or_default().to_string()
}

struct GuidanceMatcher {
    matcher: Matcher,
    stop_ids: Vec<u32>,
    /// Mask from the last `fill_mask`, kept so the returned words outlive
    /// the call.
    mask: Option<SimpleVob>,
}

impl RequestMatcher for GuidanceMatcher {
    fn fill_mask(&mut self) -> Result<Option<&[u32]>> {
        // When the grammar is complete and the parser stopped, only stop
        // tokens remain valid.
        let mask = self
            .matcher
            .compute_mask_or_eos()
            .map_err(|e| anyhow!("computing llguidance token mask: {}", first_line(&e)))?;
        self.mask = Some(mask);
        Ok(self.mask.as_ref().map(|m| m.as_slice()))
    }

    fn accept_token(&mut self, token_id: u32) -> Result<()> {
        // rLLM finishes requests on stop tokens itself. llguidance stops the
        // parser once the grammar cannot be extended, and then rejects the
        // trailing EOS; treat that as accepted.
        if self.matcher.is_stopped() && self.stop_ids.contains(&token_id) {
            return Ok(());
        }
        self.matcher.consume_token(token_id).map_err(|e| {
            anyhow!("llguidance rejected sampled token {token_id}: {}", first_line(&e))
        })
    }

    fn is_completed(&mut self) -> bool {
        self.matcher.is_stopped() || self.matcher.is_accepting().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_injects_additional_properties_recursively() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "a": {"type": "object", "properties": {"b": {"type": "integer"}}},
                "c": {"type": "object", "additionalProperties": true},
                "d": {"const": {"type": "object"}}
            }
        });
        forbid_additional_properties(&mut schema);
        assert_eq!(schema["additionalProperties"], json!(false));
        assert_eq!(schema["properties"]["a"]["additionalProperties"], json!(false));
        assert_eq!(schema["properties"]["c"]["additionalProperties"], json!(true));
        assert!(schema["properties"]["d"]["const"].get("additionalProperties").is_none());
    }

    #[test]
    fn validates_without_tokenizer() {
        let ok = StructuredOutputParams {
            lark: Some("start: \"a\" | \"b\"".into()),
            ..Default::default()
        };
        validate(&ok).unwrap();
        let bad = StructuredOutputParams { lark: Some("start: (".into()), ..Default::default() };
        assert!(validate(&bad).is_err());
        let gbnf =
            StructuredOutputParams { grammar: Some("root ::= \"a\"".into()), ..Default::default() };
        assert!(validate(&gbnf).is_err());
    }
}
