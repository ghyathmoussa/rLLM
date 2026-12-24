//! XGrammar backend.

use anyhow::{Context, Result, bail};
use dlpark::prelude::{SafeManagedTensorVersioned, TensorView};
use rllm_core::request::StructuredOutputParams;
use xgrammar::{
    CompiledGrammar, Grammar, GrammarCompiler, GrammarMatcher, TokenizerInfo, get_bitmask_size,
};

use super::{
    GrammarBackend, RequestMatcher, choice_regex, json_schema_text, json_separators,
    xml_constraint_ebnf,
};

/// Memory cap for XGrammar's compiled-grammar cache (vLLM uses the same
/// order of magnitude). Unbounded by default upstream.
const GRAMMAR_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Schema for `json_object`: any JSON object, with any keys.
const JSON_OBJECT_SCHEMA: &str = r#"{"type":"object"}"#;

pub(super) struct XGrammarBackend {
    compiler: GrammarCompiler,
    bitmask_len: usize,
}

impl XGrammarBackend {
    pub(super) fn new(tokenizer_json: &str, vocab_size: usize, stop_ids: &[u32]) -> Result<Self> {
        let vocab_size_i32 =
            i32::try_from(vocab_size).context("tokenizer vocabulary is too large")?;
        let stop_ids = stop_ids
            .iter()
            .map(|&t| i32::try_from(t).context("structured output stop token ID is too large"))
            .collect::<Result<Vec<_>>>()?;
        let tokenizer_info =
            TokenizerInfo::from_backend_str(tokenizer_json, Some(vocab_size), stop_ids)
                .context("building XGrammar tokenizer metadata")?;
        // Compiled grammars are cached inside XGrammar, keyed by the
        // constraint text and options; cap that cache's memory.
        let compiler =
            GrammarCompiler::with(&tokenizer_info, None, Some(true), Some(GRAMMAR_CACHE_BYTES));
        Ok(Self { compiler, bitmask_len: get_bitmask_size(vocab_size_i32) as usize })
    }

    fn compile_grammar(&self, params: &StructuredOutputParams) -> Result<CompiledGrammar> {
        if let Some(schema) = &params.json_schema {
            return self
                .compiler
                .compile_json_schema(
                    &json_schema_text(schema),
                    Some(!params.disable_any_whitespace),
                    None,
                    json_separators(params),
                    Some(params.json_strict()),
                    None,
                )
                .context("compiling JSON schema with XGrammar");
        }
        if params.json_object == Some(true) {
            // OpenAI `json_object` means a JSON *object*; XGrammar's builtin
            // JSON grammar would also accept arrays and scalars.
            return self
                .compiler
                .compile_json_schema(
                    JSON_OBJECT_SCHEMA,
                    Some(!params.disable_any_whitespace),
                    None,
                    json_separators(params),
                    Some(false),
                    None,
                )
                .context("compiling the JSON object grammar");
        }
        if let Some(regex) = &params.regex {
            return self.compiler.compile_regex(regex).context("compiling regex with XGrammar");
        }
        if let Some(choices) = &params.choice {
            return self
                .compiler
                .compile_regex(&choice_regex(choices))
                .context("compiling choice constraint with XGrammar");
        }
        if params.lark.is_some() {
            bail!("XGrammar does not support Lark grammars");
        }
        let (kind, ebnf) = if let Some(xml) = &params.xml {
            ("XML", xml_constraint_ebnf(xml, params.xml_root.as_deref())?)
        } else if let Some(grammar) = &params.grammar {
            ("EBNF", grammar.as_str().into())
        } else {
            bail!("structured output parameters did not contain a constraint");
        };
        let grammar = Grammar::from_ebnf(&ebnf, None)
            .with_context(|| format!("parsing {kind} grammar with XGrammar"))?;
        self.compiler
            .compile_grammar(&grammar)
            .with_context(|| format!("compiling {kind} grammar with XGrammar"))
    }
}

impl GrammarBackend for XGrammarBackend {
    fn name(&self) -> &'static str {
        "xgrammar"
    }

    fn compile(&self, params: &StructuredOutputParams) -> Result<Box<dyn RequestMatcher>> {
        let compiled = self.compile_grammar(params)?;
        // rLLM owns request termination and stops after a model terminal token.
        // GrammarMatcher::new() terminates immediately when the root rule is
        // complete, which makes the following EOS/EOT token fail acceptance.
        let matcher = GrammarMatcher::with(&compiled, None, Some(false), None);
        let bitmask = SafeManagedTensorVersioned::new(vec![0i32; self.bitmask_len])
            .context("allocating XGrammar token bitmask")?;
        Ok(Box::new(XGrammarMatcher { matcher, bitmask }))
    }
}

/// Tokenizer-free XGrammar validation.
pub(super) fn validate(params: &StructuredOutputParams) -> Result<()> {
    if let Some(schema) = &params.json_schema {
        Grammar::from_json_schema(
            &json_schema_text(schema),
            Some(!params.disable_any_whitespace),
            None,
            json_separators(params),
            Some(params.json_strict()),
            None,
            None,
        )
        .context("validating JSON schema with XGrammar")?;
    } else if let Some(regex) = &params.regex {
        Grammar::from_regex(regex, None).context("validating regex with XGrammar")?;
    } else if let Some(choices) = &params.choice {
        Grammar::from_regex(&choice_regex(choices), None)
            .context("validating choice constraint with XGrammar")?;
    } else if let Some(xml) = &params.xml {
        let ebnf = xml_constraint_ebnf(xml, params.xml_root.as_deref())?;
        Grammar::from_ebnf(&ebnf, None).context("validating XML grammar with XGrammar")?;
    } else if let Some(ebnf) = &params.grammar {
        Grammar::from_ebnf(ebnf, None).context("validating EBNF with XGrammar")?;
    } else if params.lark.is_some() {
        bail!("XGrammar does not support Lark grammars");
    }
    Ok(())
}

/// Per-request XGrammar state with a reusable token bitmask.
struct XGrammarMatcher {
    matcher: GrammarMatcher,
    bitmask: SafeManagedTensorVersioned,
}

// SAFETY: only `bitmask` lacks the auto traits (it wraps a `NonNull`). The
// DLPack tensor uniquely owns a heap `Vec<i32>` allocated by
// `SafeManagedTensorVersioned::new` and released only in its `Drop`; it holds
// no thread-affine or shared state, and all mutation goes through
// `&mut self`, so moving it across threads and sharing `&` are both sound.
unsafe impl Send for XGrammarMatcher {}
unsafe impl Sync for XGrammarMatcher {}

impl RequestMatcher for XGrammarMatcher {
    fn fill_mask(&mut self) -> Result<Option<&[u32]>> {
        // The bitmask is fully overwritten by each fill, so one buffer per
        // request is reused across decode steps.
        let needs_apply = self
            .matcher
            .fill_next_token_bitmask(&mut self.bitmask, None, None)
            .context("computing XGrammar token bitmask")?;
        if !needs_apply {
            return Ok(None);
        }
        let words: &[i32] =
            self.bitmask.as_slice_contiguous().context("reading XGrammar token bitmask")?;
        // SAFETY: i32 and u32 have identical size and alignment.
        Ok(Some(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u32>(), words.len()) }))
    }

    fn accept_token(&mut self, token_id: u32) -> Result<()> {
        let token = i32::try_from(token_id).context("sampled token ID is too large")?;
        if !self.matcher.accept_token(token, None) {
            bail!("XGrammar rejected sampled token {token_id}");
        }
        Ok(())
    }

    fn is_completed(&mut self) -> bool {
        self.matcher.is_completed()
    }
}

#[cfg(test)]
mod tests {
    use rllm_core::{ids::RequestId, request::StructuredOutputBackend};

    use super::{
        super::{StructuredOutputManager, validate_structured_output},
        *,
    };

    const TOKENIZER: &str =
        r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<eos>":2},"unk_token":"a"}}"#;

    fn manager(tokenizer: &str, vocab: usize, eos: u32) -> StructuredOutputManager {
        StructuredOutputManager::with_backend(
            StructuredOutputBackend::XGrammar,
            tokenizer,
            vocab,
            &[eos],
        )
        .unwrap()
    }

    #[test]
    fn rejects_invalid_xml_grammar() {
        let mut manager = manager(TOKENIZER, 3, 2);
        let params = StructuredOutputParams {
            xml: Some("root ::= \"<broken>".into()),
            ..Default::default()
        };
        assert!(manager.register(RequestId::new(), &params).is_err());
    }

    #[test]
    fn xsd_xml_constraint_masks_tokens() {
        const XML_TOKENIZER: &str = r#"{"model":{"type":"WordLevel","vocab":{"<r>":0,"</r>":1,"<eos>":2,"7":3,"x":4},"unk_token":"x"}}"#;
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r" type="xs:int"/></xs:schema>"#;
        let request_id = RequestId::new();
        let mut manager = manager(XML_TOKENIZER, 5, 2);
        let params = StructuredOutputParams {
            xml: Some(xsd.into()),
            xml_root: Some("r".into()),
            ..Default::default()
        };
        validate_structured_output(&params).unwrap();
        manager.register(request_id, &params).unwrap();

        manager.accept_token(&request_id, 0).unwrap(); // <r>
        let mut logits = vec![0.0; 5];
        manager.mask_logits(&request_id, &mut logits).unwrap();
        assert!(logits[3].is_finite(), "digit allowed");
        assert_eq!(logits[4], f32::NEG_INFINITY, "non-digit rejected");
        assert_eq!(logits[1], f32::NEG_INFINITY, "empty int rejected");
        manager.accept_token(&request_id, 3).unwrap(); // 7
        manager.accept_token(&request_id, 1).unwrap(); // </r>
        assert_eq!(manager.is_completed(&request_id), Some(true));
    }

    #[test]
    fn unconstrained_request_is_a_noop() {
        let mut manager = manager(TOKENIZER, 3, 2);
        let mut logits = vec![1.0, 2.0, 3.0];
        manager.mask_logits(&RequestId::new(), &mut logits).unwrap();
        assert_eq!(logits, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn completed_grammar_waits_for_and_accepts_stop_token() {
        let request_id = RequestId::new();
        let mut manager = manager(TOKENIZER, 3, 2);
        let params =
            StructuredOutputParams { grammar: Some("root ::= \"a\"".into()), ..Default::default() };
        manager.register(request_id, &params).unwrap();

        manager.accept_token(&request_id, 0).unwrap();
        assert_eq!(manager.is_completed(&request_id), Some(true));

        let mut logits = vec![10.0, 9.0, 8.0];
        manager.mask_logits(&request_id, &mut logits).unwrap();
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert!(logits[2].is_finite());

        manager.accept_token(&request_id, 2).unwrap();
    }

    #[test]
    fn xgrammar_backend_rejects_lark() {
        let mut manager = manager(TOKENIZER, 3, 2);
        let params =
            StructuredOutputParams { lark: Some("start: \"a\"".into()), ..Default::default() };
        let err = manager.register(RequestId::new(), &params).unwrap_err();
        assert!(format!("{err:#}").contains("guidance"), "{err:#}");
    }
}
