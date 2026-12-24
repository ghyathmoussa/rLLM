//! Cross-backend structured output tests: the same constraints driven
//! token-by-token through XGrammar and Guidance must agree.
//!
//! Uses a real ByteLevel BPE `tokenizer.json` with one token per byte (256)
//! plus `<eos>`, so any string can be fed byte by byte.
#![cfg(feature = "structured")]

use rllm_core::{
    ids::RequestId,
    request::{StructuredOutputBackend, StructuredOutputParams},
};
use rllm_sampling::{StructuredOutputManager, validate_structured_output_with};
use serde_json::json;

const EOS: u32 = 256;
const VOCAB: usize = 257;

/// GPT-2 byte → unicode mapping used by ByteLevel tokenizers.
fn byte_to_unicode() -> Vec<char> {
    let mut bs: Vec<u32> =
        (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec!['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).unwrap();
    }
    table
}

fn tokenizer_json() -> String {
    let table = byte_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (b, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(b));
    }
    vocab.insert("<eos>".into(), json!(EOS));
    json!({
        "version": "1.0",
        "added_tokens": [{"id": EOS, "content": "<eos>", "single_word": false, "lstrip": false,
                          "rstrip": false, "normalized": false, "special": true}],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                          "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                    "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
                  "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": []}
    })
    .to_string()
}

fn backends() -> Vec<StructuredOutputBackend> {
    let mut v = Vec::new();
    if cfg!(feature = "structured-outputs") {
        v.push(StructuredOutputBackend::XGrammar);
    }
    if cfg!(feature = "guidance") {
        v.push(StructuredOutputBackend::Guidance);
    }
    v
}

/// Feeds `text` byte by byte, checking each byte is allowed by the mask
/// first, then checks EOS is allowed at the end. Returns false on the first
/// rejection.
fn accepts(backend: StructuredOutputBackend, params: &StructuredOutputParams, text: &str) -> bool {
    let tok = tokenizer_json();
    let mut m = StructuredOutputManager::with_backend(backend, &tok, VOCAB, &[EOS]).unwrap();
    let id = RequestId::new();
    m.register(id, params).unwrap_or_else(|e| panic!("{backend}: register failed: {e:#}"));
    for &b in text.as_bytes() {
        let mut logits = vec![0.0f32; VOCAB];
        if m.mask_logits(&id, &mut logits).is_err() || !logits[b as usize].is_finite() {
            return false;
        }
        if m.accept_token(&id, b as u32).is_err() {
            return false;
        }
    }
    let mut logits = vec![0.0f32; VOCAB];
    if m.mask_logits(&id, &mut logits).is_err() || !logits[EOS as usize].is_finite() {
        return false;
    }
    m.accept_token(&id, EOS).is_ok()
}

fn check(params: StructuredOutputParams, good: &[&str], bad: &[&str]) {
    for backend in backends() {
        validate_structured_output_with(&params, backend)
            .unwrap_or_else(|e| panic!("{backend}: validation failed: {e:#}"));
        for g in good {
            assert!(accepts(backend, &params, g), "{backend} should ACCEPT {g:?}");
        }
        for b in bad {
            assert!(!accepts(backend, &params, b), "{backend} should REJECT {b:?}");
        }
    }
}

#[test]
fn json_schema_strict_and_lax() {
    let schema = json!({
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"]
    });
    check(
        StructuredOutputParams { json_schema: Some(schema.clone()), ..Default::default() },
        &[r#"{"name": "Ada", "age": 36}"#, r#"{"name":"A","age":-1}"#],
        &[
            r#"{"name": "Ada"}"#,
            r#"{"name": "Ada", "age": 36, "x": 1}"#,
            r#"{"age": "36", "name": "A"}"#,
        ],
    );
    check(
        StructuredOutputParams {
            json_schema: Some(schema.clone()),
            strict: Some(false),
            ..Default::default()
        },
        &[r#"{"name": "Ada", "age": 36, "x": 1}"#],
        &[r#"{"name": "Ada"}"#],
    );
    check(
        StructuredOutputParams {
            json_schema: Some(schema),
            disable_any_whitespace: true,
            ..Default::default()
        },
        &[r#"{"name":"Ada","age":36}"#],
        &[r#"{"name": "Ada", "age": 36}"#],
    );
}

#[test]
fn json_object_regex_choice() {
    check(
        StructuredOutputParams { json_object: Some(true), ..Default::default() },
        &[r#"{"a": [1, 2, {"b": null}]}"#, "{}"],
        &["[1]", "{\"a\": }"],
    );
    check(
        StructuredOutputParams { regex: Some(r"\d{3}-[A-Z]{2}".into()), ..Default::default() },
        &["123-AB"],
        &["12-AB", "123-ab", "123-ABC"],
    );
    check(
        StructuredOutputParams {
            choice: Some(vec!["positive".into(), "neg.ative".into(), "a|b".into()]),
            ..Default::default()
        },
        &["positive", "neg.ative", "a|b"],
        &["negXative", "a", "positiv"],
    );
}

#[test]
fn xsd_both_backends() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:element name="order">
        <xs:complexType>
          <xs:sequence>
            <xs:element name="item" maxOccurs="unbounded">
              <xs:complexType>
                <xs:simpleContent>
                  <xs:extension base="xs:string">
                    <xs:attribute name="qty" use="required">
                      <xs:simpleType><xs:restriction base="xs:unsignedByte">
                        <xs:minInclusive value="1"/></xs:restriction></xs:simpleType>
                    </xs:attribute>
                  </xs:extension>
                </xs:simpleContent>
              </xs:complexType>
            </xs:element>
          </xs:sequence>
          <xs:attribute name="id" type="xs:ID" use="required"/>
        </xs:complexType>
      </xs:element>
    </xs:schema>"#;
    check(
        StructuredOutputParams {
            xml: Some(xsd.into()),
            xml_root: Some("order".into()),
            ..Default::default()
        },
        &[
            r#"<order id="o1"><item qty="2">Lawnmower &amp; bag</item></order>"#,
            "<order id=\"o1\">\n  <item qty=\"255\"/>\n</order>",
        ],
        &[
            r#"<order id="o1"></order>"#,
            r#"<order id="o1"><item qty="0">x</item></order>"#,
            r#"<order id="o1"><item qty="256">x</item></order>"#,
            r#"<order><item qty="1">x</item></order>"#,
            r#"<order id="o1"><item qty="1">a & b</item></order>"#,
        ],
    );
}

#[cfg(feature = "guidance")]
#[test]
fn lark_with_guidance_and_auto() {
    let params = StructuredOutputParams {
        lark: Some(
            "start: greeting \" \" name\ngreeting: \"hi\" | \"hello\"\nname: /[A-Z][a-z]+/".into(),
        ),
        ..Default::default()
    };
    for backend in [StructuredOutputBackend::Guidance, StructuredOutputBackend::Auto] {
        validate_structured_output_with(&params, backend).unwrap();
        assert!(accepts(backend, &params, "hello Ada"), "{backend}");
        assert!(!accepts(backend, &params, "hey Ada"), "{backend}");
        assert!(!accepts(backend, &params, "hi ada"), "{backend}");
    }
    // `grammar` accepts Lark on the guidance backend (vLLM behaviour).
    let as_grammar = StructuredOutputParams { grammar: params.lark.clone(), ..Default::default() };
    assert!(accepts(StructuredOutputBackend::Guidance, &as_grammar, "hi Bob"));
}

#[cfg(all(feature = "structured-outputs", not(feature = "guidance")))]
#[test]
fn lark_without_guidance_is_rejected() {
    let params = StructuredOutputParams { lark: Some("start: \"a\"".into()), ..Default::default() };
    assert!(validate_structured_output_with(&params, StructuredOutputBackend::Auto).is_err());
}

#[cfg(all(feature = "structured-outputs", feature = "guidance"))]
#[test]
fn explicit_xgrammar_rejects_lark_even_with_guidance_built() {
    let params = StructuredOutputParams { lark: Some("start: \"a\"".into()), ..Default::default() };
    assert!(validate_structured_output_with(&params, StructuredOutputBackend::XGrammar).is_err());
}

/// JSON property order must follow the schema (serde_json `preserve_order`).
#[test]
fn json_properties_keep_schema_order() {
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"zeta":{"type":"integer"},"alpha":{"type":"integer"}},"required":["zeta","alpha"]}"#,
    )
    .unwrap();
    check(
        StructuredOutputParams { json_schema: Some(schema), ..Default::default() },
        &[r#"{"zeta": 1, "alpha": 2}"#],
        &[],
    );
}
