# Structured outputs

rLLM can constrain generation so the output always matches a JSON Schema,
an XML Schema (XSD), a regular expression, a Lark or EBNF grammar, or one of
a fixed set of strings. Constraints are enforced token by token: at every
decoding step, tokens that would break the constraint are masked out before
sampling. The design follows vLLM's structured outputs, including its two
pluggable backends.

## Backends

| Backend | Feature | Handles |
|---|---|---|
| [XGrammar](https://github.com/mlc-ai/xgrammar) | `structured-outputs` | JSON Schema, regex, choice, EBNF (GBNF dialect), XML (XSD compiled to EBNF) |
| [Guidance](https://github.com/guidance-ai/llguidance) (llguidance) | `guidance` | JSON Schema, regex, choice, **Lark** grammars, XML (XSD compiled to Lark) |

Both can be built in at once. `--structured-outputs-backend` selects which
one serves a request:

- `auto` (default): Lark (`lark`, or `grammar` containing Lark syntax) goes
  to Guidance. Everything else goes to XGrammar if it's built in, otherwise
  Guidance. If XGrammar fails to compile a constraint and Guidance is also
  built in, rLLM retries with Guidance before giving up — this is the vLLM
  `auto` behaviour.
- `xgrammar`: always XGrammar. Requests with `lark` are rejected.
- `guidance`: always Guidance.

## Building

Both backends are off by default.

```bash
# XGrammar needs a C++ toolchain:
#   macOS:          brew install cmake
#   Debian/Ubuntu:  sudo apt-get install -y cmake g++
cargo build --release --features structured-outputs

# Guidance (llguidance) is pure Rust — no extra system packages:
cargo build --release --features guidance

# Both:
cargo build --release --features structured-outputs,guidance

cargo run --release --features structured-outputs,guidance -- \
  serve Qwen/Qwen2.5-1.5B-Instruct --structured-outputs-backend auto
```

Without either feature, any request with a constraint gets HTTP 400.

## Request API

There are two ways to ask for a constraint. A request may use only one of
them.

**OpenAI `response_format`** (chat and completions):

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema",
                     "json_schema": {"name": "person", "strict": true, "schema": {...}}}}
```

**`structured_outputs`**: set exactly one constraint key.

| Key | Value | Backend | Example |
|---|---|---|---|
| `json` (alias `json_schema`) | JSON Schema object or string | both | `{"type":"object","properties":{"a":{"type":"integer"}}}` |
| `json_object` | `true` | both | any valid JSON object |
| `xml` | an **XSD document**, or grammar text | both | see below |
| `regex` | regular expression | both | `"\\d{3}-\\d{4}"` |
| `grammar` | EBNF (GBNF, for XGrammar) or Lark (for Guidance) | both, dialect depends on backend | `"root ::= \"yes\" \| \"no\""` |
| `lark` | Lark grammar (llguidance dialect) | Guidance only | `"start: \"yes\" \| \"no\""` |
| `choice` | non-empty list of strings | both | `["positive", "negative"]` |

Options:

| Option | Default | Effect |
|---|---|---|
| `strict` | `true` | JSON: properties not listed in the schema are rejected unless the schema sets `additionalProperties`. `false` uses standard JSON Schema semantics, where unlisted properties are allowed. `response_format.json_schema.strict` maps to this option. |
| `disable_additional_properties` | `false` | JSON: rejects unlisted properties even when `strict` is `false`. |
| `disable_any_whitespace` | `false` | JSON: compact output (`{"a":1}`), with no optional whitespace. Use it if a model pads output with endless whitespace. |
| `xml_root` | any global element | XSD only: the global element to use as the document element. |

Each constraint is compiled when the request arrives, so an invalid
schema, regex or grammar fails right away with HTTP 400 (gRPC
`INVALID_ARGUMENT`) before generation starts.

Structured outputs can't be combined with speculative decoding, `n > 1`,
`allowed_token_ids`, `min_tokens`, `ignore_eos`, `stop` or
`stop_token_ids`, because each of those changes which tokens the grammar
sees. Beam search rejects constraints as well.

### Example: JSON Schema

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "m",
  "messages": [{"role": "user", "content": "Describe Ada Lovelace"}],
  "response_format": {"type": "json_schema", "json_schema": {
    "name": "person", "strict": true,
    "schema": {"type": "object",
               "properties": {"name": {"type": "string"}, "born": {"type": "integer"}},
               "required": ["name", "born"]}}}
}'
```

### Example: Lark grammar (Guidance)

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "m",
  "messages": [{"role": "user", "content": "Is the sky blue?"}],
  "structured_outputs": {"lark": "start: greeting \" \" name\ngreeting: \"hi\" | \"hello\"\nname: /[A-Z][a-z]+/"}
}'
```

## XML Schema (XSD)

If `structured_outputs.xml` contains an XSD document (detected by the XML
Schema namespace `http://www.w3.org/2001/XMLSchema`), rLLM compiles it into
a grammar for whichever backend serves the request — EBNF for XGrammar,
Lark for Guidance. The generated document is then well-formed XML and valid
against the schema. Any other value is passed straight through as grammar
text in that backend's own dialect, as in earlier versions.

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d @- <<'EOF'
{
  "model": "m",
  "messages": [{"role": "user", "content": "Order 2 lawnmowers for Alice"}],
  "structured_outputs": {
    "xml_root": "order",
    "xml": "<xs:schema xmlns:xs=\"http://www.w3.org/2001/XMLSchema\"><xs:element name=\"order\"><xs:complexType><xs:sequence><xs:element name=\"customer\" type=\"xs:string\"/><xs:element name=\"item\" maxOccurs=\"unbounded\"><xs:complexType><xs:sequence><xs:element name=\"name\" type=\"xs:string\"/><xs:element name=\"qty\"><xs:simpleType><xs:restriction base=\"xs:positiveInteger\"><xs:maxInclusive value=\"99\"/></xs:restriction></xs:simpleType></xs:element></xs:sequence><xs:attribute name=\"sku\" use=\"required\"><xs:simpleType><xs:restriction base=\"xs:string\"><xs:pattern value=\"\\d{3}-[A-Z]{2}\"/></xs:restriction></xs:simpleType></xs:attribute></xs:complexType></xs:element></xs:sequence></xs:complexType></xs:element></xs:schema>"
  }
}
EOF
```

### Supported XSD features

- **Elements**: global and local declarations, `ref`, `minOccurs`/`maxOccurs`,
  `fixed`, `nillable` (`xsi:nil="true"`, with the `xsi` namespace declared on
  the root), `abstract` plus `substitutionGroup`, and recursive types.
- **Content models**: `sequence`, `choice`, `all` (members in any order;
  exact for up to 10 members), named
  `group`, `any` (matches this schema's global elements), `mixed` content,
  and empty content written as `<x/>` or `<x></x>`.
- **Complex types**: `complexContent` and `simpleContent` with both
  `extension` and `restriction`. Attributes are inherited and can be
  overridden or prohibited.
- **Attributes**: `use` (`required`, `optional`, `prohibited`), `fixed`,
  `attributeGroup`, `ref` to global attributes and to `xml:*`.
- **Simple types**: `restriction`, `list`, `union`, and all XSD 1.0 built-in
  types (plus the XSD 1.1 duration types and `dateTimeStamp`).
- **Facets**:
  - `enumeration`
  - `pattern` (XSD regex syntax, including `\i`, `\c` and class
    subtraction such as `[a-z-[aeiou]]`)
  - `length`, `minLength`, `maxLength` (on strings, `hexBinary` and lists)
  - `minInclusive`/`maxInclusive`/`minExclusive`/`maxExclusive`, exact on
    integer types (other value families are rejected rather than weakened)
  - `totalDigits`, `fractionDigits`
- **Namespaces**: `targetNamespace`, `elementFormDefault` and
  `attributeFormDefault`. With qualified elements, the root carries
  `xmlns="…"`. Otherwise it carries `xmlns:tns="…"` and global elements use
  the `tns:` prefix.

### Limits

Every document the grammar accepts is valid against the schema. In some
places the grammar accepts only a valid **subset** of what the schema
allows:

- Attributes are emitted in declaration order.
- `xs:all` groups with more than 10 members are rejected; smaller groups are
  expanded exactly to preserve every permitted permutation.
- `anyAttribute` is rejected: arbitrary namespace attributes cannot be
  represented safely by the generated grammar.
- Values use canonical forms, e.g. no leading `+` on integers and no
  surrounding whitespace on collapsed types.
- A `pattern` over numeric/date/time types, or over a base that already has
  lexical facets, is rejected because intersecting those constraints is not
  representable safely by this compiler.
- Range facets on `decimal`, `float`, `double` and date/time types are rejected;
  integer ranges are exact.

Not supported:

- Identity constraints (`key`, `keyref`, `unique`) and XSD 1.1 `assert` are
  rejected, because a context-free grammar can't express them. `anyAttribute`,
  non-strict `xs:any`, whitespace-normalization facets, and XSD 1.1 open-content
  components are rejected for the same reason: silently dropping them could
  admit an invalid instance.
- `import`, `include`, `redefine` and `override` are rejected. Put the whole
  schema in one document.

## gRPC

`ChatCompletionRequest` and `CompletionRequest` have two JSON-encoded
fields, `structured_outputs_json` and `response_format_json`. They take the
same objects as the HTTP API and go through the same validation, including
backend selection and the `auto` fallback.

## Performance

- XGrammar caches compiled grammars per constraint and options, with the
  cache capped at 512 MiB. Guidance has no equivalent ahead-of-time cache;
  it compiles each request's grammar when the request is admitted, which is
  cheap for typical constraints.
- XSD → grammar translations are cached (64 entries, shared by both
  backends' dialects).
- Each request reuses one token bitmask buffer across decode steps.
- Masking skips 32-token words where every token is allowed. At a 128k
  vocabulary, a mostly-open mask costs about 8.6 µs per step, down from
  about 48 µs.

## Implementation map

| Piece | Location |
|---|---|
| Request types, backend enum, validation | `crates/rllm-core/src/request.rs` (`StructuredOutputParams`, `StructuredOutputBackend`) |
| OpenAI mapping, HTTP/gRPC validation | `crates/rllm-server/src/openai.rs`, `grpc.rs` |
| `--structured-outputs-backend` CLI flag | `crates/rllm-server/src/cli.rs` |
| Backend-independent manager (dispatch, mask reuse, XSD cache) | `crates/rllm-sampling/src/structured/mod.rs` |
| XGrammar backend | `crates/rllm-sampling/src/structured/xgrammar.rs` |
| Guidance (llguidance) backend | `crates/rllm-sampling/src/structured/guidance.rs` |
| XSD → EBNF/Lark compiler | `crates/rllm-sampling/src/xsd/` |
| Decode-loop integration | `crates/rllm-executor/src/uniproc.rs` |

During chunked prefill, the grammar only advances once the final prompt
chunk is processed. Earlier chunks only fill the KV cache and sample no
tokens.
