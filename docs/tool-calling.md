# Tool calling

OpenAI-compatible function/tool calling: define `tools`, optionally set
`tool_choice`, and rLLM extracts the model's native function-call output
into the standard `tool_calls` response shape.

## Building and running

No build feature is needed — tool-call extraction is plain text
post-processing, same as reasoning parsing.

```bash
cargo run --release -- serve Qwen/Qwen2.5-7B-Instruct --tool-call-parser hermes
cargo run --release -- serve mistralai/Mistral-7B-Instruct-v0.3 --tool-call-parser mistral
```

Without `--tool-call-parser`, the server falls back to its original
multi-format heuristic: it tries `<tool_call>...</tool_call>` tags, then
`<|python_tag|>`, then (only when `tool_choice` is `"required"` or names a
function) parses the entire response as bare JSON.

## Supported parsers

| `--tool-call-parser` | Models | Format |
|---|---|---|
| `hermes` | Qwen2.5, Nous-Hermes, and other `<tool_call>` templates | `<tool_call>{"name":...,"arguments":...}</tool_call>` |
| `mistral` | Mistral 7B/8x7B Instruct | `[TOOL_CALLS][{"name":...,"arguments":...}, ...]` |
| `llama3_function` | Llama function templates | `<function=name>{"key":"value"}</function>` |
| `llama3_json` | Llama 3.1/3.2/4 (JSON mode) | `<\|python_tag\|>{"name":...,"arguments":...}` (or no prefix at all) |
| `pythonic` | Llama 3.2/4 (pythonic templates) | `[func(arg="val"), func2(x=1)]` |
| `qwen3_coder` | Qwen3-Coder | `<tool_call><function=f><parameter=p>v</parameter></function></tool_call>` |
| `deepseek_v3` | DeepSeek-V3 | special-token-delimited, arguments in a fenced `` ```json `` block |

## Streaming

OpenAI chat, Anthropic HTTP, and gRPC streams emit tool-call deltas as soon
as the parser has a safe boundary. Incremental JSON arguments are supported
for Hermes, Mistral, Llama JSON, Llama function, and DeepSeek V3. Pythonic
calls are emitted when the bracketed call list closes; Qwen3-Coder calls are
emitted independently when each `</function>` closes, including multiple
calls in one response. Subsequent calls are assigned increasing `index`
values and are not replayed in the final chunk. Validate the final arguments
before executing a tool.

The official SDK smoke test uses these settings. It sends `/no_think`, passes
OpenAI's `chat_template_kwargs.enable_thinking=false`, and uses Anthropic's
`thinking: {"type":"disabled"}` so short `max_tokens` is spent on visible
text rather than optional reasoning:

```bash
export RLLM_BASE_URL=http://127.0.0.1:8000   # optional; defaults to this
export RLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct  # required; must match the served model
export RLLM_API_KEY=rllm-local                # optional; only needed with --api-key
python scripts/sdk_smoke.py
```

The four official SDK cases (OpenAI and Anthropic, streaming and
non-streaming) were verified against a local Qwen/Qwen3-0.6B CPU server on
2026-12-24. The script checks non-empty visible text and the expected SDK
stream/content-block shapes; it does not claim native tool-call quality.

Start the server with matching parser/template settings when checking native
tool calls, for example `--tool-call-parser qwen3_coder` or
`--tool-call-parser pythonic`. The smoke script itself only checks ordinary
text streaming; tool-call streaming can be exercised with a request that
includes `tools` and `stream: true`.

## `tool_choice` enforcement

`tool_choice` on the request only *selects which tools the model is told
about* by default — it does not force the model's hand. Passing
`--enable-auto-tool-choice` makes `tool_choice: "required"` or a named
choice (`{"type": "function", "function": {"name": "..."}}`) additionally
build a JSON Schema from the tool definitions and send it through
structured-outputs constrained decoding (`--structured-outputs-backend`
must be built in — see [structured-outputs.md](structured-outputs.md)),
the same approach vLLM uses. The induced schema matches the bare-JSON
fallback's shape: an array of `{"name": ..., "parameters": ...}` objects
(a single-element array for a named choice, respecting
`parallel_tool_calls: false`).

With a named parser configured, required and named choices can also use the
constrained JSON array. Native calls continue through the selected parser.
For strict functions the generated schema disallows extra top-level parameters.

```bash
cargo run --release -- serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice
```

## Robustness

- **Truncated output**: if generation is cut off by `max_tokens` before a
  closing `</tool_call>` tag, the default and `hermes` parsers still
  recover the call (matching vLLM's `<tool_call>(.*?)</tool_call>|<tool_call>(.*)`
  regex) instead of discarding it as plain content.
- **Bare-JSON fallback**: the default parser's "parse the whole response
  as JSON" fallback only fires when `tool_choice` is `"required"` or names
  a function. Without that, an ordinary JSON-shaped answer (e.g. a user
  who asked for JSON output) is never mistaken for an unmarked tool call.

## Request shapes

- **Multi-part content**: a message's `content` may be a plain string or
  an array of content parts (`[{"type":"text","text":"..."}, ...]`),
  matching OpenAI's multi-modal message format. rLLM is text-only, so
  non-text parts (`image_url`, `input_audio`, ...) are passed through to
  the chat template untouched rather than interpreted.
- **`developer` role**: accepted anywhere `system` is, matching OpenAI's
  o1+ convention (the chat template decides how to render it).
- **`stream_options.include_usage`**: when set, the final SSE chunk of a
  streaming response carries a `usage` object (prompt/completion/total
  tokens), matching OpenAI's streaming usage behavior. Omitted otherwise.

## Chat template additions

The Jinja environment used to render chat templates now matches what
Hugging Face's `apply_chat_template` provides:

- `raise_exception(message)` — lets a template abort rendering with a
  clear error (e.g. a template that rejects unsupported roles).
- `strftime_now(format)` — the current local time in strftime format, for
  templates that embed today's date in the system prompt.
- Python-style string/dict/list methods (`.lower()`, `.strip()`,
  `.items()`, ...) via minijinja's `pycompat` support, since templates are
  written against Python/Jinja2 semantics.
- Real `bos_token`/`eos_token` text (resolved from the tokenizer), not
  empty placeholders, for templates that build stop sequences or prefix
  the prompt with them.

## Error finish_reason

An inference error now maps to `finish_reason: "error"` rather than being
silently folded into `"stop"`.

## Implementation map

| Piece | Location |
|---|---|
| Parsers (`ToolCallParser`, registry) | `crates/rllm-server/src/tool_parser.rs` |
| `--tool-call-parser` / `--enable-auto-tool-choice` CLI flags | `crates/rllm-server/src/cli.rs` |
| Default heuristic, `tool_choice` → JSON Schema | `crates/rllm-server/src/openai.rs` |
| HTTP/gRPC wiring | `crates/rllm-server/src/server.rs`, `grpc.rs` |
| `MessageContent`, `developer` role, `stream_options` | `crates/rllm-server/src/openai.rs` |
| Chat template Jinja environment | `crates/rllm-tokenizer/src/chat_template.rs` |
