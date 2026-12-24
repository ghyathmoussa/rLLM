# Reasoning outputs

Some chat models emit an internal "thinking" section before their actual
answer. With `--reasoning-parser <name>`, rLLM splits that section out into
its own `reasoning_content` field, both on the OpenAI chat API and over
gRPC, instead of mixing it into `content`.

## Building and running

No build feature is needed — this is plain text post-processing.

```bash
cargo run --release -- serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --reasoning-parser deepseek_r1
cargo run --release -- serve Qwen/Qwen3-1.7B --reasoning-parser qwen3
```

Without `--reasoning-parser`, the model's raw output (including any
`<think>` tags) is returned as-is in `content`, exactly as before this
feature existed.

## Supported parsers

| `--reasoning-parser` | Models | Format |
|---|---|---|
| `deepseek_r1` | DeepSeek-R1 (and its distills) | `<think>...</think>` |
| `qwen3` | Qwen3 | `<think>...</think>` |
| `qwq` | QwQ-32B | `<think>...</think>` |
| `mistral` | Mistral | `[THINK]...[/THINK]` |
| `granite` | IBM Granite 3.x | `Here is my thought process: ... Here is my response: ...` |

`deepseek_r1`, `qwen3`, and `qwq` are the same parser under three names —
none of these families' chat templates use a different tag or nest/rename
it. `granite` recognizes both the full and contracted (`Here's`) marker
forms some quantized Granite checkpoints emit.

This list intentionally does **not** cover every reasoning model vLLM
supports (e.g. GLM-4.5, Hunyuan-A13B, or newer
Granite-4 "thinking" templates). Those use conventions that weren't
independently confirmed while building this; add a parser for them once you
have a verified sample of that model's actual output, by implementing
[`ReasoningParser`](../crates/rllm-server/src/reasoning.rs) and registering
it in `parser_by_name`.

## Behavior

- No start marker anywhere in the output → the whole response is `content`,
  `reasoning_content` is omitted. A model that decided not to think (or a
  template with thinking disabled) is unaffected.
- A start marker with no matching end marker (e.g. generation was cut off by
  `max_tokens`) → everything after the start marker is `reasoning_content`,
  with no `content`.
- Streaming responses emit `reasoning_content` deltas while inside the
  thinking section and `content` deltas once past it, on the same
  `chat.completion.chunk` / gRPC `ChatCompletionChunk` shape used for plain
  content.
- When a request also uses tool calling, reasoning is stripped out of the
  model's raw output *before* tool-call parsing runs, matching the order a
  `<think>` block and a tool call appear in the model's own output.

### A streaming/non-streaming difference worth knowing

The non-streaming parser trims whitespace immediately around a marker
(e.g. the newline right after `</think>`). The streaming parser cannot do
that: once a byte has been sent in an earlier delta chunk, it cannot be
un-sent to trim it later. So a streamed response's `reasoning_content`/
`content` split can carry a little more surrounding whitespace than the
same request would show non-streaming. Concatenating all the deltas and
trimming each half gives the same text either way.

## Request API

Reasoning extraction is controlled entirely by the server flag — there is
no per-request opt-out. To stop a *model* from thinking (which is a
different thing: it changes what the model generates, not how the output is
parsed), use `chat_template_kwargs`, which rLLM passes straight into the
chat template's Jinja context:

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "m",
  "messages": [{"role": "user", "content": "2+2?"}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

`enable_thinking` is Qwen3's own template variable; rLLM does not interpret
it, it only hands whatever keys you give it to the template, which is the
same thing Hugging Face's `apply_chat_template(**kwargs)` does. A template
that doesn't reference a given key simply ignores it.

## gRPC

`ChatCompletionRequest` has a JSON-encoded `chat_template_kwargs_json`
field, taking the same object as the HTTP API's `chat_template_kwargs`.
`ChatResponseMessage` and `ChunkDelta` both carry an optional
`reasoning_content` string field alongside `content`.

## Implementation map

| Piece | Location |
|---|---|
| Parsers (`ReasoningParser`, `ReasoningStreamState`, registry) | `crates/rllm-server/src/reasoning.rs` |
| `--reasoning-parser` CLI flag | `crates/rllm-server/src/cli.rs` |
| `reasoning_content` on responses/deltas | `crates/rllm-server/src/openai.rs` |
| HTTP wiring (streaming + non-streaming) | `crates/rllm-server/src/server.rs` |
| gRPC wiring + proto fields | `crates/rllm-server/src/grpc.rs`, `proto/rllm/v1/inference.proto` |
| `chat_template_kwargs` → Jinja context | `crates/rllm-tokenizer/src/chat_template.rs`, `pool.rs` |
