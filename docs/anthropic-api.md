# Anthropic Messages API

rLLM serves an Anthropic-compatible `/v1/messages` endpoint alongside the
OpenAI-compatible `/v1/chat/completions` one, so the official Anthropic
SDKs (and anything speaking the Messages API) work against rLLM directly.

Both APIs share the same backend: chat-template rendering, structured
outputs, tool-call parsers, and reasoning parsers. Anthropic requests are
translated into the same internal shape chat completions use, so
`--tool-call-parser`, `--reasoning-parser`, and `--structured-outputs-backend`
all apply identically regardless of which API a client uses.

## Building and running

No build feature is needed.

```bash
cargo run --release -- serve Qwen/Qwen2.5-7B-Instruct
curl -s localhost:8000/v1/messages \
  -H "x-api-key: $RLLM_API_KEY" \
  -H "anthropic-version: 2026-10-21" \
  -H "content-type: application/json" \
  -d '{
    "model": "qwen2.5",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello, Claude"}]
  }'
```

Both `x-api-key: <key>` (Anthropic's convention) and `Authorization: Bearer
<key>` (OpenAI's) are accepted on every HTTP route when `--api-key`/
`RLLM_API_KEY` is set — use whichever header your client already sends.
`anthropic-version` is accepted but not validated against a specific value.

## Scope

This implements the stable core of the Messages API the way vLLM-family
servers typically do, not Anthropic's full enterprise surface (which has
grown to include server tools, prompt caching, containers, batches, and
more — see the real API's SDK types for that scope):

- Content blocks: `text`, `image` (request-only; rLLM is text-only, image
  blocks pass through to the chat template rather than being interpreted),
  `tool_use`, `tool_result`, `thinking`.
- `tools` with `input_schema` (mapped onto the same OpenAI-shaped tool
  definitions `/v1/chat/completions` uses internally).
- `tool_choice`: `auto`, `any`, `tool` (named), `none`, including
  `disable_parallel_tool_use`.
- `thinking`: `type: "enabled"` is supported with a tagged reasoning parser
  (`qwen3`, `qwq`, `deepseek_r1`, or `mistral`). The server forces the parser's
  closing tag once `budget_tokens` reasoning tokens have been generated.
  Budgets must be at least 1024 and less than `max_tokens`. `type: "disabled"`
  passes `enable_thinking=false` to the chat template, which is important for
  Qwen3-style templates. See
  [reasoning-outputs.md](reasoning-outputs.md).
- `stop_sequences`, `system` (string or array of `text` blocks), `metadata`
  (accepted, not otherwise used).
- `stop_reason`: `end_turn | max_tokens | stop_sequence | tool_use`, per
  the plan's scope (not the newer `pause_turn`/`refusal`/
  `model_context_window_exceeded` values some real Claude models can
  return).

Request/response shapes were verified against Anthropic's actual SDK type
definitions and streaming/error docs rather than assumed.

## Stop sequences

The server withholds partial stop strings across chunks. When a match completes,
it omits the delimiter from content and returns `stop_reason: "stop_sequence"`
with the matched string in `stop_sequence`, in both streaming and non-streaming
responses.

## Streaming

`"stream": true` emits the real SSE event sequence: `message_start`, a
`content_block_start`/`content_block_delta`/`content_block_stop` triplet
per content block (thinking, text and tool calls), then `message_delta`
and `message_stop`. Idle streams emit named `ping` events.

JSON-shaped calls can emit incremental `input_json_delta` events. Pythonic
calls emit when their list closes, while Qwen3-Coder emits each completed
function call; multiple tool-call indices are preserved. See
[tool calling](tool-calling.md) for supported formats and limits.

The official Anthropic SDK smoke cases (streaming and non-streaming) were
verified against a local Qwen/Qwen3-0.6B CPU server on 2026-12-24, including
the required non-empty text/content-block assertions.

```
event: message_start
data: {"type":"message_start","message":{"id":"msg_...","type":"message","role":"assistant","model":"...","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}

event: message_stop
data: {"type":"message_stop"}
```

## Errors

Errors use Anthropic's shape, not OpenAI's:

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

## `/v1/messages/count_tokens`

Renders the same chat template and returns the resulting token count,
without generating anything (`max_tokens` is ignored on this endpoint —
set it to any value, or omit `tools`/`thinking` if you only want message
token counts).

```bash
curl -s localhost:8000/v1/messages/count_tokens \
  -H "content-type: application/json" \
  -d '{"model": "qwen2.5", "messages": [{"role": "user", "content": "Hello"}]}'
# {"input_tokens": 8}
```

## Implementation map

| Piece | Location |
|---|---|
| Request/response types, mapping, handlers | `crates/rllm-server/src/anthropic.rs` |
| Routes (`/v1/messages`, `/v1/messages/count_tokens`) | `crates/rllm-server/src/server.rs::build_router` |
| `x-api-key` auth | `crates/rllm-server/src/auth.rs` |
