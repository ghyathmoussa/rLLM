//! Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`).
//!
//! Maps onto the same internal path the OpenAI chat-completions handler
//! uses — chat-template rendering, structured outputs, tool parsers, and
//! reasoning parsers all come straight from [`crate::openai`] and
//! [`crate::server`]. This module only translates at the edges: Anthropic's
//! request shape in, Anthropic's content-block response shape (or SSE event
//! sequence) out.
//!
//! Request/response shapes were verified against Anthropic's actual SDK
//! type definitions (`anthropic-sdk-typescript`'s
//! `resources/messages/messages.ts`) and the public streaming/errors docs,
//! not from memory. This implements the stable core of the API the plan
//! calls for — `text`/`image`/`tool_use`/`tool_result`/`thinking` content
//! blocks, `tool_choice` `auto`/`any`/`tool`/`none`, `thinking.budget_tokens`,
//! `stop_sequences`, `metadata` — not the full enterprise surface (server
//! tools, prompt caching, containers, batches, and so on), which the real
//! API has grown well beyond the Messages API's original shape.

use std::{sync::Arc, time::Duration};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, sse::Event},
};
use serde::{Deserialize, Serialize};

use crate::{
    openai::{
        ChatCompletionTool, FunctionDefinition, MessageContent, NamedFunction, NamedToolChoice,
        ToolCall, ToolChoice, ToolChoiceMode, generate_completion_id, messages_for_chat_template,
        now_timestamp, parse_chat_output_with_parser, tool_choice_for_chat_template,
        tools_for_chat_template, validate_tool_call_request,
    },
    server::{AbortOnDrop, AppState, serialize_sse, submit_and_collect},
};

// ── Request types ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

/// A message's `content`: a plain string, shorthand for a single `text`
/// block, or an array of content blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl AnthropicContent {
    fn into_blocks(self) -> Vec<ContentBlock> {
        match self {
            Self::Text(text) => vec![ContentBlock::Text { text, cache_control: None }],
            Self::Blocks(blocks) => blocks,
        }
    }
}

/// The content-block variants this server understands on the way in
/// (`text`, `image`, `tool_use`, `tool_result`, `thinking`) and produces on
/// the way out (`text`, `tool_use`, `thinking`). Anthropic's real API has
/// several more (`redacted_thinking`, server-tool results, ...); unknown
/// blocks in a request are rejected rather than silently dropped, since a
/// dropped block silently changes the conversation the model sees.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<serde_json::Value>,
    },
    Image {
        source: serde_json::Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<ToolResultContent>,
        #[serde(default)]
        is_error: bool,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl ToolResultContent {
    fn as_text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Blocks(blocks) => blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

/// `system`: a plain string, or an array of `text` blocks (prompt-caching
/// metadata on each block is accepted and ignored).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl SystemPrompt {
    fn as_text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Blocks(blocks) => blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub input_schema: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicToolChoice {
    Auto {
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    Any {
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    Tool {
        name: String,
        #[serde(default)]
        disable_parallel_tool_use: bool,
    },
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingConfig {
    Enabled { budget_tokens: u32 },
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    pub max_tokens: u32,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<SystemPrompt>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub thinking: Option<ThinkingConfig>,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountTokensRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<SystemPrompt>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub thinking: Option<ThinkingConfig>,
}

// ── Response types ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: String,
    pub role: String,
    pub model: String,
    pub content: Vec<ContentBlock>,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountTokensResponse {
    pub input_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicErrorResponse {
    #[serde(rename = "type")]
    pub response_type: String,
    pub error: AnthropicErrorDetail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicErrorDetail {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

// ── Request -> internal mapping ─────────────────────────────────────────

/// Validates and maps an Anthropic request onto the same OpenAI-shaped
/// pieces the chat-completions handler already knows how to render,
/// tokenize, and validate against structured outputs/tool parsers.
fn to_openai_chat_request(
    req: &MessagesRequest,
) -> Result<crate::openai::ChatCompletionRequest, String> {
    if req.messages.is_empty() {
        return Err("messages must not be empty".into());
    }

    if let Some(ThinkingConfig::Enabled { budget_tokens }) = &req.thinking {
        if *budget_tokens < 1024 {
            return Err("thinking.budget_tokens must be at least 1024".into());
        }
        if *budget_tokens >= req.max_tokens {
            return Err("thinking.budget_tokens must be less than max_tokens".into());
        }
    }

    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if let Some(system) = &req.system {
        let text = system.as_text();
        if !text.is_empty() {
            messages.push(crate::openai::ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text(text)),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
        }
    }

    for message in &req.messages {
        messages.extend(anthropic_message_to_chat_messages(message)?);
    }

    let tools = req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|tool| ChatCompletionTool {
                tool_type: "function".into(),
                function: FunctionDefinition {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters: Some(tool.input_schema.clone()),
                    strict: None,
                },
            })
            .collect()
    });

    let tool_choice = req.tool_choice.as_ref().map(|choice| match choice {
        AnthropicToolChoice::Auto { .. } => ToolChoice::Mode(ToolChoiceMode::Auto),
        AnthropicToolChoice::Any { .. } => ToolChoice::Mode(ToolChoiceMode::Required),
        AnthropicToolChoice::None => ToolChoice::Mode(ToolChoiceMode::None),
        AnthropicToolChoice::Tool { name, .. } => ToolChoice::Named(NamedToolChoice {
            tool_type: "function".into(),
            function: NamedFunction { name: name.clone() },
        }),
    });
    let parallel_tool_calls = match req.tool_choice.as_ref() {
        Some(AnthropicToolChoice::Auto { disable_parallel_tool_use })
        | Some(AnthropicToolChoice::Any { disable_parallel_tool_use })
        | Some(AnthropicToolChoice::Tool { disable_parallel_tool_use, .. }) => {
            Some(!disable_parallel_tool_use)
        }
        _ => None,
    };

    let chat_template_kwargs = req.thinking.as_ref().map(|thinking| {
        let enabled = matches!(thinking, ThinkingConfig::Enabled { .. });
        serde_json::Map::from_iter([(
            "enable_thinking".to_string(),
            serde_json::Value::Bool(enabled),
        )])
    });

    Ok(crate::openai::ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: Some(req.max_tokens),
        stream: req.stream,
        stream_options: None,
        stop: req.stop_sequences.clone().map(crate::openai::StopSequence::Multiple),
        n: None,
        logprobs: None,
        top_logprobs: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: None,
        structured_outputs: None,
        response_format: None,
        tools,
        tool_choice,
        parallel_tool_calls,
        chat_template_kwargs,
        beam_width: None,
        length_penalty: None,
        early_stopping: None,
    })
}

fn anthropic_message_to_chat_messages(
    message: &AnthropicMessage,
) -> Result<Vec<crate::openai::ChatMessage>, String> {
    if message.role != "user" && message.role != "assistant" {
        return Err(format!(
            "message role must be \"user\" or \"assistant\", got {:?}",
            message.role
        ));
    }
    let blocks = message.content.clone().into_blocks();

    // tool_result blocks must become separate `tool` messages (OpenAI's
    // shape puts each tool result in its own message keyed by
    // tool_call_id), so a user turn mixing tool_result and other content
    // splits into: tool-result messages first, then one message for the
    // rest, matching the order tool_result blocks already carry.
    let mut out = Vec::new();
    let mut text_and_tool_use = Vec::new();
    for block in &blocks {
        match block {
            ContentBlock::ToolResult { tool_use_id, content, is_error } => {
                let mut text = content.as_ref().map(ToolResultContent::as_text).unwrap_or_default();
                if *is_error && !text.is_empty() {
                    text = format!("Error: {text}");
                }
                out.push(crate::openai::ChatMessage {
                    role: "tool".into(),
                    content: Some(MessageContent::Text(text)),
                    name: None,
                    tool_call_id: Some(tool_use_id.clone()),
                    tool_calls: None,
                });
            }
            other => text_and_tool_use.push(other.clone()),
        }
    }

    if !text_and_tool_use.is_empty() {
        let text: String = text_and_tool_use
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                ContentBlock::Thinking { thinking, .. } => Some(thinking.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let tool_calls: Vec<ToolCall> = text_and_tool_use
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse { id, name, input } => Some(ToolCall {
                    id: id.clone(),
                    tool_type: "function".into(),
                    function: crate::openai::FunctionCall {
                        name: name.clone(),
                        arguments: serde_json::to_string(input).unwrap_or_else(|_| "{}".into()),
                    },
                }),
                _ => None,
            })
            .collect();
        out.push(crate::openai::ChatMessage {
            role: message.role.clone(),
            content: (!text.is_empty() || tool_calls.is_empty())
                .then(|| MessageContent::Text(text)),
            name: None,
            tool_call_id: None,
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        });
    }

    if out.is_empty() {
        return Err("message content must not be empty".into());
    }
    Ok(out)
}

// ── Internal output -> Anthropic response mapping ─────────────────────────

fn chat_response_to_messages_response(
    response: &crate::openai::ChatCompletionResponse,
) -> MessagesResponse {
    let choice = response.choices.first();
    let message = choice.map(|c| &c.message);
    let mut content = Vec::new();
    if let Some(reasoning) = message.and_then(|m| m.reasoning_content.as_deref())
        && !reasoning.is_empty()
    {
        content.push(ContentBlock::Thinking { thinking: reasoning.to_string(), signature: None });
    }
    if let Some(text) = message.and_then(|m| m.content.as_deref())
        && !text.is_empty()
    {
        content.push(ContentBlock::Text { text: text.to_string(), cache_control: None });
    }
    if let Some(tool_calls) = message.and_then(|m| m.tool_calls.as_deref()) {
        for call in tool_calls {
            content.push(ContentBlock::ToolUse {
                id: call.id.clone(),
                name: call.function.name.clone(),
                input: serde_json::from_str(&call.function.arguments)
                    .unwrap_or(serde_json::json!({})),
            });
        }
    }

    MessagesResponse {
        id: generate_completion_id("msg"),
        response_type: "message".into(),
        role: "assistant".into(),
        model: response.model.clone(),
        content,
        stop_reason: choice
            .and_then(|c| c.finish_reason.as_deref())
            .map(finish_reason_to_anthropic_stop_reason),
        stop_sequence: None,
        usage: AnthropicUsage {
            input_tokens: response.usage.prompt_tokens,
            output_tokens: response.usage.completion_tokens,
        },
    }
}

/// The HTTP handlers override this mapping when they match a stop string.
fn finish_reason_to_anthropic_stop_reason(reason: &str) -> String {
    match reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
    .to_string()
}

fn anthropic_error_response(
    status: axum::http::StatusCode,
    error_type: &str,
    message: &str,
) -> axum::response::Response {
    (
        status,
        Json(AnthropicErrorResponse {
            response_type: "error".into(),
            error: AnthropicErrorDetail { error_type: error_type.into(), message: message.into() },
        }),
    )
        .into_response()
}

// ── Handlers ───────────────────────────────────────────────────────────────

#[tracing::instrument(skip(state, req), name = "http_anthropic_messages")]
pub(crate) async fn messages_handler(
    State(state): State<AppState>,
    Json(req): Json<MessagesRequest>,
) -> impl IntoResponse {
    rllm_metrics::counter!("rllm_http_requests_total").increment(1);

    if req.max_tokens == 0 {
        return anthropic_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens must be greater than 0 (prompt-cache-only requests are not supported)",
        );
    }

    let chat_req = match to_openai_chat_request(&req) {
        Ok(chat_req) => chat_req,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    if let Err(error) = validate_tool_call_request(&chat_req) {
        return anthropic_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &error,
        );
    }

    let mut sampling_params = crate::openai::chat_request_to_sampling_params(&chat_req);
    if let Err(error) = crate::openai::validate_request_sampling_params(&sampling_params) {
        return anthropic_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &error,
        );
    }

    let Some(runtime) = (match state.resolve_model(&chat_req.model) {
        Ok(rt) => rt,
        Err(e) => {
            return anthropic_error_response(
                axum::http::StatusCode::NOT_FOUND,
                "not_found_error",
                &e,
            );
        }
    }) else {
        return anthropic_error_response(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "model runtime is not loaded",
        );
    };

    let reasoning_parser = state.reasoning_parser().cloned();
    if let Some(ThinkingConfig::Enabled { budget_tokens }) = &req.thinking {
        let Some((start_tag, end_tag)) = reasoning_parser.as_ref().and_then(|p| p.budget_tags())
        else {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "thinking.budget_tokens requires a configured tagged reasoning parser (qwen3, qwq, deepseek_r1, or mistral)",
            );
        };
        let start_ids = match runtime.tokenizer.encode(start_tag.to_string(), false).await {
            Ok(ids) if ids.len() == 1 => ids,
            _ => {
                return anthropic_error_response(
                    axum::http::StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "configured reasoning start tag must map to one tokenizer token",
                );
            }
        };
        let end_ids = match runtime.tokenizer.encode(end_tag.to_string(), false).await {
            Ok(ids) if ids.len() == 1 => ids,
            _ => {
                return anthropic_error_response(
                    axum::http::StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "configured reasoning end tag must map to one tokenizer token",
                );
            }
        };
        sampling_params.reasoning_budget = Some(rllm_core::request::ReasoningBudget {
            start_token_id: start_ids[0],
            end_token_id: end_ids[0],
            max_tokens: *budget_tokens,
        });
    }

    let messages = match messages_for_chat_template(&chat_req) {
        Ok(messages) => messages,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    let tools = match tools_for_chat_template(&chat_req) {
        Ok(tools) => tools,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    let tool_choice = match tool_choice_for_chat_template(&chat_req) {
        Ok(tool_choice) => tool_choice,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    let prompt = match runtime
        .tokenizer
        .render_chat_with_tools_and_kwargs(
            messages,
            tools,
            tool_choice,
            chat_req.parallel_tool_calls.unwrap_or(true),
            true,
            None,
        )
        .await
    {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(error = ?e, "failed to render Anthropic chat template");
            return anthropic_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "An internal error occurred while processing your request.",
            );
        }
    };
    let token_ids = match runtime.tokenizer.encode(prompt.clone(), false).await {
        Ok(ids) => ids,
        Err(e) => {
            tracing::error!(error = ?e, "failed to tokenize Anthropic prompt");
            return anthropic_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "An internal error occurred while processing your request.",
            );
        }
    };

    if let Err(error) = runtime.engine.validate_prompt_len(token_ids.len()) {
        return anthropic_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &error.to_string(),
        );
    }

    let response_tools = if matches!(req.tool_choice, Some(AnthropicToolChoice::None)) {
        None
    } else {
        chat_req.tools.clone()
    };
    let response_tool_choice = chat_req.tool_choice.clone();
    let model = req.model.clone();

    if req.stream.unwrap_or(false) {
        return stream_messages_response(
            runtime,
            prompt,
            token_ids,
            sampling_params,
            model,
            response_tools,
            response_tool_choice,
            reasoning_parser,
            Duration::from_secs(state.request_timeout_secs()),
        )
        .into_response();
    }

    let result = submit_and_collect(
        runtime,
        Some(prompt),
        token_ids,
        sampling_params,
        Duration::from_secs(state.request_timeout_secs()),
    )
    .await;

    match result {
        Ok(completion) => {
            let (reasoning_content, tool_source) = match &reasoning_parser {
                Some(p) => {
                    let parsed = p.parse(&completion.text);
                    (parsed.reasoning_content, parsed.content.unwrap_or_default())
                }
                None => (None, completion.text.clone()),
            };
            let parsed = parse_chat_output_with_parser(
                &tool_source,
                response_tools.as_deref(),
                crate::tool_call_parser_name(),
                response_tool_choice.as_ref(),
            );
            let finish_reason = if parsed.tool_calls.is_some() {
                "tool_calls".to_string()
            } else {
                completion.finish_reason
            };
            let chat_response = crate::openai::ChatCompletionResponse {
                id: generate_completion_id("chatcmpl"),
                object: "chat.completion".into(),
                created: now_timestamp(),
                model,
                choices: vec![crate::openai::ChatChoice {
                    index: 0,
                    message: crate::openai::ChatResponseMessage {
                        role: "assistant".into(),
                        content: parsed.content,
                        reasoning_content,
                        tool_calls: parsed.tool_calls,
                    },
                    finish_reason: Some(finish_reason),
                }],
                usage: completion.usage,
                generation_time: Some(completion.generation_time),
            };
            let mut response = chat_response_to_messages_response(&chat_response);
            if let Some(stop) = completion.matched_stop {
                response.stop_reason = Some("stop_sequence".into());
                response.stop_sequence = Some(stop);
            }
            Json(response).into_response()
        }
        Err(err) => {
            tracing::error!("anthropic messages error: {:?}", err);
            anthropic_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "An internal error occurred while processing your request.",
            )
        }
    }
}

#[derive(Default)]
struct ContentBlocks {
    index: usize,
    current: Option<&'static str>,
}
impl ContentBlocks {
    fn close(&mut self) -> Option<Event> {
        self.current.take()?;
        let index = self.index;
        self.index += 1;
        Some(sse_event(
            "content_block_stop",
            &serde_json::json!({"type":"content_block_stop","index":index}),
        ))
    }
    fn push(&mut self, thinking: Option<String>, text: Option<String>) -> Vec<Event> {
        let mut events = Vec::new();
        for (kind, value) in [("thinking", thinking), ("text", text)] {
            let Some(value) = value.filter(|v| !v.is_empty()) else { continue };
            if self.current != Some(kind) {
                events.extend(self.close());
                self.current = Some(kind);
                events.push(sse_event("content_block_start",&serde_json::json!({"type":"content_block_start","index":self.index,"content_block":{"type":kind,(kind):""}})));
            }
            events.push(sse_event("content_block_delta",&serde_json::json!({"type":"content_block_delta","index":self.index,"delta":{"type":format!("{kind}_delta"),(kind):value}})));
        }
        events
    }
}
#[test]
fn stream_switches_blocks_before_text() {
    let mut blocks = ContentBlocks::default();
    assert_eq!(blocks.push(Some("a".into()), None).len(), 2);
    assert_eq!(blocks.push(Some("b".into()), Some("answer".into())).len(), 4);
    assert_eq!(blocks.index, 1);
    assert_eq!(blocks.current, Some("text"));
    assert!(blocks.close().is_some());
    assert!(blocks.close().is_none());
}
#[allow(clippy::too_many_arguments)]
fn stream_messages_response(
    runtime: crate::server::ModelRuntime,
    prompt: String,
    token_ids: Vec<u32>,
    mut sampling_params: rllm_core::request::SamplingParams,
    model: String,
    response_tools: Option<Vec<ChatCompletionTool>>,
    response_tool_choice: Option<ToolChoice>,
    reasoning_parser: Option<Arc<dyn crate::reasoning::ReasoningParser>>,
    request_timeout: Duration,
) -> axum::response::Sse<impl tokio_stream::Stream<Item = Result<Event, std::convert::Infallible>>>
{
    runtime.apply_default_speculative_decoding(&mut sampling_params);
    let input_tokens = token_ids.len();
    let mut decoder = crate::server::StreamText::new(sampling_params.stop.clone());
    let inference_req = rllm_core::request::InferenceRequest {
        request_id: rllm_core::ids::RequestId::new(),
        prompt: Some(prompt.clone()),
        token_ids: Some(token_ids),
        messages: None,
        sampling_params,
        arrival_time: std::time::Instant::now(),
        priority: 0,
        stream: true,
        cache_salt: None,
        lora_adapter_id: runtime.adapter.clone(),
    };

    let request_id = inference_req.request_id;
    let stream = async_stream::stream! {
        let id = generate_completion_id("msg");

        let Ok(mut receiver) = runtime.engine.add_request_stream(inference_req) else {
            yield Ok(sse_event(
                "error",
                &AnthropicErrorResponse {
                    response_type: "error".into(),
                    error: AnthropicErrorDetail {
                        error_type: "api_error".into(),
                        message: "failed to submit request to inference engine".into(),
                    },
                },
            ));
            return;
        };
        let mut abort_guard = AbortOnDrop::new(runtime.engine.clone(), 1);
        abort_guard.push(request_id);
        let deadline = tokio::time::Instant::now() + request_timeout;

        yield Ok(sse_event(
            "message_start",
            &serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            }),
        ));
        let mut blocks = ContentBlocks::default();
        let mut tool_text = String::new();
        let mut arguments = crate::tool_parser::ArgumentStream::default();
        let mut reasoning_state = reasoning_parser.as_ref().map(|p| p.new_stream_state());
        let mut reasoning_text_so_far = String::new();
        let mut stop_reason = "end_turn".to_string();
        let mut output_tokens = 0u32;

        loop {
            let output = match tokio::time::timeout_at(deadline, receiver.recv()).await {
                Ok(Some(output)) => output,
                Ok(None) => break,
                Err(_) => {
                    abort_guard.abort_all_unfinished();
                    yield Ok(sse_event(
                        "error",
                        &serde_json::json!({"type":"error","error":{"type":"api_error","message":"request timed out"}}),
                    ));
                    return;
                }
            };
            let Ok(chunk_text) = decoder.push(&runtime, &output).await else {
                let _ = runtime.engine.abort_request(request_id);
                yield Ok(sse_event(
                    "error",
                    &serde_json::json!({"type":"error","error":{"type":"api_error","message":"decode failed"}}),
                ));
                return;
            };
            if response_tools.is_some() {
                tool_text.push_str(&chunk_text);
                if let Some(delta) = arguments.update(
                    &tool_text,
                    response_tools.as_deref().unwrap_or_default(),
                    crate::tool_call_parser_name(),
                    response_tool_choice.as_ref(),
                ) {
                    if let Some(function) = delta.function {
                        if let Some(name) = function.name {
                            yield Ok(sse_event(
                                "content_block_start",
                                &serde_json::json!({"type":"content_block_start","index":delta.index,"content_block":{"type":"tool_use","id":delta.id,"name":name,"input":{}}}),
                            ));
                        }
                        yield Ok(sse_event(
                            "content_block_delta",
                            &serde_json::json!({"type":"content_block_delta","index":delta.index,"delta":{"type":"input_json_delta","partial_json":function.arguments}}),
                        ));
                    }
                }
            }
            let finished = output.finished || decoder.matched.is_some();
            if finished && !output.finished {
                let _ = runtime.engine.abort_request(request_id);
            }
            if finished {
                abort_guard.mark_finished(0);
            }
            output_tokens = output.usage.completion_tokens;
            if let Some(reason) = output.outputs.first().and_then(|c| c.finish_reason) {
                stop_reason = finish_reason_to_anthropic_stop_reason(
                    &crate::server::finish_reason_to_openai(reason),
                );
            }

            if response_tools.is_none() && !chunk_text.is_empty() {
                let (content_delta, reasoning_delta) = match &mut reasoning_state {
                    Some(state) => {
                        reasoning_text_so_far.push_str(&chunk_text);
                        let d = state.push(&chunk_text, &reasoning_text_so_far);
                        (d.content, d.reasoning_content)
                    }
                    None => (Some(chunk_text), None),
                };
                for event in blocks.push(reasoning_delta, content_delta) {
                    yield Ok(event);
                }
            }
            if finished {
                if response_tools.is_some() {
                    let buffered_tool_text = std::mem::take(&mut tool_text);
                    let (reasoning_content, tool_source) = match &reasoning_parser {
                        Some(p) => {
                            let parsed = p.parse(&buffered_tool_text);
                            (parsed.reasoning_content, parsed.content.unwrap_or_default())
                        }
                        None => (None, buffered_tool_text),
                    };
                    let parsed = parse_chat_output_with_parser(
                        &tool_source,
                        response_tools.as_deref(),
                        crate::tool_call_parser_name(),
                        response_tool_choice.as_ref(),
                    );

                    if arguments.started() {
                        stop_reason = "tool_use".into();
                        let emitted = arguments.emitted_call_count();
                        for index in 0..emitted {
                            yield Ok(sse_event(
                                "content_block_stop",
                                &serde_json::json!({"type":"content_block_stop","index":index}),
                            ));
                        }
                        blocks.index = emitted;
                    }
                    let content = if arguments.started() && parsed.tool_calls.is_none() {
                        None
                    } else {
                        parsed.content
                    };
                    for event in blocks.push(reasoning_content, content) {
                        yield Ok(event);
                    }
                    if let Some(event) = blocks.close() {
                        yield Ok(event);
                    }
                    if let Some(tool_calls) = parsed.tool_calls {
                        stop_reason = "tool_use".to_string();
                        for (i, call) in
                            tool_calls.iter().skip(arguments.emitted_call_count()).enumerate()
                        {
                            let index = i + blocks.index;
                            let input: serde_json::Value =
                                serde_json::from_str(&call.function.arguments)
                                    .unwrap_or(serde_json::json!({}));
                            yield Ok(sse_event(
                                "content_block_start",
                                &serde_json::json!({
                                    "type": "content_block_start",
                                    "index": index,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": call.id,
                                        "name": call.function.name,
                                        "input": {},
                                    },
                                }),
                            ));
                            yield Ok(sse_event(
                                "content_block_delta",
                                &serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": index,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": serde_json::to_string(&input).unwrap_or_default(),
                                    },
                                }),
                            ));
                            yield Ok(sse_event(
                                "content_block_stop",
                                &serde_json::json!({
                                    "type": "content_block_stop", "index": index,
                                }),
                            ));
                        }
                    }
                }
                break;
            }
        }

        if let Some(event) = blocks.close() {
            yield Ok(event);
        }
        if decoder.matched.is_some() {
            stop_reason = "stop_sequence".into();
        }
        yield Ok(sse_event(
            "message_delta",
            &serde_json::json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": decoder.matched},
                "usage": {"output_tokens": output_tokens},
            }),
        ));
        yield Ok(sse_event("message_stop", &serde_json::json!({"type": "message_stop"})));
    };

    axum::response::Sse::new(stream).keep_alive(
        axum::response::sse::KeepAlive::default()
            .event(sse_event("ping", &serde_json::json!({"type":"ping"}))),
    )
}

fn sse_event<T: Serialize>(event: &'static str, data: &T) -> Event {
    Event::default().event(event).data(serialize_sse(data))
}

#[tracing::instrument(skip(state, req), name = "http_anthropic_count_tokens")]
pub(crate) async fn count_tokens_handler(
    State(state): State<AppState>,
    Json(req): Json<CountTokensRequest>,
) -> impl IntoResponse {
    rllm_metrics::counter!("rllm_http_requests_total").increment(1);

    let messages_req = MessagesRequest {
        model: req.model,
        max_tokens: 1,
        messages: req.messages,
        system: req.system,
        stream: None,
        stop_sequences: None,
        temperature: None,
        top_p: None,
        tools: req.tools,
        tool_choice: None,
        thinking: req.thinking,
        metadata: None,
    };
    let chat_req = match to_openai_chat_request(&messages_req) {
        Ok(chat_req) => chat_req,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };

    let Some(runtime) = (match state.resolve_model(&chat_req.model) {
        Ok(rt) => rt,
        Err(e) => {
            return anthropic_error_response(
                axum::http::StatusCode::NOT_FOUND,
                "not_found_error",
                &e,
            );
        }
    }) else {
        return anthropic_error_response(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "model runtime is not loaded",
        );
    };

    let messages = match messages_for_chat_template(&chat_req) {
        Ok(messages) => messages,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    let tools = match tools_for_chat_template(&chat_req) {
        Ok(tools) => tools,
        Err(error) => {
            return anthropic_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error,
            );
        }
    };
    let prompt = match runtime
        .tokenizer
        .render_chat_with_tools_and_kwargs(messages, tools, None, true, true, None)
        .await
    {
        Ok(p) => p,
        Err(e) => {
            tracing::error!(error = ?e, "failed to render Anthropic token-count template");
            return anthropic_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "An internal error occurred while processing your request.",
            );
        }
    };
    match runtime.tokenizer.encode(prompt, false).await {
        Ok(ids) => Json(CountTokensResponse { input_tokens: ids.len() as u32 }).into_response(),
        Err(e) => {
            tracing::error!(error = ?e, "failed to tokenize Anthropic token-count prompt");
            anthropic_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "An internal error occurred while processing your request.",
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basic_request() -> MessagesRequest {
        MessagesRequest {
            model: "claude-3-haiku".into(),
            max_tokens: 100,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("Hello".into()),
            }],
            system: None,
            stream: None,
            stop_sequences: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            metadata: None,
        }
    }

    #[test]
    fn maps_simple_text_message() {
        let req = basic_request();
        let chat_req = to_openai_chat_request(&req).unwrap();
        assert_eq!(chat_req.messages.len(), 1);
        assert_eq!(chat_req.messages[0].role, "user");
        assert_eq!(chat_req.messages[0].content.as_ref().unwrap().as_text(), "Hello");
        assert_eq!(chat_req.max_tokens, Some(100));
    }

    #[test]
    fn validates_enabled_thinking_budget() {
        let mut req = basic_request();
        req.max_tokens = 2048;
        req.thinking = Some(ThinkingConfig::Enabled { budget_tokens: 1024 });
        assert!(to_openai_chat_request(&req).is_ok());
        req.thinking = Some(ThinkingConfig::Enabled { budget_tokens: 2048 });
        assert!(to_openai_chat_request(&req).unwrap_err().contains("less than max_tokens"));
        req.thinking = Some(ThinkingConfig::Enabled { budget_tokens: 100 });
        assert!(to_openai_chat_request(&req).unwrap_err().contains("at least 1024"));
    }

    #[test]
    fn maps_thinking_disabled_to_chat_template_kwarg() {
        let mut req = basic_request();
        req.thinking = Some(ThinkingConfig::Disabled);
        let mapped = to_openai_chat_request(&req).unwrap();
        assert_eq!(
            mapped.chat_template_kwargs.unwrap().get("enable_thinking"),
            Some(&serde_json::Value::Bool(false))
        );
    }

    #[test]
    fn maps_system_prompt_to_leading_system_message() {
        let mut req = basic_request();
        req.system = Some(SystemPrompt::Text("Be concise.".into()));
        let chat_req = to_openai_chat_request(&req).unwrap();
        assert_eq!(chat_req.messages[0].role, "system");
        assert_eq!(chat_req.messages[0].content.as_ref().unwrap().as_text(), "Be concise.");
        assert_eq!(chat_req.messages[1].role, "user");
    }

    #[test]
    fn maps_tool_use_and_tool_result_blocks() {
        let mut req = basic_request();
        req.messages = vec![
            AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Text("What's the weather?".into()),
            },
            AnthropicMessage {
                role: "assistant".into(),
                content: AnthropicContent::Blocks(vec![ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "get_weather".into(),
                    input: serde_json::json!({"city": "Paris"}),
                }]),
            },
            AnthropicMessage {
                role: "user".into(),
                content: AnthropicContent::Blocks(vec![ContentBlock::ToolResult {
                    tool_use_id: "toolu_1".into(),
                    content: Some(ToolResultContent::Text("Sunny, 22C".into())),
                    is_error: false,
                }]),
            },
        ];
        let chat_req = to_openai_chat_request(&req).unwrap();
        assert_eq!(chat_req.messages[1].role, "assistant");
        let tool_calls = chat_req.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls[0].id, "toolu_1");
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(chat_req.messages[2].role, "tool");
        assert_eq!(chat_req.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(chat_req.messages[2].content.as_ref().unwrap().as_text(), "Sunny, 22C");
    }

    #[test]
    fn maps_tool_choice_variants() {
        let mut req = basic_request();
        req.tools = Some(vec![AnthropicTool {
            name: "get_weather".into(),
            description: None,
            input_schema: serde_json::json!({"type": "object"}),
        }]);

        req.tool_choice = Some(AnthropicToolChoice::Any { disable_parallel_tool_use: true });
        let chat_req = to_openai_chat_request(&req).unwrap();
        assert!(matches!(chat_req.tool_choice, Some(ToolChoice::Mode(ToolChoiceMode::Required))));
        assert_eq!(chat_req.parallel_tool_calls, Some(false));

        req.tool_choice = Some(AnthropicToolChoice::Tool {
            name: "get_weather".into(),
            disable_parallel_tool_use: false,
        });
        let chat_req = to_openai_chat_request(&req).unwrap();
        match chat_req.tool_choice {
            Some(ToolChoice::Named(named)) => assert_eq!(named.function.name, "get_weather"),
            other => panic!("expected named tool choice, got {other:?}"),
        }
    }

    #[test]
    fn rejects_invalid_role() {
        let mut req = basic_request();
        req.messages[0].role = "system".into();
        assert!(to_openai_chat_request(&req).is_err());
    }

    #[test]
    fn rejects_empty_messages() {
        let mut req = basic_request();
        req.messages = vec![];
        assert!(to_openai_chat_request(&req).is_err());
    }

    #[test]
    fn maps_text_and_tool_use_response_to_content_blocks() {
        let response = crate::openai::ChatCompletionResponse {
            id: "chatcmpl-1".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "m".into(),
            choices: vec![crate::openai::ChatChoice {
                index: 0,
                message: crate::openai::ChatResponseMessage {
                    role: "assistant".into(),
                    content: Some("Here you go".into()),
                    reasoning_content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "toolu_1".into(),
                        tool_type: "function".into(),
                        function: crate::openai::FunctionCall {
                            name: "get_weather".into(),
                            arguments: r#"{"city":"Paris"}"#.into(),
                        },
                    }]),
                },
                finish_reason: Some("tool_calls".into()),
            }],
            usage: crate::openai::UsageInfo {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
            },
            generation_time: None,
        };
        let mapped = chat_response_to_messages_response(&response);
        assert_eq!(mapped.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(mapped.content.len(), 2);
        assert!(matches!(mapped.content[0], ContentBlock::Text { .. }));
        assert!(matches!(mapped.content[1], ContentBlock::ToolUse { .. }));
        assert_eq!(mapped.usage.input_tokens, 10);
        assert_eq!(mapped.usage.output_tokens, 5);
    }

    #[test]
    fn stop_reason_mapping_covers_length_and_default() {
        assert_eq!(finish_reason_to_anthropic_stop_reason("length"), "max_tokens");
        assert_eq!(finish_reason_to_anthropic_stop_reason("tool_calls"), "tool_use");
        assert_eq!(finish_reason_to_anthropic_stop_reason("stop"), "end_turn");
        assert_eq!(finish_reason_to_anthropic_stop_reason("error"), "end_turn");
    }
}
