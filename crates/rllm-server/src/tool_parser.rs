//! Model-family tool-call parsers, selected with `--tool-call-parser`.
//!
//! ArgumentStream supports a leading JSON call in HTTP streams. The
//! family parsers handle complete outputs, including subsequent calls.

use std::collections::HashSet;

use crate::openai::{ChatCompletionTool, FunctionCall, ToolCall, generate_tool_call_id};

/// Result of parsing one complete model response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedToolCalls {
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
}

fn no_calls(text: &str) -> ExtractedToolCalls {
    ExtractedToolCalls { content: Some(text.to_string()), tool_calls: None }
}

/// Parses one model family's native tool-call text into the OpenAI shape.
pub trait ToolCallParser: Send + Sync {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls;
}

/// Looks up a parser by its vLLM-compatible `--tool-call-parser` name.
pub fn parser_by_name(name: &str) -> Option<Box<dyn ToolCallParser>> {
    match name {
        "hermes" => Some(Box::new(HermesParser)),
        "mistral" => Some(Box::new(MistralParser)),
        "llama3_function" => Some(Box::new(LlamaFunction)),
        "llama3_json" => Some(Box::new(Llama3JsonParser)),
        "pythonic" => Some(Box::new(PythonicParser)),
        "qwen3_coder" => Some(Box::new(Qwen3CoderParser)),
        "deepseek_v3" => Some(Box::new(DeepseekV3Parser)),
        _ => None,
    }
}

/// Names accepted by [`parser_by_name`], for CLI validation/help text.
pub const PARSER_NAMES: &[&str] = &[
    "hermes",
    "mistral",
    "llama3_json",
    "llama3_function",
    "pythonic",
    "qwen3_coder",
    "deepseek_v3",
];

fn allowed_names(tools: &[ChatCompletionTool]) -> HashSet<&str> {
    tools.iter().map(|tool| tool.function.name.as_str()).collect()
}

fn nonempty(text: &str) -> Option<String> {
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn build_tool_call(name: String, arguments: String) -> ToolCall {
    ToolCall {
        id: generate_tool_call_id(),
        tool_type: "function".to_string(),
        function: FunctionCall { name, arguments },
    }
}

// ── Hermes (`<tool_call>{...}</tool_call>`) ─────────────────────────────────

/// Shared Nous-Hermes / Qwen2.5 tag format. vLLM's `Hermes2ProToolParser`
/// matches both a closed `<tool_call>...</tool_call>` region and a trailing
/// unclosed one (`<tool_call>(.*?)</tool_call>|<tool_call>(.*)`), which is
/// what makes it recover a tool call truncated by `max_tokens` (the request
/// still finishes with `finish_reason: length`, but the call is returned).
struct HermesParser;

impl ToolCallParser for HermesParser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        const OPEN: &str = "<tool_call>";
        const CLOSE: &str = "</tool_call>";
        if !text.contains(OPEN) {
            return no_calls(text);
        }
        let names = allowed_names(tools);
        let mut calls = Vec::new();
        let mut cursor = 0;
        while let Some(rel_start) = text[cursor..].find(OPEN) {
            let start = cursor + rel_start;
            let body_start = start + OPEN.len();
            let (body, next_cursor) = match text[body_start..].find(CLOSE) {
                Some(rel_end) => {
                    (&text[body_start..body_start + rel_end], body_start + rel_end + CLOSE.len())
                }
                None => (&text[body_start..], text.len()),
            };
            match serde_json::from_str::<serde_json::Value>(body.trim()) {
                Ok(value) => match hermes_call_from_value(value, &names) {
                    Some(call) => calls.push(call),
                    None => return no_calls(text),
                },
                Err(_) => return no_calls(text),
            }
            cursor = next_cursor;
        }
        if calls.is_empty() {
            return no_calls(text);
        }
        let content = nonempty(&text[..text.find(OPEN).unwrap_or(text.len())]);
        ExtractedToolCalls { content, tool_calls: Some(calls) }
    }
}

fn hermes_call_from_value(value: serde_json::Value, names: &HashSet<&str>) -> Option<ToolCall> {
    let object = value.as_object()?;
    let name = object.get("name")?.as_str()?.to_string();
    if !names.contains(name.as_str()) {
        return None;
    }
    let arguments = object.get("arguments").cloned().unwrap_or_else(|| serde_json::json!({}));
    Some(build_tool_call(name, serde_json::to_string(&arguments).ok()?))
}

// ── Mistral (`[TOOL_CALLS]name...`) ─────────────────────────────────────────

/// Mistral's `[TOOL_CALLS]` marker followed by a JSON array of
/// `{"name": ..., "arguments": {...}}` objects.
struct MistralParser;

impl ToolCallParser for MistralParser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        const BOT: &str = "[TOOL_CALLS]";
        let Some(bot_pos) = text.find(BOT) else {
            return no_calls(text);
        };
        let content = nonempty(&text[..bot_pos]);
        let tail = text[bot_pos + BOT.len()..].trim();

        let parsed = serde_json::from_str::<serde_json::Value>(tail).ok().or_else(|| {
            // Models occasionally pad the array with trailing commentary;
            // fall back to the first `[...]` span, as vLLM's parser does.
            let start = tail.find('[')?;
            let end = tail.rfind(']')?;
            (end > start)
                .then_some(())
                .and_then(|()| serde_json::from_str::<serde_json::Value>(&tail[start..=end]).ok())
        });
        let Some(serde_json::Value::Array(items)) = parsed else {
            return no_calls(text);
        };

        let names = allowed_names(tools);
        let mut calls = Vec::with_capacity(items.len());
        for item in items {
            match hermes_call_from_value(item, &names) {
                Some(call) => calls.push(call),
                None => return no_calls(text),
            }
        }
        if calls.is_empty() {
            return no_calls(text);
        }
        ExtractedToolCalls { content, tool_calls: Some(calls) }
    }
}

// ── Llama 3.1/3.2/4 JSON (`<|python_tag|>` or bare `{`) ─────────────────────

/// Llama's `<|python_tag|>` marker (optional — the model may also emit the
/// JSON directly), followed by one or more whitespace/`; `-separated JSON
/// objects with `name` and `arguments` (or `parameters`, which some Llama
/// checkpoints use instead).
struct Llama3JsonParser;
struct LlamaFunction;
impl ToolCallParser for LlamaFunction {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        let Some((name, body)) = text
            .trim()
            .strip_prefix("<function=")
            .and_then(|s| s.strip_suffix("</function>"))
            .and_then(|s| s.split_once('>'))
        else {
            return no_calls(text);
        };
        if !allowed_names(tools).contains(name)
            || !matches!(
                serde_json::from_str::<serde_json::Value>(body),
                Ok(serde_json::Value::Object(_))
            )
        {
            return no_calls(text);
        }
        ExtractedToolCalls {
            content: None,
            tool_calls: Some(vec![build_tool_call(name.to_owned(), body.trim().to_owned())]),
        }
    }
}

impl ToolCallParser for Llama3JsonParser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        const BOT: &str = "<|python_tag|>";
        let starts_bare = text.trim_start().starts_with('{');
        if !text.starts_with(BOT) && !starts_bare {
            return no_calls(text);
        }
        let content = text.find(BOT).map(|pos| nonempty(&text[..pos])).unwrap_or(None);
        let body = text.strip_prefix(BOT).unwrap_or(text);

        let mut stream = serde_json::Deserializer::from_str(body).into_iter::<serde_json::Value>();
        let mut objects = Vec::new();
        for item in &mut stream {
            match item {
                Ok(value) => objects.push(value),
                Err(_) => return no_calls(text),
            }
        }
        if objects.is_empty() {
            return no_calls(text);
        }

        let names = allowed_names(tools);
        let mut calls = Vec::with_capacity(objects.len());
        for object in objects {
            let Some(map) = object.as_object() else {
                return no_calls(text);
            };
            let Some(name) = map.get("name").and_then(serde_json::Value::as_str) else {
                return no_calls(text);
            };
            if !names.contains(name) {
                return no_calls(text);
            }
            let arguments = map
                .get("arguments")
                .or_else(|| map.get("parameters"))
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let Ok(arguments) = serde_json::to_string(&arguments) else {
                return no_calls(text);
            };
            calls.push(build_tool_call(name.to_string(), arguments));
        }
        ExtractedToolCalls { content, tool_calls: Some(calls) }
    }
}

// ── Pythonic (Llama 3.2/4: `[func(arg="val"), func2(x=1)]`) ─────────────────

/// Python call syntax, as used by Llama 3.2's and Llama 4's pythonic tool
/// template: a bracketed list of calls, each a bareword function name
/// followed by `(key=value, ...)` where values are Python literals (quoted
/// strings, numbers, `True`/`False`/`None`, lists, and dicts).
struct PythonicParser;

impl ToolCallParser for PythonicParser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        let trimmed = text.trim();
        if !trimmed.starts_with('[') {
            return no_calls(text);
        }
        let names = allowed_names(tools);
        let Some(raw_calls) = pyparse::parse_call_list(trimmed) else {
            return no_calls(text);
        };
        let mut calls = Vec::with_capacity(raw_calls.len());
        for (name, kwargs) in raw_calls {
            if !names.contains(name.as_str()) {
                return no_calls(text);
            }
            let Ok(arguments) = serde_json::to_string(&serde_json::Value::Object(kwargs)) else {
                return no_calls(text);
            };
            calls.push(build_tool_call(name, arguments));
        }
        if calls.is_empty() {
            return no_calls(text);
        }
        ExtractedToolCalls { content: None, tool_calls: Some(calls) }
    }
}

/// Minimal recursive-descent parser for the restricted subset of Python
/// literal syntax that appears in pythonic tool-call output: no rllm
/// dependency has a Python parser, and `ast.parse` has no Rust equivalent,
/// so this implements just enough of the grammar (strings, numbers,
/// booleans, `None`, lists, dicts, and `name(kw=value, ...)` calls).
mod pyparse {
    pub(super) fn parse_call_list(
        text: &str,
    ) -> Option<Vec<(String, serde_json::Map<String, serde_json::Value>)>> {
        let mut p = Parser { s: text, pos: 0 };
        p.skip_ws();
        p.expect('[')?;
        let mut calls = Vec::new();
        p.skip_ws();
        if p.peek() == Some(']') {
            p.pos += 1;
        } else {
            loop {
                calls.push(p.parse_call()?);
                p.skip_ws();
                match p.peek() {
                    Some(',') => {
                        p.pos += 1;
                        p.skip_ws();
                    }
                    Some(']') => {
                        p.pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        }
        p.skip_ws();
        if p.pos != p.s.len() {
            return None;
        }
        Some(calls)
    }

    struct Parser<'a> {
        s: &'a str,
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<char> {
            self.s[self.pos..].chars().next()
        }

        fn skip_ws(&mut self) {
            while let Some(c) = self.peek() {
                if c.is_whitespace() {
                    self.pos += c.len_utf8();
                } else {
                    break;
                }
            }
        }

        fn expect(&mut self, c: char) -> Option<()> {
            if self.peek() == Some(c) {
                self.pos += c.len_utf8();
                Some(())
            } else {
                None
            }
        }

        fn parse_identifier(&mut self) -> Option<String> {
            let start = self.pos;
            let mut chars = self.s[self.pos..].chars();
            let first = chars.next()?;
            if !(first.is_alphabetic() || first == '_') {
                return None;
            }
            self.pos += first.len_utf8();
            while let Some(c) = self.peek() {
                if c.is_alphanumeric() || c == '_' {
                    self.pos += c.len_utf8();
                } else {
                    break;
                }
            }
            Some(self.s[start..self.pos].to_string())
        }

        fn parse_call(&mut self) -> Option<(String, serde_json::Map<String, serde_json::Value>)> {
            self.skip_ws();
            let name = self.parse_identifier()?;
            self.skip_ws();
            self.expect('(')?;
            let mut kwargs = serde_json::Map::new();
            self.skip_ws();
            if self.peek() == Some(')') {
                self.pos += 1;
                return Some((name, kwargs));
            }
            loop {
                self.skip_ws();
                let key = self.parse_identifier()?;
                self.skip_ws();
                self.expect('=')?;
                self.skip_ws();
                let value = self.parse_value()?;
                kwargs.insert(key, value);
                self.skip_ws();
                match self.peek() {
                    Some(',') => {
                        self.pos += 1;
                    }
                    Some(')') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            Some((name, kwargs))
        }

        fn parse_value(&mut self) -> Option<serde_json::Value> {
            self.skip_ws();
            match self.peek()? {
                '\'' | '"' => self.parse_string().map(serde_json::Value::String),
                '[' => self.parse_list(),
                '{' => self.parse_dict(),
                c if c.is_ascii_digit() || c == '-' => self.parse_number(),
                _ => self.parse_bareword(),
            }
        }

        fn parse_string(&mut self) -> Option<String> {
            let quote = self.peek()?;
            self.pos += 1;
            let mut out = String::new();
            loop {
                let c = self.peek()?;
                self.pos += c.len_utf8();
                if c == quote {
                    return Some(out);
                }
                if c == '\\' {
                    let escaped = self.peek()?;
                    self.pos += escaped.len_utf8();
                    out.push(match escaped {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        other => other,
                    });
                } else {
                    out.push(c);
                }
            }
        }

        fn parse_number(&mut self) -> Option<serde_json::Value> {
            let start = self.pos;
            if self.peek() == Some('-') {
                self.pos += 1;
            }
            let mut is_float = false;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.pos += 1;
                } else if c == '.' && !is_float {
                    is_float = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let token = &self.s[start..self.pos];
            if is_float {
                token
                    .parse::<f64>()
                    .ok()
                    .and_then(serde_json::Number::from_f64)
                    .map(serde_json::Value::Number)
            } else {
                token.parse::<i64>().ok().map(|n| serde_json::Value::Number(n.into()))
            }
        }

        fn parse_bareword(&mut self) -> Option<serde_json::Value> {
            let word = self.parse_identifier()?;
            match word.as_str() {
                "True" => Some(serde_json::Value::Bool(true)),
                "False" => Some(serde_json::Value::Bool(false)),
                "None" => Some(serde_json::Value::Null),
                _ => None,
            }
        }

        fn parse_list(&mut self) -> Option<serde_json::Value> {
            self.expect('[')?;
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(']') {
                self.pos += 1;
                return Some(serde_json::Value::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(',') => {
                        self.pos += 1;
                        self.skip_ws();
                    }
                    Some(']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            Some(serde_json::Value::Array(items))
        }

        fn parse_dict(&mut self) -> Option<serde_json::Value> {
            self.expect('{')?;
            let mut map = serde_json::Map::new();
            self.skip_ws();
            if self.peek() == Some('}') {
                self.pos += 1;
                return Some(serde_json::Value::Object(map));
            }
            loop {
                self.skip_ws();
                let key = match self.peek()? {
                    '\'' | '"' => self.parse_string()?,
                    _ => return None,
                };
                self.skip_ws();
                self.expect(':')?;
                self.skip_ws();
                let value = self.parse_value()?;
                map.insert(key, value);
                self.skip_ws();
                match self.peek() {
                    Some(',') => {
                        self.pos += 1;
                        self.skip_ws();
                    }
                    Some('}') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
            Some(serde_json::Value::Object(map))
        }
    }
}

// ── Qwen3-Coder (`<tool_call><function=f><parameter=p>v</parameter>...`) ───

/// Qwen3-Coder's XML-flavored tags: a `<tool_call>` wrapper, a
/// `<function=NAME>` body, and `<parameter=NAME>VALUE</parameter>` pairs.
/// Parameter values are coerced using the matching tool's declared JSON
/// Schema type (string/int/float/bool/object/array), falling back to a
/// plain string — the same behavior as vLLM's `convert_param_value`.
struct Qwen3CoderParser;

impl ToolCallParser for Qwen3CoderParser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        const FUNCTION_PREFIX: &str = "<function=";
        if !text.contains(FUNCTION_PREFIX) {
            return no_calls(text);
        }
        let names = allowed_names(tools);
        let mut calls = Vec::new();
        let mut cursor = 0;
        let mut any_match = false;
        while let Some(rel_start) = text[cursor..].find(FUNCTION_PREFIX) {
            any_match = true;
            let start = cursor + rel_start + FUNCTION_PREFIX.len();
            let Some(rel_name_end) = text[start..].find('>') else { break };
            let name_end = start + rel_name_end;
            let name = text[start..name_end].to_string();
            if !names.contains(name.as_str()) {
                return no_calls(text);
            }
            let body_start = name_end + 1;
            const FUNCTION_CLOSE: &str = "</function>";
            let (body, next_cursor) = match text[body_start..].find(FUNCTION_CLOSE) {
                Some(rel_end) => (
                    &text[body_start..body_start + rel_end],
                    body_start + rel_end + FUNCTION_CLOSE.len(),
                ),
                None => (&text[body_start..], text.len()),
            };
            let param_schema = tool_parameter_schema(tools, &name);
            let arguments = parse_qwen3_parameters(body, param_schema);
            calls.push(build_tool_call(name, arguments));
            cursor = next_cursor;
        }
        if !any_match || calls.is_empty() {
            return no_calls(text);
        }
        let content_end = text.find(FUNCTION_PREFIX).unwrap_or(text.len());
        let content_end = text[..content_end].find("<tool_call>").unwrap_or(content_end);
        ExtractedToolCalls { content: nonempty(&text[..content_end]), tool_calls: Some(calls) }
    }
}

fn tool_parameter_schema<'a>(
    tools: &'a [ChatCompletionTool],
    name: &str,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    let tool = tools.iter().find(|tool| tool.function.name == name)?;
    let params = tool.function.parameters.as_ref()?;
    params.get("properties").and_then(serde_json::Value::as_object).or_else(|| params.as_object())
}

fn parse_qwen3_parameters(
    body: &str,
    schema: Option<&serde_json::Map<String, serde_json::Value>>,
) -> String {
    const PARAM_PREFIX: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";
    let mut map = serde_json::Map::new();
    let mut cursor = 0;
    while let Some(rel_start) = body[cursor..].find(PARAM_PREFIX) {
        let start = cursor + rel_start + PARAM_PREFIX.len();
        let Some(rel_name_end) = body[start..].find('>') else { break };
        let name_end = start + rel_name_end;
        let param_name = &body[start..name_end];
        let value_start = name_end + 1;
        let (raw_value, next_cursor) = match body[value_start..].find(PARAM_CLOSE) {
            Some(rel_end) => (
                &body[value_start..value_start + rel_end],
                value_start + rel_end + PARAM_CLOSE.len(),
            ),
            None => (&body[value_start..], body.len()),
        };
        let value = raw_value.strip_prefix('\n').unwrap_or(raw_value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let param_type = schema
            .and_then(|schema| schema.get(param_name))
            .and_then(|config| config.get("type"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("string");
        map.insert(param_name.to_string(), coerce_qwen3_param(value, param_type));
        cursor = next_cursor;
    }
    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string())
}

fn coerce_qwen3_param(value: &str, param_type: &str) -> serde_json::Value {
    if value.eq_ignore_ascii_case("null") {
        return serde_json::Value::Null;
    }
    match param_type {
        "integer" | "int" => value
            .parse::<i64>()
            .map(|n| serde_json::Value::Number(n.into()))
            .unwrap_or_else(|_| serde_json::Value::String(value.to_string())),
        "number" | "float" => value
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(serde_json::Value::Number)
            .unwrap_or_else(|| serde_json::Value::String(value.to_string())),
        "boolean" | "bool" => match value.to_ascii_lowercase().as_str() {
            "true" => serde_json::Value::Bool(true),
            "false" => serde_json::Value::Bool(false),
            _ => serde_json::Value::String(value.to_string()),
        },
        "object" | "array" => serde_json::from_str(value)
            .unwrap_or_else(|_| serde_json::Value::String(value.to_string())),
        _ => serde_json::Value::String(value.to_string()),
    }
}

// ── DeepSeek-V3 (special-token delimited, fenced JSON args) ─────────────────

/// DeepSeek-V3's dedicated special tokens around one or more tool calls,
/// each carrying its arguments as a fenced ` ```json ` block:
/// `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME\n```json\n{...}\n````<｜tool▁call▁end｜>...<｜tool▁calls▁end｜>`.
struct DeepseekV3Parser;

impl ToolCallParser for DeepseekV3Parser {
    fn extract(&self, text: &str, tools: &[ChatCompletionTool]) -> ExtractedToolCalls {
        const CALLS_START: &str = "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>";
        const CALLS_END: &str = "<\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}>";
        const CALL_START: &str = "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>";
        const CALL_END: &str = "<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>";
        const SEP: &str = "<\u{ff5c}tool\u{2581}sep\u{ff5c}>";

        let Some(calls_start) = text.find(CALLS_START) else {
            return no_calls(text);
        };
        let names = allowed_names(tools);
        let mut calls = Vec::new();
        let mut cursor = calls_start;
        while let Some(rel_start) = text[cursor..].find(CALL_START) {
            let start = cursor + rel_start + CALL_START.len();
            let Some(rel_end) = text[start..].find(CALL_END) else { break };
            let body = &text[start..start + rel_end];
            cursor = start + rel_end + CALL_END.len();

            let Some(sep) = body.find(SEP) else { return no_calls(text) };
            let name_start = sep + SEP.len();
            let Some(fence_start) = body[name_start..].find("```json\n") else {
                return no_calls(text);
            };
            let name = body[name_start..name_start + fence_start].trim().to_string();
            if !names.contains(name.as_str()) {
                return no_calls(text);
            }
            let args_start = name_start + fence_start + "```json\n".len();
            let Some(fence_end) = body[args_start..].rfind("\n```") else {
                return no_calls(text);
            };
            let arguments = body[args_start..args_start + fence_end].to_string();
            if serde_json::from_str::<serde_json::Value>(&arguments).is_err() {
                return no_calls(text);
            }
            calls.push(build_tool_call(name, arguments));
        }
        if calls.is_empty() {
            return no_calls(text);
        }
        let mut content = text[..calls_start].to_string();
        if let Some(calls_end) = text.find(CALLS_END) {
            content.push_str(&text[calls_end + CALLS_END.len()..]);
        }
        ExtractedToolCalls { content: nonempty(&content), tool_calls: Some(calls) }
    }
}

/// The leading call may stream before the outer wrapper closes. The final
/// parser still handles any following calls and non-JSON formats.
#[derive(Default)]
pub(crate) struct ArgumentStream {
    emitted: usize,
    emitted_calls: usize,
}

impl ArgumentStream {
    pub fn started(&self) -> bool {
        self.emitted > 0 || self.emitted_calls > 0
    }

    /// Number of complete calls already sent as streaming deltas.  The final
    /// response parser uses this to avoid replaying calls that arrived before
    /// the model's final token.
    pub fn emitted_call_count(&self) -> usize {
        self.emitted_calls
    }

    pub fn update(
        &mut self,
        text: &str,
        tools: &[ChatCompletionTool],
        parser: Option<&str>,
        choice: Option<&crate::openai::ToolChoice>,
    ) -> Option<crate::openai::ToolCallDelta> {
        use crate::openai::{FunctionCallDelta, ToolCallDelta, ToolChoice, ToolChoiceMode};
        let text = text.trim_start();
        let forced = matches!(
            choice,
            Some(ToolChoice::Named(_) | ToolChoice::Mode(ToolChoiceMode::Required))
        );
        let text = if forced && parser != Some("pythonic") && text.starts_with('[') {
            &text[1..]
        } else {
            text
        };

        // Pythonic syntax does not expose JSON arguments until a call closes;
        // emit each completed call once.  Qwen3-Coder is similar: parameter
        // values are XML text and must not be re-emitted as a growing JSON
        // object while the value is still arriving.  We still stream as soon
        // as each complete call's closing marker is seen, including multiple
        // calls in one response.
        if matches!(parser, Some("pythonic" | "qwen3_coder")) {
            let complete = if parser == Some("qwen3_coder") {
                text.matches("</function>").count()
            } else {
                usize::MAX
            };
            let extracted = parser_by_name(parser.unwrap()).map(|p| p.extract(text, tools))?;
            let calls = extracted.tool_calls?;
            let limit = calls.len().min(complete);
            if self.emitted_calls >= limit {
                return None;
            }
            let index = self.emitted_calls;
            let call = &calls[index];
            self.emitted_calls += 1;
            return Some(crate::openai::ToolCallDelta {
                index: index as u32,
                id: Some(call.id.clone()),
                tool_type: Some(call.tool_type.clone()),
                function: Some(crate::openai::FunctionCallDelta {
                    name: Some(call.function.name.clone()),
                    arguments: Some(call.function.arguments.clone()),
                }),
            });
        }
        let (name, args) = if let Some(function) = text.strip_prefix("<function=") {
            let (name, body) = function.split_once('>')?;
            (name.to_owned(), body.trim_start())
        } else if let Some(call) = text.strip_prefix("<｜tool▁call▁begin｜>") {
            let (name, body) = call.split_once("<｜tool▁sep｜>")?;
            let body = body.split_once("```json")?.1.trim_start();
            (name.trim().to_owned(), body.trim_start_matches(['\n', '\r']))
        } else {
            let body = match parser {
                None | Some("hermes") => text.strip_prefix("<tool_call>")?,
                Some("mistral") => {
                    text.strip_prefix("[TOOL_CALLS]")?.trim_start().strip_prefix('[')?
                }
                Some("llama3_json") => text.strip_prefix("<|python_tag|>").unwrap_or(text),
                _ => return None,
            };
            let name_field = body
                .trim_start()
                .strip_prefix('{')?
                .trim_start()
                .strip_prefix("\"name\"")?
                .trim_start()
                .strip_prefix(':')?
                .trim_start();
            let mut names = serde_json::Deserializer::from_str(name_field).into_iter::<String>();
            let name = names.next()?.ok()?;
            let field =
                name_field[names.byte_offset()..].trim_start().strip_prefix(',')?.trim_start();
            let args = field
                .strip_prefix("\"arguments\"")
                .or_else(|| field.strip_prefix("\"parameters\""))?
                .trim_start()
                .strip_prefix(':')?
                .trim_start();
            (name, args)
        };
        if !tools.iter().any(|t| t.function.name == name)
            || matches!(choice,Some(ToolChoice::Named(c)) if c.function.name!=name)
        {
            return None;
        }
        if !args.starts_with('{') {
            return None;
        }
        let mut values =
            serde_json::Deserializer::from_str(args).into_iter::<serde::de::IgnoredAny>();
        let end = match values.next()? {
            Ok(_) => values.byte_offset(),
            Err(e) if e.is_eof() => args.len(),
            Err(_) => return None,
        };
        if end <= self.emitted {
            return None;
        }
        let first = !self.started();
        let arguments = args[self.emitted..end].to_owned();
        self.emitted = end;
        self.emitted_calls = self.emitted_calls.max(1);
        Some(ToolCallDelta {
            index: 0,
            id: first.then(generate_tool_call_id),
            tool_type: first.then(|| "function".into()),
            function: Some(FunctionCallDelta {
                name: first.then_some(name),
                arguments: Some(arguments),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<ChatCompletionTool> {
        vec![
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "type": "function",
                "function": {"name": "get_time"}
            }))
            .unwrap(),
        ]
    }

    #[test]
    fn hermes_parses_closed_tag() {
        let parser = HermesParser;
        let out = parser.extract(
            r#"Sure.<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
            &tools(),
        );
        assert_eq!(out.content.as_deref(), Some("Sure."));
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Paris"})
        );
    }

    #[test]
    fn hermes_recovers_unclosed_tag_truncated_by_length() {
        let parser = HermesParser;
        let out = parser
            .extract(r#"<tool_call>{"name":"get_weather","arguments":{"city":"Rome"}}"#, &tools());
        assert_eq!(out.tool_calls.unwrap()[0].function.name, "get_weather");
    }

    #[test]
    fn hermes_unknown_name_falls_back_to_content() {
        let parser = HermesParser;
        let out = parser
            .extract(r#"<tool_call>{"name":"delete_all","arguments":{}}</tool_call>"#, &tools());
        assert!(out.tool_calls.is_none());
    }

    #[test]
    fn streamed_arguments_stop_at_object_boundary() {
        let args = r#"{"city":"東京}","nested":{"x":2}}"#;
        let text = format!(r#"<tool_call>{{"name":"get_time","arguments":{args}}}</tool_call>"#);
        let mut stream = ArgumentStream::default();
        let mut result = String::new();
        let mut chunks = 0;
        for (i, c) in text.char_indices() {
            if let Some(delta) =
                stream.update(&text[..i + c.len_utf8()], &tools(), Some("hermes"), None)
            {
                assert_eq!(delta.id.is_some(), chunks == 0);
                chunks += 1;
                result.push_str(&delta.function.unwrap().arguments.unwrap());
            }
        }
        assert!(chunks > 1);
        assert_eq!(result, args);
    }

    #[test]
    fn streams_llama_function_json_arguments() {
        let text = "<function=get_time>{\"timezone\":\"UTC\"}</function>";
        let mut stream = ArgumentStream::default();
        let mut emitted = String::new();
        for (i, ch) in text.char_indices() {
            if let Some(delta) =
                stream.update(&text[..i + ch.len_utf8()], &tools(), Some("llama3_function"), None)
            {
                emitted.push_str(&delta.function.unwrap().arguments.unwrap());
            }
        }
        assert_eq!(emitted, r#"{"timezone":"UTC"}"#);
    }

    #[test]
    fn streams_deepseek_fenced_json_arguments() {
        let text = "<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>UTC\n```json\n{\"timezone\":\"UTC\"}\n```<｜tool▁call▁end｜>";
        let mut stream = ArgumentStream::default();
        let mut emitted = String::new();
        for (i, ch) in text.char_indices() {
            if let Some(delta) =
                stream.update(&text[..i + ch.len_utf8()], &tools(), Some("deepseek_v3"), None)
            {
                emitted.push_str(&delta.function.unwrap().arguments.unwrap());
            }
        }
        assert_eq!(emitted, r#"{"timezone":"UTC"}"#);
    }
    #[test]
    fn llama_function_checks_arguments() {
        assert!(
            LlamaFunction
                .extract("<function=get_time>{}</function>", &tools())
                .tool_calls
                .is_some()
        );
        assert!(
            LlamaFunction
                .extract("<function=get_time>[]</function>", &tools())
                .tool_calls
                .is_none()
        );
    }
    #[test]
    fn mistral_parses_bot_token_array() {
        let parser = MistralParser;
        let out = parser.extract(
            r#"[TOOL_CALLS][{"name":"get_time","arguments":{"timezone":"UTC"}}]"#,
            &tools(),
        );
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls[0].function.name, "get_time");
    }

    #[test]
    fn mistral_no_bot_token_is_content() {
        let parser = MistralParser;
        let out = parser.extract("just text", &tools());
        assert_eq!(out.content.as_deref(), Some("just text"));
        assert!(out.tool_calls.is_none());
    }

    #[test]
    fn llama3_json_parses_python_tag_prefix() {
        let parser = Llama3JsonParser;
        let out = parser.extract(
            r#"<|python_tag|>{"name":"get_weather","parameters":{"city":"Oslo"}}"#,
            &tools(),
        );
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Oslo"})
        );
    }

    #[test]
    fn llama3_json_parses_bare_brace_without_prefix() {
        let parser = Llama3JsonParser;
        let out = parser.extract(r#"{"name":"get_time","arguments":{}}"#, &tools());
        assert_eq!(out.tool_calls.unwrap()[0].function.name, "get_time");
    }

    #[test]
    fn pythonic_parses_call_list() {
        let parser = PythonicParser;
        let out =
            parser.extract(r#"[get_weather(city="Tokyo"), get_time(timezone='JST')]"#, &tools());
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Tokyo"})
        );
        assert_eq!(calls[1].function.name, "get_time");
    }

    #[test]
    fn pythonic_supports_literal_types() {
        let parser = PythonicParser;
        let out = parser.extract(
            r#"[get_weather(city="NYC", metric=True, days=[1, 2, 3], extra=None)]"#,
            &tools(),
        );
        let args: serde_json::Value =
            serde_json::from_str(&out.tool_calls.unwrap()[0].function.arguments).unwrap();
        assert_eq!(args["metric"], serde_json::json!(true));
        assert_eq!(args["days"], serde_json::json!([1, 2, 3]));
        assert_eq!(args["extra"], serde_json::Value::Null);
    }

    #[test]
    fn pythonic_malformed_syntax_is_content() {
        let parser = PythonicParser;
        let out = parser.extract("[not valid python(", &tools());
        assert!(out.tool_calls.is_none());
    }

    #[test]
    fn streams_pythonic_calls_once_when_list_closes() {
        let text = r#"[get_weather(city="Tokyo"), get_time(timezone="JST")]"#;
        let mut stream = ArgumentStream::default();
        let mut deltas = Vec::new();
        for i in 1..=text.len() {
            if let Some(delta) = stream.update(&text[..i], &tools(), Some("pythonic"), None) {
                deltas.push(delta);
            }
        }
        assert_eq!(deltas.len(), 1, "a complete Python list is emitted atomically");
        assert_eq!(deltas[0].index, 0);
        assert_eq!(stream.emitted_call_count(), 1);
        let parsed = PythonicParser.extract(text, &tools()).tool_calls.unwrap();
        assert_eq!(parsed.len(), 2);
    }

    #[test]
    fn streams_each_completed_qwen_call_and_waits_for_second_close() {
        let text = "<function=get_time><parameter=timezone>UTC</parameter></function><function=get_weather><parameter=city>Paris</parameter></function>";
        let mut stream = ArgumentStream::default();
        let mut deltas = Vec::new();
        for i in 1..=text.len() {
            if let Some(delta) = stream.update(&text[..i], &tools(), Some("qwen3_coder"), None) {
                deltas.push(delta);
            }
        }
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].index, 0);
        assert_eq!(deltas[1].index, 1);
        assert_eq!(stream.emitted_call_count(), 2);
        assert!(deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap().contains("UTC"));
    }

    #[test]
    fn qwen3_coder_parses_function_and_parameters() {
        let parser = Qwen3CoderParser;
        let out = parser.extract(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n</tool_call>",
            &tools(),
        );
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Berlin"})
        );
    }

    #[test]
    fn qwen3_coder_coerces_declared_parameter_types() {
        let tools = vec![
            serde_json::from_value::<ChatCompletionTool>(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "set_temp",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "value": {"type": "number"},
                            "enabled": {"type": "boolean"}
                        }
                    }
                }
            }))
            .unwrap(),
        ];
        let parser = Qwen3CoderParser;
        let out = parser.extract(
            "<function=set_temp>\n<parameter=value>\n21.5\n</parameter>\n<parameter=enabled>\ntrue\n</parameter>\n</function>",
            &tools,
        );
        let args: serde_json::Value =
            serde_json::from_str(&out.tool_calls.unwrap()[0].function.arguments).unwrap();
        assert_eq!(args["value"], serde_json::json!(21.5));
        assert_eq!(args["enabled"], serde_json::json!(true));
    }

    #[test]
    fn qwen3_coder_recovers_multiple_calls_and_unclosed_last_call() {
        let parser = Qwen3CoderParser;
        let text = "<tool_call><function=get_time><parameter=timezone>UTC</parameter></function>\n<function=get_weather><parameter=city>Paris</parameter>";
        let out = parser.extract(text, &tools());
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_time");
        assert_eq!(calls[1].function.name, "get_weather");
    }

    #[test]
    fn deepseek_v3_parses_fenced_json_args() {
        let parser = DeepseekV3Parser;
        let text = format!(
            "{}{}function{}get_weather\n```json\n{{\"city\": \"Cairo\"}}\n```{}{}",
            "<\u{ff5c}tool\u{2581}calls\u{2581}begin\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}call\u{2581}begin\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}sep\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}call\u{2581}end\u{ff5c}>",
            "<\u{ff5c}tool\u{2581}calls\u{2581}end\u{ff5c}>",
        );
        let out = parser.extract(&text, &tools());
        let calls = out.tool_calls.unwrap();
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Cairo"})
        );
    }

    #[test]
    fn deepseek_v3_without_tokens_is_content() {
        let parser = DeepseekV3Parser;
        let out = parser.extract("no tool tokens here", &tools());
        assert!(out.tool_calls.is_none());
    }

    #[test]
    fn parser_by_name_covers_all_documented_names() {
        for name in PARSER_NAMES {
            assert!(parser_by_name(name).is_some(), "missing parser for {name}");
        }
        assert!(parser_by_name("not-a-real-parser").is_none());
    }
}
