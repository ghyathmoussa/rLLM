use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind};
use rllm_core::request::ChatMessage;
use serde::Serialize;

#[derive(Serialize)]
struct TemplateMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct TemplateContext {
    messages: Vec<serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    tool_choice: Option<serde_json::Value>,
    parallel_tool_calls: bool,
    add_generation_prompt: bool,
    bos_token: String,
    eos_token: String,
    /// Extra keys (e.g. `enable_thinking`) are flattened directly into the
    /// top-level template context, matching how HF's `apply_chat_template`
    /// passes `**kwargs` straight into the Jinja globals rather than under
    /// a nested key.
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

/// The actual `bos_token`/`eos_token` text a chat template expects in its
/// context, e.g. for building a stop sequence or prefixing the first
/// message. Resolved from the tokenizer, not hardcoded, since every model
/// family uses different literal strings.
#[derive(Debug, Clone, Default)]
pub struct SpecialTokens {
    pub bos_token: String,
    pub eos_token: String,
}

fn raise_exception(message: String) -> std::result::Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// HF's `strftime_now(format)`: the current local time formatted with a
/// strftime-style format string, as some chat templates use to embed
/// "today's date" in the system prompt.
fn strftime_now(format: String) -> String {
    jiff::Zoned::now().strftime(&format).to_string()
}

fn build_environment(template: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", raise_exception);
    env.add_function("strftime_now", strftime_now);
    env.add_template_owned("chat", template.to_string()).context("invalid chat template")?;
    Ok(env)
}

pub fn render_chat_template(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> Result<String> {
    let tmpl_messages: Vec<TemplateMessage> = messages
        .iter()
        .map(|m| TemplateMessage { role: m.role.clone(), content: m.content.clone() })
        .collect();

    let messages = tmpl_messages
        .into_iter()
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()
        .context("serializing chat messages")?;
    render_chat_template_with_tools(template, messages, None, None, true, add_generation_prompt)
}

pub fn render_chat_template_with_tools(
    template: &str,
    messages: Vec<serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    tool_choice: Option<serde_json::Value>,
    parallel_tool_calls: bool,
    add_generation_prompt: bool,
) -> Result<String> {
    render_chat_template_with_kwargs(
        template,
        messages,
        tools,
        tool_choice,
        parallel_tool_calls,
        add_generation_prompt,
        None,
    )
}

/// Like [`render_chat_template_with_tools`], additionally accepting
/// arbitrary extra kwargs for the template (e.g. Qwen3's
/// `{"enable_thinking": false}`), the way HF's `apply_chat_template` does.
/// Uses empty `bos_token`/`eos_token`; callers that have a tokenizer should
/// use [`render_chat_template_with_special_tokens`] instead.
pub fn render_chat_template_with_kwargs(
    template: &str,
    messages: Vec<serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    tool_choice: Option<serde_json::Value>,
    parallel_tool_calls: bool,
    add_generation_prompt: bool,
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
) -> Result<String> {
    render_chat_template_with_special_tokens(
        template,
        messages,
        tools,
        tool_choice,
        parallel_tool_calls,
        add_generation_prompt,
        chat_template_kwargs,
        &SpecialTokens::default(),
    )
}

/// Like [`render_chat_template_with_kwargs`], additionally passing the
/// tokenizer's real `bos_token`/`eos_token` text into the template context
/// (HF's `apply_chat_template` always does this; templates that reference
/// `bos_token`/`eos_token` to build stop sequences or prefix the prompt
/// need the actual string, not a placeholder).
#[allow(clippy::too_many_arguments)]
pub fn render_chat_template_with_special_tokens(
    template: &str,
    messages: Vec<serde_json::Value>,
    tools: Option<Vec<serde_json::Value>>,
    tool_choice: Option<serde_json::Value>,
    parallel_tool_calls: bool,
    add_generation_prompt: bool,
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    special_tokens: &SpecialTokens,
) -> Result<String> {
    let env = build_environment(template)?;

    let ctx = TemplateContext {
        messages,
        tools,
        tool_choice,
        parallel_tool_calls,
        add_generation_prompt,
        bos_token: special_tokens.bos_token.clone(),
        eos_token: special_tokens.eos_token.clone(),
        extra: chat_template_kwargs.unwrap_or_default(),
    };

    let tmpl = env.get_template("chat")?;
    let rendered = tmpl.render(ctx).context("chat template rendering failed")?;

    Ok(rendered)
}

pub fn render_chat_template_fallback_with_tools(
    messages: &[serde_json::Value],
    tools: Option<&[serde_json::Value]>,
    add_generation_prompt: bool,
) -> Result<String> {
    let mut output = String::new();
    if let Some(tools) = tools {
        output.push_str("<|system|>\nYou have access to the following functions. ");
        output.push_str(
            "When a function is needed, respond with a JSON object containing its name and arguments.\n",
        );
        output.push_str(
            &serde_json::to_string_pretty(tools)
                .context("serializing tools for fallback prompt")?,
        );
        output.push('\n');
    }
    for message in messages {
        let role = message.get("role").and_then(serde_json::Value::as_str).unwrap_or("user");
        let content = message.get("content").and_then(serde_json::Value::as_str).unwrap_or("");
        output.push_str(&format!("<|{role}|>\n{content}\n"));
    }
    if add_generation_prompt {
        output.push_str("<|assistant|>\n");
    }
    Ok(output)
}

pub fn render_chat_template_fallback(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    let mut output = String::new();
    for msg in messages {
        output.push_str(&format!("<|{}|>\n{}\n", msg.role, msg.content));
    }
    if add_generation_prompt {
        output.push_str("<|assistant|>\n");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage { role: "system".into(), content: "You are a helpful assistant.".into() },
            ChatMessage { role: "user".into(), content: "Hello!".into() },
        ]
    }

    #[test]
    fn fallback_renders_messages() {
        let messages = make_messages();
        let result = render_chat_template_fallback(&messages, true);
        assert!(result.contains("system"));
        assert!(result.contains("You are a helpful assistant."));
        assert!(result.contains("user"));
        assert!(result.contains("Hello!"));
        assert!(result.contains("assistant"));
    }

    #[test]
    fn fallback_without_generation_prompt() {
        let messages = vec![ChatMessage { role: "user".into(), content: "Hello!".into() }];
        let result = render_chat_template_fallback(&messages, false);
        assert!(!result.contains("<|assistant|"));
    }

    #[test]
    fn llama_template_renders() {
        let template = concat!(
            "{% for message in messages %}",
            "{start_header}{{ message.role }}{end_header}\n\n",
            "{{ message.content }}{eot}",
            "{% endfor %}",
            "{% if add_generation_prompt %}",
            "{start_header}assistant{end_header}\n\n",
            "{% endif %}",
        )
        .replace("{start_header}", "<|start_header_id|>")
        .replace("{end_header}", "<|end_header_id|>")
        .replace("{eot}", "<|eot_id|>");

        let messages = make_messages();
        let result = render_chat_template(&template, &messages, true).unwrap();
        assert!(result.contains("<|start_header_id|>system<|end_header_id|>"));
        assert!(result.contains("You are a helpful assistant."));
        assert!(result.contains("<|start_header_id|>assistant<|end_header_id|>"));
    }

    #[test]
    fn chatml_template_renders() {
        let template = concat!(
            "{% for message in messages %}",
            "{im_start}{{ message.role }}\n{{ message.content }}{im_end}\n",
            "{% endfor %}",
            "{% if add_generation_prompt %}",
            "{im_start}assistant\n",
            "{% endif %}",
        )
        .replace("{im_start}", "<|im_start|>")
        .replace("{im_end}", "<|im_end|>");

        let messages = vec![ChatMessage { role: "user".into(), content: "What is 2+2?".into() }];
        let result = render_chat_template(&template, &messages, true).unwrap();
        assert!(result.contains("user"));
        assert!(result.contains("What is 2+2?"));
        assert!(result.contains("assistant"));
    }

    #[test]
    fn invalid_template_returns_error() {
        let messages = make_messages();
        let result = render_chat_template("{{ unclosed", &messages, false);
        assert!(result.is_err());
    }

    #[test]
    fn tool_context_is_available_to_chat_template() {
        let template = "{{ tools | tojson }}|{{ tool_choice }}|{{ parallel_tool_calls }}";
        let messages = vec![serde_json::json!({"role": "user", "content": "weather"})];
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        })];
        let rendered = render_chat_template_with_tools(
            template,
            messages,
            Some(tools),
            Some(serde_json::json!("required")),
            false,
            true,
        )
        .unwrap();
        assert!(rendered.contains("get_weather"));
        assert!(rendered.contains("required"));
        // Capitalized to match Python's `str(False)`, which is what a real
        // HF chat template renders under CPython's Jinja2 (and now under
        // minijinja 2.24+, after the `pycompat` upgrade).
        assert!(rendered.ends_with("False"));
    }

    #[test]
    fn raise_exception_aborts_rendering_with_message() {
        let messages = make_messages();
        let template = "{{ raise_exception('no system role allowed') }}";
        let err = render_chat_template(template, &messages, false).unwrap_err();
        assert!(format!("{err:#}").contains("no system role allowed"));
    }

    #[test]
    fn strftime_now_renders_formatted_date() {
        let messages = make_messages();
        let template = "{{ strftime_now('%Y') }}";
        let rendered = render_chat_template(template, &messages, false).unwrap();
        assert_eq!(rendered.len(), 4);
        assert!(rendered.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn pycompat_string_methods_are_available() {
        let messages = make_messages();
        let template = "{{ 'Hello World'.lower() }}";
        let rendered = render_chat_template(template, &messages, false).unwrap();
        assert_eq!(rendered, "hello world");
    }

    #[test]
    fn real_bos_and_eos_tokens_are_passed_to_template() {
        let template = "{{ bos_token }}|{{ eos_token }}";
        let rendered = render_chat_template_with_special_tokens(
            template,
            vec![serde_json::json!({"role": "user", "content": "hi"})],
            None,
            None,
            true,
            false,
            None,
            &SpecialTokens { bos_token: "<s>".into(), eos_token: "</s>".into() },
        )
        .unwrap();
        assert_eq!(rendered, "<s>|</s>");
    }
}
