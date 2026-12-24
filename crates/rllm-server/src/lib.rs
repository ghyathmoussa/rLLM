pub mod anthropic;
pub mod auth;
pub mod cli;
pub mod grpc;
pub mod openai;
pub mod reasoning;
pub mod server;
pub mod tool_parser;

pub use cli::Cli;

/// Server-wide `--tool-call-parser` name, set once at startup. `None` means
/// the default multi-format heuristic (`openai::parse_chat_output`).
static TOOL_CALL_PARSER_NAME: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

pub fn set_tool_call_parser_name(name: Option<String>) {
    let _ = TOOL_CALL_PARSER_NAME.set(name);
}

pub fn tool_call_parser_name() -> Option<&'static str> {
    TOOL_CALL_PARSER_NAME.get().and_then(|name| name.as_deref())
}
