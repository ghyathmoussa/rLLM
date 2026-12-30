use std::path::PathBuf;

use clap::Parser;

#[derive(Parser, Debug, Clone)]
#[command(name = "rllm", version, about = "rLLM: Rust LLM inference engine")]
pub enum Cli {
    /// Serve a model via OpenAI-compatible HTTP API
    Serve(ServeArgs),
}

#[derive(Parser, Debug, Clone)]
pub struct ServeArgs {
    /// Serve PEFT adapters with mixed-adapter paged batching.
    #[arg(long)]
    pub enable_lora: bool,
    /// Startup adapter names and directories, each supplied as name=path.
    #[arg(long, requires = "enable_lora", num_args = 1..)]
    pub lora_modules: Vec<String>,
    /// Maximum distinct adapter names in the running batch.
    #[arg(long, default_value_t = 1)]
    pub max_loras: usize,
    /// Maximum accepted PEFT adapter rank.
    #[arg(long, default_value_t = 64)]
    pub max_lora_rank: usize,
    /// Maximum PEFT adapter weights cached in CPU memory.
    #[arg(long, default_value_t = 8)]
    pub max_cpu_loras: usize,

    /// Hugging Face model ID or local path
    pub model: String,

    /// Hugging Face tokenizer ID or local path (defaults to model ID/path)
    #[arg(long)]
    pub tokenizer: Option<String>,

    /// Host to bind to
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,

    /// Port to bind to
    #[arg(long, default_value_t = 8000)]
    pub port: u16,

    /// Data type for model weights
    #[arg(long, default_value = "auto")]
    pub dtype: String,

    /// Maximum model context length
    #[arg(long)]
    pub max_model_len: Option<usize>,

    /// Maximum number of concurrent sequences
    #[arg(long, default_value_t = 256)]
    pub max_num_seqs: usize,

    /// Maximum number of batched tokens per step
    #[arg(long, default_value_t = 4096)]
    pub max_num_batched_tokens: usize,

    /// GPU memory utilization target (0.01 - 1.0)
    #[arg(long, default_value_t = 0.9, value_parser = parse_gpu_utilization)]
    pub gpu_memory_utilization: f32,

    /// Enable prefix caching
    #[arg(long, default_value_t = false)]
    pub enable_prefix_caching: bool,

    /// API key for authenticated endpoints (reads RLLM_API_KEY env var)
    #[arg(long, env = "RLLM_API_KEY")]
    pub api_key: Option<String>,

    /// CORS allowed origins (comma-separated, * for all)
    #[arg(long, default_value = "*")]
    pub cors_allowed_origins: String,

    /// Enable debug endpoints (e.g., /debug/model)
    #[arg(long, default_value_t = false)]
    pub enable_debug_endpoints: bool,

    /// Maximum messages allowed in chat completion request
    #[arg(long, default_value_t = 256)]
    pub max_input_messages: usize,

    /// Maximum characters allowed in input body
    #[arg(long, default_value_t = 1_000_000)]
    pub max_input_chars: usize,

    /// Maximum concurrent inference requests
    #[arg(long, default_value_t = 64)]
    pub max_concurrent_requests: usize,

    /// Request timeout in seconds
    #[arg(long, default_value_t = 120)]
    pub request_timeout_secs: u64,

    /// Log level
    #[arg(long, default_value = "info")]
    pub log_level: String,

    /// Quantization format (auto, none, fp8-e4m3, gptq, awq, mxfp8, mxfp4, nvfp4, int8, gguf, compressed-tensors). INT4, ModelOpt/TorchAO, and activation-quantized layouts are rejected.
    #[arg(long, default_value = "auto")]
    pub quantization: String,

    /// Quantization bit width (e.g. 4 or 8)
    #[arg(long)]
    pub quant_bits: Option<usize>,

    /// Quantization group size (e.g. 32 or 128)
    #[arg(long)]
    pub quant_group_size: Option<usize>,

    /// KV Cache data type (auto, f16, bf16, fp8_e4m3, fp8_e5m2, int8). int8
    /// requires --int8-calibration-tokens and is never selected by auto.
    #[arg(long, default_value = "auto")]
    pub kv_cache_dtype: String,

    /// JSON file containing a non-empty array of token IDs for INT8 KV-cache
    /// calibration. IDs must be within the model vocabulary and context.
    #[arg(long)]
    pub int8_calibration_tokens: Option<PathBuf>,

    /// Enable gRPC inference API alongside HTTP
    #[arg(long, default_value_t = false)]
    pub enable_grpc: bool,

    /// gRPC host to bind to (defaults to --host)
    #[arg(long)]
    pub grpc_host: Option<String>,

    /// gRPC port to bind to
    #[arg(long, default_value_t = 50051)]
    pub grpc_port: u16,

    /// Structured outputs backend: auto, xgrammar, or guidance. `auto` uses
    /// XGrammar when built in, Guidance for Lark grammars, and falls back to
    /// Guidance for constraints XGrammar cannot compile.
    #[arg(long, default_value = "auto")]
    pub structured_outputs_backend: rllm_core::request::StructuredOutputBackend,

    /// Reasoning parser that extracts a `reasoning_content` field from model
    /// output. One of: deepseek_r1, qwen3, qwq (all `<think>...</think>`),
    /// mistral ([THINK] tags), granite (plain-text markers). Omit to disable reasoning extraction.
    #[arg(long)]
    pub reasoning_parser: Option<String>,

    /// Model-family tool-call parser. One of: hermes, mistral, llama3_json,
    /// llama3_function, pythonic, qwen3_coder, deepseek_v3. Omit to use the original
    /// multi-format heuristic (tries `<tool_call>`, `<|python_tag|>`, then
    /// bare JSON).
    #[arg(long)]
    pub tool_call_parser: Option<String>,

    /// Require `tool_choice: "required"` or a named tool choice to be
    /// enforced via structured-output constrained decoding (requires the
    /// structured-outputs or guidance build feature). Without this flag,
    /// `required`/named tool_choice relies on the model's own instruction
    /// following.
    #[arg(long, default_value_t = false)]
    pub enable_auto_tool_choice: bool,

    /// Enable N-gram speculative decoding for eligible greedy requests.
    /// Stochastic, multi-choice (`n > 1`), and structured-output requests
    /// safely fall back to standard decoding.
    #[arg(long, default_value_t = false)]
    pub enable_speculative_ngram: bool,

    /// Number of speculative draft tokens to propose per step when N-gram
    /// speculative decoding is enabled.
    #[arg(long, default_value_t = 3)]
    pub num_speculative_tokens: usize,

    /// Minimum n-gram length for N-gram speculative decoding.
    #[arg(long, default_value_t = 2)]
    pub speculative_ngram_min: usize,

    /// Maximum n-gram length for N-gram speculative decoding.
    #[arg(long, default_value_t = 4)]
    pub speculative_ngram_max: usize,
}

impl ServeArgs {
    /// Validate N-gram speculative decoding CLI options and return the
    /// server-wide default configuration when `--enable-speculative-ngram`
    /// is enabled.
    pub fn speculative_decoding_config(
        &self,
    ) -> Result<Option<rllm_core::request::SpeculativeDecodingConfig>, String> {
        if self.num_speculative_tokens == 0 {
            return Err("--num-speculative-tokens must be >= 1".to_string());
        }
        if self.speculative_ngram_min == 0 {
            return Err("--speculative-ngram-min must be >= 1".to_string());
        }
        if self.speculative_ngram_max == 0 {
            return Err("--speculative-ngram-max must be >= 1".to_string());
        }
        if self.speculative_ngram_max < self.speculative_ngram_min {
            return Err(format!(
                "--speculative-ngram-max ({}) must be >= --speculative-ngram-min ({})",
                self.speculative_ngram_max, self.speculative_ngram_min
            ));
        }
        if !self.enable_speculative_ngram {
            return Ok(None);
        }
        let config = rllm_core::request::SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: self.num_speculative_tokens,
            min_ngram: self.speculative_ngram_min,
            max_ngram: self.speculative_ngram_max,
        };
        config.validate().map_err(|err| err.to_string())?;
        Ok(Some(config))
    }
}

fn parse_gpu_utilization(s: &str) -> Result<f32, String> {
    let val: f32 = s.parse().map_err(|_| format!("invalid float: {s}"))?;
    if !(0.01..=1.0).contains(&val) {
        return Err(format!("gpu_memory_utilization must be in range 0.01..=1.0, got {val}"));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_serve(args: &[&str]) -> ServeArgs {
        let Cli::Serve(serve) = Cli::try_parse_from(args).expect("CLI arguments should parse");
        serve
    }

    #[test]
    fn speculative_ngram_defaults_off_with_valid_bounds() {
        let args = parse_serve(&["rllm", "serve", "test-model"]);
        assert!(!args.enable_speculative_ngram);
        assert_eq!(args.num_speculative_tokens, 3);
        assert_eq!(args.speculative_ngram_min, 2);
        assert_eq!(args.speculative_ngram_max, 4);
        assert_eq!(args.speculative_decoding_config().unwrap(), None);
    }

    #[test]
    fn speculative_ngram_flag_parses_custom_values() {
        let args = parse_serve(&[
            "rllm",
            "serve",
            "test-model",
            "--enable-speculative-ngram",
            "--num-speculative-tokens",
            "5",
            "--speculative-ngram-min",
            "3",
            "--speculative-ngram-max",
            "6",
        ]);
        assert!(args.enable_speculative_ngram);
        let cfg = args.speculative_decoding_config().unwrap().expect("expected config");
        assert!(cfg.enabled);
        assert_eq!(cfg.proposer, "ngram");
        assert_eq!(cfg.num_speculative_tokens, 5);
        assert_eq!(cfg.min_ngram, 3);
        assert_eq!(cfg.max_ngram, 6);
    }

    #[test]
    fn speculative_ngram_rejects_zero_or_unordered_values() {
        let zero_drafts = parse_serve(&[
            "rllm",
            "serve",
            "test-model",
            "--enable-speculative-ngram",
            "--num-speculative-tokens",
            "0",
        ]);
        assert!(
            zero_drafts
                .speculative_decoding_config()
                .unwrap_err()
                .contains("--num-speculative-tokens")
        );

        let zero_min = parse_serve(&[
            "rllm",
            "serve",
            "test-model",
            "--enable-speculative-ngram",
            "--speculative-ngram-min",
            "0",
        ]);
        assert!(
            zero_min.speculative_decoding_config().unwrap_err().contains("--speculative-ngram-min")
        );

        let zero_max = parse_serve(&[
            "rllm",
            "serve",
            "test-model",
            "--enable-speculative-ngram",
            "--speculative-ngram-max",
            "0",
        ]);
        assert!(
            zero_max.speculative_decoding_config().unwrap_err().contains("--speculative-ngram-max")
        );

        let inverted = parse_serve(&[
            "rllm",
            "serve",
            "test-model",
            "--enable-speculative-ngram",
            "--speculative-ngram-min",
            "5",
            "--speculative-ngram-max",
            "3",
        ]);
        let err = inverted.speculative_decoding_config().unwrap_err();
        assert!(err.contains("--speculative-ngram-max"));
        assert!(err.contains("--speculative-ngram-min"));
    }
}
