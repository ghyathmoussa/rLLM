use std::path::Path;

use anyhow::{Context, Result};
use rllm_core::{config::ModelConfig, dtype::DType};
use rllm_quant::QuantSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct HfQuantizationConfigJson {
    bits: Option<usize>,
    group_size: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct HfConfigJson {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    max_position_embeddings: Option<usize>,
    rope_theta: Option<f64>,
    torch_dtype: Option<String>,
    /// Newer name of `torch_dtype`. Some checkpoints carry both.
    dtype: Option<serde_json::Value>,
    head_dim: Option<usize>,
    hidden_act: Option<String>,
    rms_norm_eps: Option<f64>,
    q_lora_rank: Option<usize>,
    kv_lora_rank: Option<usize>,
    qk_rope_head_dim: Option<usize>,
    qk_nope_head_dim: Option<usize>,
    v_head_dim: Option<usize>,
    n_routed_experts: Option<usize>,
    n_shared_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    quantization_config: Option<serde_json::Value>,
}

pub fn parse_hf_config(path: &Path) -> Result<ModelConfig> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading config from {}", path.display()))?;
    let hf: HfConfigJson = serde_json::from_str(&content)
        .with_context(|| format!("parsing config from {}", path.display()))?;

    let architecture = hf
        .architectures
        .as_ref()
        .and_then(|a| a.first())
        .cloned()
        .or_else(|| hf.model_type.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let architecture = normalize_architecture(&architecture);

    let hidden_size = hf.hidden_size.unwrap_or(4096);
    let num_attention_heads = hf.num_attention_heads.unwrap_or(32);
    let native_deepseek = matches!(
        architecture.as_str(),
        "DeepseekV2ForCausalLM" | "DeepseekV3ForCausalLM" | "DeepseekR1ForCausalLM"
    );
    let num_kv_heads = if native_deepseek {
        num_attention_heads
    } else {
        hf.num_key_value_heads.unwrap_or(num_attention_heads)
    };
    let head_dim = if native_deepseek {
        hf.qk_nope_head_dim.unwrap_or(0) + hf.qk_rope_head_dim.unwrap_or(0)
    } else {
        hf.head_dim.unwrap_or(hidden_size / num_attention_heads)
    };
    let intermediate_size = hf.intermediate_size.unwrap_or(hidden_size * 4);

    validate_config(&architecture, hidden_size, num_attention_heads, num_kv_heads, head_dim)?;

    let declared = hf.torch_dtype.as_deref().or(hf.dtype.as_ref().and_then(|v| v.as_str()));
    let dtype = match declared {
        Some("float16") | Some("fp16") => DType::F16,
        Some("bfloat16") | Some("bf16") => DType::BF16,
        Some("float32") | Some("fp32") => DType::F32,
        Some("float8_e4m3fn") => DType::FP8E4M3,
        Some("float8_e5m2") => DType::FP8E5M2,
        _ => DType::F16,
    };

    let quantization = hf
        .quantization_config
        .as_ref()
        .filter(|q_val| !q_val.is_null())
        .map(|q_val| parse_quantization_config(q_val, &architecture, path))
        .transpose()?
        .flatten();

    Ok(ModelConfig {
        model_id: path.parent().unwrap_or(Path::new(".")).to_string_lossy().to_string(),
        architecture,
        vocab_size: hf.vocab_size.unwrap_or(32000),
        hidden_size,
        intermediate_size,
        num_layers: hf.num_hidden_layers.unwrap_or(32),
        num_attention_heads,
        num_kv_heads,
        head_dim,
        max_model_len: hf.max_position_embeddings.unwrap_or(4096),
        rope_theta: hf.rope_theta.unwrap_or(10000.0) as f32,
        rope_scaling: None,
        dtype,
        quantization,
        tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
    })
}

fn parse_quantization_config(
    value: &serde_json::Value,
    architecture: &str,
    config_path: &Path,
) -> Result<Option<rllm_core::config::QuantizationConfig>> {
    let object = value.as_object().ok_or_else(|| {
        anyhow::anyhow!("quantization_config in {} must be an object", config_path.display())
    })?;
    let method = object
        .get("quant_method")
        .and_then(serde_json::Value::as_str)
        .map(|method| method.to_ascii_lowercase());

    let method = method.as_deref();
    let native_deepseek_fp8 = method == Some("fp8")
        && matches!(architecture, "DeepseekV3ForCausalLM" | "DeepseekR1ForCausalLM");
    if let Some(scheme) = object.get("activation_scheme").and_then(serde_json::Value::as_str)
        && !scheme.eq_ignore_ascii_case("static")
        && !native_deepseek_fp8
    {
        anyhow::bail!(
            "unsupported activation_scheme {scheme:?} in quantization_config {}; only static scales are supported",
            config_path.display()
        );
    }

    if object.contains_key("weight_block_size") && !native_deepseek_fp8 {
        anyhow::bail!(
            "unsupported FP8 block weight scales in {}; only the native DeepSeek FP8 path accepts block scales",
            config_path.display()
        );
    }

    let config = match method {
        Some("gptq") | Some("awq") => {
            if let Some(format) =
                object.get("checkpoint_format").and_then(serde_json::Value::as_str)
                && !format.eq_ignore_ascii_case("gptq")
            {
                anyhow::bail!(
                    "unsupported GPTQ checkpoint_format {format:?} in {}; only classic GPTQ is supported",
                    config_path.display()
                );
            }
            if method == Some("awq") {
                if let Some(version) = object.get("version").and_then(serde_json::Value::as_str)
                    && !version.eq_ignore_ascii_case("gemm")
                {
                    anyhow::bail!(
                        "unsupported AWQ version {version:?} in {}; only AWQ GEMM is supported",
                        config_path.display()
                    );
                }
                if object.get("zero_point").and_then(serde_json::Value::as_bool) == Some(false) {
                    anyhow::bail!(
                        "unsupported AWQ zero_point=false in {}; AWQ GEMM requires zero points",
                        config_path.display()
                    );
                }
            }
            let parsed: HfQuantizationConfigJson = serde_json::from_value(value.clone())
                .with_context(|| {
                    format!("parsing quantization_config in {}", config_path.display())
                })?;
            let kind = if method == Some("gptq") {
                rllm_core::config::QuantizationKind::GPTQ
            } else {
                rllm_core::config::QuantizationKind::AWQ
            };
            Some(rllm_core::config::QuantizationConfig {
                kind,
                group_size: parsed.group_size,
                bits: parsed.bits,
            })
        }
        Some("fp8") => {
            let format = object
                .get("fmt")
                .or_else(|| object.get("format"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("e4m3");
            if !matches!(format.to_ascii_lowercase().as_str(), "e4m3" | "e4m3fn") {
                anyhow::bail!(
                    "unsupported FP8 weight format {format:?} in {}; only E4M3 is supported",
                    config_path.display()
                );
            }
            Some(rllm_core::config::QuantizationConfig {
                kind: rllm_core::config::QuantizationKind::FP8,
                group_size: None,
                bits: Some(8),
            })
        }
        Some("modelopt") | Some("torchao") => {
            anyhow::bail!(
                "{} quantization is not supported by rLLM weight loaders (model config {})",
                method.unwrap_or("unknown"),
                config_path.display()
            )
        }
        Some("compressed-tensors") | None => {
            let schema = QuantSchema::parse_hf_value(value).with_context(|| {
                format!("validating quantization_config in {}", config_path.display())
            })?;
            if schema.is_compressed_tensors_int8() {
                if let Some(strategy) = schema.unsupported_int8_strategy() {
                    anyhow::bail!(
                        "unsupported compressed-tensors INT8 strategy {strategy:?} in {}",
                        config_path.display()
                    );
                }
                schema.to_core_config().ok_or_else(|| {
                    anyhow::anyhow!(
                        "compressed-tensors config in {} is not a supported weight-only INT8 layout",
                        config_path.display()
                    )
                })
                .map(Some)?
            } else {
                anyhow::bail!(
                    "unsupported quantization config in {}: expected GPTQ, AWQ, FP8 E4M3, or compressed-tensors INT8",
                    config_path.display()
                )
            }
        }
        Some(other) => {
            anyhow::bail!(
                "unsupported quantization method {other:?} in model config {}",
                config_path.display()
            )
        }
    };

    if let Some(ref config) = config {
        config.validate().map_err(|error| {
            anyhow::anyhow!(
                "invalid {} quantization in {}: {error}",
                config.kind,
                config_path.display()
            )
        })?;
        // Model-family packed dispatch validates the actual tensor layout when
        // weights are loaded. Keep config parsing format-strict without
        // duplicating that loader support matrix here.
    }
    Ok(config)
}

fn validate_config(
    architecture: &str,
    hidden_size: usize,
    num_attention_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    if hidden_size == 0 {
        anyhow::bail!("hidden_size must be > 0");
    }
    if num_attention_heads == 0 {
        anyhow::bail!("num_attention_heads must be > 0");
    }
    if num_kv_heads == 0 || num_kv_heads > num_attention_heads {
        anyhow::bail!(
            "num_kv_heads must be > 0 and <= num_attention_heads ({num_attention_heads}), got {num_kv_heads}"
        );
    }
    let independent_head_dim = matches!(
        architecture,
        "DeepseekV2ForCausalLM"
            | "DeepseekV3ForCausalLM"
            | "DeepseekR1ForCausalLM"
            | "Qwen3ForCausalLM"
            | "Qwen3MoeForCausalLM"
    );
    if !independent_head_dim && hidden_size % num_attention_heads != 0 {
        anyhow::bail!(
            "hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        );
    }
    if num_attention_heads % num_kv_heads != 0 {
        anyhow::bail!(
            "num_attention_heads ({num_attention_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        );
    }
    if !independent_head_dim && head_dim != hidden_size / num_attention_heads {
        anyhow::bail!(
            "head_dim ({head_dim}) doesn't match hidden_size / num_attention_heads ({})",
            hidden_size / num_attention_heads
        );
    }
    match architecture {
        "LlamaForCausalLM"
        | "MistralForCausalLM"
        | "DeepseekForCausalLM"
        | "DeepseekV2ForCausalLM"
        | "DeepseekV3ForCausalLM"
        | "DeepseekR1ForCausalLM"
        | "Qwen2ForCausalLM"
        | "Qwen2MoeForCausalLM"
        | "Qwen3ForCausalLM"
        | "Qwen3MoeForCausalLM" => Ok(()),
        _ => {
            tracing::warn!(
                "unsupported architecture '{architecture}', attempting Llama-compatible loading"
            );
            Ok(())
        }
    }
}

fn normalize_architecture(architecture: &str) -> String {
    match architecture {
        "llama" | "LlamaModel" | "LLaMAForCausalLM" => "LlamaForCausalLM".to_string(),
        "mistral" | "MistralModel" => "MistralForCausalLM".to_string(),
        "deepseek" | "deepseek_llm" | "DeepSeekForCausalLM" => "DeepseekForCausalLM".to_string(),
        "deepseek_v2" | "DeepSeekV2ForCausalLM" => "DeepseekV2ForCausalLM".to_string(),
        "deepseek_v3" | "DeepSeekV3ForCausalLM" => "DeepseekV3ForCausalLM".to_string(),
        "deepseek_r1" | "DeepSeekR1ForCausalLM" | "DeepseekR1ForCausalLM" => {
            "DeepseekR1ForCausalLM".to_string()
        }
        "qwen2" => "Qwen2ForCausalLM".to_string(),
        "qwen2_moe" => "Qwen2MoeForCausalLM".to_string(),
        "qwen3" => "Qwen3ForCausalLM".to_string(),
        "qwen3_moe" => "Qwen3MoeForCausalLM".to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::NamedTempFile;

    use super::*;

    fn write_config_json(json: &str) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f
    }

    #[test]
    fn parse_llama_config() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": 32000,
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "max_position_embeddings": 4096,
                "rope_theta": 10000.0,
                "torch_dtype": "float16"
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "LlamaForCausalLM");
        assert_eq!(config.vocab_size, 32000);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.num_layers, 32);
    }

    #[test]
    fn parse_gqa_config() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "vocab_size": 128256,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "max_position_embeddings": 131072,
                "rope_theta": 500000.0,
                "torch_dtype": "bfloat16"
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.num_kv_heads, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.dtype, DType::BF16);
    }

    #[test]
    fn rejects_zero_hidden_size() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 0,
                "num_attention_heads": 32
            }"#,
        );
        assert!(parse_hf_config(f.path()).is_err());
    }

    #[test]
    fn rejects_misaligned_kv_heads() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 7
            }"#,
        );
        assert!(parse_hf_config(f.path()).is_err());
    }

    #[test]
    fn accepts_mistral_as_compatible() {
        let f = write_config_json(
            r#"{
                "architectures": ["MistralForCausalLM"],
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "MistralForCausalLM");
    }

    #[test]
    fn normalizes_llama_model_type() {
        let f = write_config_json(
            r#"{
                "model_type": "llama",
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "LlamaForCausalLM");
    }

    #[test]
    fn accepts_dense_deepseek_as_llama_compatible() {
        let f = write_config_json(
            r#"{
                "architectures": ["DeepseekForCausalLM"],
                "vocab_size": 102400,
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 30,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "max_position_embeddings": 4096,
                "rope_theta": 10000.0,
                "torch_dtype": "bfloat16"
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "DeepseekForCausalLM");
        assert_eq!(config.vocab_size, 102400);
        assert_eq!(config.num_layers, 30);
        assert_eq!(config.dtype, DType::BF16);
    }

    #[test]
    fn accepts_native_deepseek_v2_mla_moe_config() {
        let f = write_config_json(
            r#"{
                "architectures": ["DeepseekV2ForCausalLM"],
                "model_type": "deepseek_v2",
                "vocab_size": 102400,
                "hidden_size": 2048,
                "intermediate_size": 10944,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 64,
                "n_shared_experts": 2,
                "num_experts_per_tok": 6,
                "max_position_embeddings": 163840
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "DeepseekV2ForCausalLM");
        assert_eq!(config.num_kv_heads, 16);
        assert_eq!(config.head_dim, 192);
    }

    #[test]
    fn normalizes_deepseek_r1_alias() {
        assert_eq!(normalize_architecture("deepseek_r1"), "DeepseekR1ForCausalLM");
        assert_eq!(normalize_architecture("DeepSeekR1ForCausalLM"), "DeepseekR1ForCausalLM");
    }

    #[test]
    fn parses_qwen2_model_type_alias() {
        let f = write_config_json(
            r#"{
                "model_type": "qwen2", "vocab_size": 151936,
                "hidden_size": 896, "intermediate_size": 4864,
                "num_hidden_layers": 24, "num_attention_heads": 14,
                "num_key_value_heads": 2, "max_position_embeddings": 32768,
                "rope_theta": 1000000.0, "torch_dtype": "bfloat16"
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "Qwen2ForCausalLM");
        assert_eq!(config.num_kv_heads, 2);
    }

    #[test]
    fn parses_qwen3_explicit_head_dimension() {
        let f = write_config_json(
            r#"{
                "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                "vocab_size": 151936, "hidden_size": 2048,
                "intermediate_size": 6144, "num_hidden_layers": 28,
                "num_attention_heads": 16, "num_key_value_heads": 8,
                "head_dim": 128, "max_position_embeddings": 40960,
                "rope_theta": 1000000.0, "torch_dtype": "bfloat16"
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.architecture, "Qwen3ForCausalLM");
        assert_eq!(config.head_dim, 128);
    }

    #[test]
    fn parses_int8_quantization_config() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "int-quantized",
                    "config_groups": {
                        "group_0": {
                            "weights": {
                                "num_bits": 8,
                                "strategy": "channel",
                                "symmetric": true
                            }
                        }
                    }
                }
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        let quant = config.quantization.unwrap();
        assert_eq!(quant.kind, rllm_core::config::QuantizationKind::Int8);
        assert_eq!(quant.bits, Some(8));
    }

    #[test]
    fn accepts_packed_quantization_for_qwen_dispatch() {
        let f = write_config_json(
            r#"{
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "quantization_config": {
                    "quant_method": "gptq", "bits": 4, "group_size": 128
                }
            }"#,
        );
        let config = parse_hf_config(f.path()).unwrap();
        assert_eq!(config.quantization.unwrap().kind, rllm_core::config::QuantizationKind::GPTQ);
    }

    #[test]
    fn rejects_non_four_bit_packed_quantization() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096, "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "quantization_config": {
                    "quant_method": "gptq", "bits": 8, "group_size": 128
                }
            }"#,
        );
        let error = parse_hf_config(f.path()).unwrap_err().to_string();
        assert!(error.contains("only 4 bits"), "{error}");
    }

    #[test]
    fn rejects_unsupported_gptq_v2_and_awq_layout_variants() {
        let gptq_v2 = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"], "hidden_size": 4096,
                "num_attention_heads": 32, "num_key_value_heads": 8,
                "quantization_config": {"quant_method": "gptq", "bits": 4,
                    "group_size": 128, "checkpoint_format": "gptq_v2"}
            }"#,
        );
        assert!(
            parse_hf_config(gptq_v2.path()).unwrap_err().to_string().contains("checkpoint_format")
        );

        for (version, zero_point) in [("GEMV", true), ("Marlin", true), ("GEMM", false)] {
            let awq = write_config_json(&format!(
                r#"{{
                    "architectures": ["LlamaForCausalLM"], "hidden_size": 4096,
                    "num_attention_heads": 32, "num_key_value_heads": 8,
                    "quantization_config": {{"quant_method": "awq", "bits": 4,
                        "group_size": 128, "version": "{version}", "zero_point": {zero_point}}}
                }}"#
            ));
            let error = parse_hf_config(awq.path()).unwrap_err().to_string();
            assert!(error.contains("AWQ"));
        }
    }

    #[test]
    fn allows_native_deepseek_dynamic_block_fp8_config() {
        let f = write_config_json(
            r#"{
                "architectures": ["DeepseekV3ForCausalLM"], "hidden_size": 2048,
                "num_attention_heads": 16, "num_key_value_heads": 16,
                "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                    "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
            }"#,
        );
        assert_eq!(
            parse_hf_config(f.path()).unwrap().quantization.unwrap().kind,
            rllm_core::config::QuantizationKind::FP8
        );
    }

    #[test]
    fn rejects_mixed_compressed_tensor_groups() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "quantization_config": {
                    "quant_method": "compressed-tensors", "format": "int-quantized",
                    "config_groups": {
                        "a": {"weights": {"num_bits": 8, "strategy": "channel"}},
                        "b": {"weights": {"num_bits": 4, "strategy": "channel"}}
                    }
                }
            }"#,
        );
        assert!(parse_hf_config(f.path()).is_err());
    }

    #[test]
    fn parses_fp8_e4m3_and_rejects_other_formats() {
        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096, "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}
            }"#,
        );
        assert_eq!(
            parse_hf_config(f.path()).unwrap().quantization.unwrap().kind,
            rllm_core::config::QuantizationKind::FP8
        );

        let f = write_config_json(
            r#"{
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 4096, "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}
            }"#,
        );
        assert!(parse_hf_config(f.path()).is_err());
    }
}
