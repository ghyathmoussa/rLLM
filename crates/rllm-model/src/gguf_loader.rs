use std::{borrow::Cow, collections::HashMap, path::Path, sync::Arc};

use anyhow::{Context, Result};
use candle_core::{
    Device, Shape,
    quantized::{
        GgmlDType, QStorage, QTensor,
        gguf_file::{Content, Value},
    },
};
use rllm_core::config::{ModelConfig, QuantizationConfig, QuantizationKind, TokenizerMode};

use crate::{deepseek_gguf, loader::WeightMap};

fn get_metadata_string(metadata: &HashMap<String, Value>, key: &str) -> Option<String> {
    metadata.get(key).and_then(|v| v.to_string().ok().map(|s| s.to_string()))
}

fn get_metadata_val_as_u64(metadata: &HashMap<String, Value>, key: &str) -> Option<u64> {
    metadata.get(key).and_then(|v| v.to_u64().ok())
}

fn get_metadata_f32(metadata: &HashMap<String, Value>, key: &str) -> Option<f32> {
    metadata.get(key).and_then(|v| v.to_f32().ok())
}

pub fn parse_gguf_config(path: &Path) -> Result<ModelConfig> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("opening GGUF file {}", path.display()))?;
    let content =
        Content::read(&mut file).map_err(|e| anyhow::anyhow!("reading GGUF content: {e}"))?;

    let arch = get_metadata_string(&content.metadata, "general.architecture")
        .unwrap_or_else(|| "llama".to_string());

    let num_layers = get_metadata_val_as_u64(&content.metadata, &format!("{arch}.block_count"))
        .unwrap_or(32) as usize;
    let hidden_size =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.embedding_length"))
            .unwrap_or(4096) as usize;
    let num_attention_heads =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.attention.head_count"))
            .unwrap_or(32) as usize;
    let num_kv_heads =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_attention_heads as u64) as usize;
    let intermediate_size =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.feed_forward_length"))
            .unwrap_or((hidden_size * 4) as u64) as usize;
    let max_model_len =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.context_length"))
            .unwrap_or(4096) as usize;
    let rope_theta =
        get_metadata_f32(&content.metadata, &format!("{arch}.rope.freq_base")).unwrap_or(10000.0);

    if num_attention_heads == 0 {
        anyhow::bail!("GGUF attention head count must be greater than zero");
    }
    let mut num_kv_heads = num_kv_heads;
    let mut head_dim =
        get_metadata_val_as_u64(&content.metadata, &format!("{arch}.attention.key_length"))
            .map(|value| value as usize)
            .unwrap_or(hidden_size / num_attention_heads);

    let architecture = match arch.as_str() {
        "llama" => "LlamaForCausalLM".to_string(),
        "mistral" => "MistralForCausalLM".to_string(),
        "qwen2" => "Qwen2ForCausalLM".to_string(),
        "qwen3" => "Qwen3ForCausalLM".to_string(),
        "qwen2moe" => "Qwen2MoeForCausalLM".to_string(),
        "qwen3moe" => "Qwen3MoeForCausalLM".to_string(),
        deepseek_gguf::ARCHITECTURE => {
            // MLA caches expanded per-head keys, so it has no grouped KV heads.
            let (architecture, mla_head_dim) = deepseek_gguf::core_architecture(&content.metadata)?;
            head_dim = mla_head_dim;
            num_kv_heads = num_attention_heads;
            architecture
        }
        other => anyhow::bail!("unsupported GGUF architecture '{other}'"),
    };

    let vocab_size =
        if let Some(Value::Array(tokens)) = content.metadata.get("tokenizer.ggml.tokens") {
            tokens.len()
        } else {
            32000
        };

    Ok(ModelConfig {
        model_id: path.to_string_lossy().to_string(),
        architecture,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_attention_heads,
        num_kv_heads,
        head_dim,
        max_model_len,
        rope_theta,
        rope_scaling: None,
        dtype: rllm_core::dtype::DType::F16,
        quantization: Some(QuantizationConfig {
            kind: QuantizationKind::Gguf,
            group_size: None,
            bits: None,
        }),
        tokenizer_mode: TokenizerMode::Auto,
    })
}

pub fn map_gguf_name_to_hf(gguf_name: &str) -> String {
    if gguf_name == "token_embd.weight" {
        return "model.embed_tokens.weight".to_string();
    }
    if gguf_name == "output.weight" {
        return "lm_head.weight".to_string();
    }
    if gguf_name == "output_norm.weight" {
        return "model.norm.weight".to_string();
    }

    if gguf_name.starts_with("blk.") {
        let parts: Vec<&str> = gguf_name.split('.').collect();
        if parts.len() >= 3 {
            let layer_idx = parts[1];
            let suffix = parts[2..].join(".");
            let hf_suffix = match suffix.as_str() {
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_q.bias" => "self_attn.q_proj.bias",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_k.bias" => "self_attn.k_proj.bias",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_v.bias" => "self_attn.v_proj.bias",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_output.bias" => "self_attn.o_proj.bias",
                "attn_q_norm.weight" => "self_attn.q_norm.weight",
                "attn_k_norm.weight" => "self_attn.k_norm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                "ffn_gate_inp.weight" => "mlp.gate.weight",
                "ffn_gate_exps.weight" => "mlp.experts.gate_proj.weight",
                "ffn_up_exps.weight" => "mlp.experts.up_proj.weight",
                "ffn_down_exps.weight" => "mlp.experts.down_proj.weight",
                "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
                "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
                "ffn_up_shexp.weight" => "mlp.shared_expert.up_proj.weight",
                "ffn_down_shexp.weight" => "mlp.shared_expert.down_proj.weight",
                "attn_q_a.weight" => "self_attn.q_a_proj.weight",
                "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
                "attn_q_b.weight" => "self_attn.q_b_proj.weight",
                "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
                "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
                "attn_kv_b.weight" => "self_attn.kv_b_proj.weight",
                "attn_k_b.weight" => "self_attn.k_b_proj.weight",
                "attn_v_b.weight" => "self_attn.v_b_proj.weight",
                "exp_probs_b.bias" | "exp_probs_b" => "mlp.gate.e_score_correction_bias",
                "attn_norm.weight" => "input_layernorm.weight",
                "ffn_norm.weight" => "post_attention_layernorm.weight",
                other => other,
            };
            return format!("model.layers.{layer_idx}.{hf_suffix}");
        }
    }

    gguf_name.to_string()
}

/// Tensors that stay quantized and run through a GGUF linear layer. DeepSeek's
/// split `k_b_proj`/`v_b_proj` tensors are merged into one dense matrix instead.
fn is_quantized_linear_name(hf_name: &str) -> bool {
    if hf_name.ends_with(".k_b_proj.weight") || hf_name.ends_with(".v_b_proj.weight") {
        return false;
    }
    hf_name.ends_with("_proj.weight")
        || hf_name.ends_with(".kv_a_proj_with_mqa.weight")
        || hf_name == "lm_head.weight"
}

/// Elements Candle's batched CUDA kernels may read past the end of a matrix.
const CUDA_MATRIX_PADDING: usize = 512;

/// Build a quantized matrix on `device` from raw GGUF blocks.
///
/// Candle's CUDA matmul kernels read past the last row when the row width is
/// not a multiple of their stride. Candle reserves that padding but leaves it
/// uninitialized, which yields NaN or run-to-run differences, so zeroed blocks
/// are uploaded as part of the data.
pub(crate) fn quantized_matrix(
    data: &[u8],
    dtype: GgmlDType,
    shape: impl Into<Shape>,
    device: &Device,
) -> candle_core::Result<QTensor> {
    let storage = if device.is_cuda() {
        let mut padded = data.to_vec();
        let padding_blocks = CUDA_MATRIX_PADDING.div_ceil(dtype.block_size());
        padded.resize(data.len() + padding_blocks * dtype.type_size(), 0);
        // Candle frees an owned buffer before reading it, so pass a borrow.
        QStorage::from_data(Cow::Borrowed(&padded), device, dtype)?
    } else {
        QStorage::from_data(Cow::Borrowed(data), device, dtype)?
    };
    QTensor::new(storage, shape)
}

pub fn load_gguf_weights(path: &Path, device: &Device) -> Result<WeightMap> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("opening GGUF file {}", path.display()))?;
    let content =
        Content::read(&mut file).map_err(|e| anyhow::anyhow!("reading GGUF content: {e}"))?;

    let is_deepseek = get_metadata_string(&content.metadata, "general.architecture").as_deref()
        == Some(deepseek_gguf::ARCHITECTURE);
    let mut weights = HashMap::new();
    let mut gguf_weights = HashMap::new();

    for name in content.tensor_infos.keys() {
        let mut hf_name = map_gguf_name_to_hf(name);
        if is_deepseek {
            hf_name = deepseek_gguf::map_name(hf_name);
            if let Some((prefix, projection)) = deepseek_gguf::stacked_expert_projection(&hf_name) {
                // Read to the CPU so the stacked tensor never occupies GPU memory.
                let stacked = content
                    .tensor(&mut file, name, &Device::Cpu)
                    .map_err(|e| anyhow::anyhow!("loading GGUF tensor {name}: {e}"))?;
                let experts = deepseek_gguf::split_experts(&stacked, device)
                    .with_context(|| format!("splitting GGUF tensor {name}"))?;
                for (expert, matrix) in experts.into_iter().enumerate() {
                    gguf_weights
                        .insert(format!("{prefix}.experts.{expert}.{projection}.weight"), matrix);
                }
                continue;
            }
        }
        let qtensor = content
            .tensor(&mut file, name, &Device::Cpu)
            .map_err(|e| anyhow::anyhow!("loading GGUF tensor {name}: {e}"))?;

        let is_quantized =
            !matches!(qtensor.dtype(), GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16);

        let should_keep_quantized = is_quantized && is_quantized_linear_name(&hf_name);

        if should_keep_quantized {
            let matrix = if device.is_cpu() {
                qtensor
            } else {
                quantized_matrix(&qtensor.data()?, qtensor.dtype(), qtensor.shape(), device)
                    .with_context(|| format!("uploading GGUF tensor {name}"))?
            };
            gguf_weights.insert(hf_name, Arc::new(matrix));
        } else {
            let tensor = qtensor
                .dequantize(device)
                .map_err(|e| anyhow::anyhow!("dequantizing tensor {name}: {e}"))?;
            weights.insert(hf_name, tensor);
        }
    }

    Ok(WeightMap {
        weights,
        quantized: HashMap::new(),
        gguf_weights,
        quant_schema: None,
        device: device.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row widths that are not a multiple of the kernel stride make Candle read
    /// past the last row. Freed NaN buffers stand in for dirty device memory.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA; set RLLM_REQUIRE_CUDA=1"]
    fn cuda_matmul_ignores_memory_past_the_last_row() -> Result<()> {
        use candle_core::{DType, Module, Tensor, quantized::QMatMul};

        anyhow::ensure!(
            std::env::var("RLLM_REQUIRE_CUDA").as_deref() == Ok("1"),
            "set RLLM_REQUIRE_CUDA=1 for CUDA GGUF tests"
        );
        let (cpu, cuda) = (Device::Cpu, Device::new_cuda(0)?);
        for dtype in [GgmlDType::Q5_0, GgmlDType::Q8_0] {
            for width in [896usize, 1408] {
                let dense = Tensor::randn(0f32, 1f32, (64, width), &cpu)?;
                let source = QTensor::quantize(&dense, dtype)?;
                let input = Tensor::randn(0f32, 1f32, (16, width), &cpu)?;
                let expected = input.matmul(&source.dequantize(&cpu)?.t()?)?;
                for _ in 0..8 {
                    let dirty = (0..32)
                        .map(|_| Tensor::full(f32::NAN, 32 * 1024, &cuda))
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    drop(dirty);
                    let matrix = quantized_matrix(&source.data()?, dtype, (64, width), &cuda)?;
                    let actual = QMatMul::from_qtensor(matrix)?
                        .forward(&input.to_device(&cuda)?)?
                        .to_device(&cpu)?
                        .to_dtype(DType::F32)?;
                    let errors = (&actual - &expected)?.flatten_all()?.to_vec1::<f32>()?;
                    assert!(
                        errors.iter().all(|error| error.abs() < 2.0),
                        "{dtype:?} width {width}: CUDA matmul differs from the CPU reference"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_map_gguf_name_to_hf() {
        assert_eq!(map_gguf_name_to_hf("token_embd.weight"), "model.embed_tokens.weight");
        assert_eq!(map_gguf_name_to_hf("output.weight"), "lm_head.weight");
        assert_eq!(map_gguf_name_to_hf("output_norm.weight"), "model.norm.weight");
        assert_eq!(
            map_gguf_name_to_hf("blk.0.attn_q.weight"),
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.5.ffn_gate.weight"),
            "model.layers.5.mlp.gate_proj.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.12.attn_norm.weight"),
            "model.layers.12.input_layernorm.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.2.attn_q.bias"),
            "model.layers.2.self_attn.q_proj.bias"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.3.attn_q_norm.weight"),
            "model.layers.3.self_attn.q_norm.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.3.attn_k_norm.weight"),
            "model.layers.3.self_attn.k_norm.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.7.ffn_gate_exps.weight"),
            "model.layers.7.mlp.experts.gate_proj.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.7.ffn_down_exps.weight"),
            "model.layers.7.mlp.experts.down_proj.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.7.ffn_gate_inp_shexp.weight"),
            "model.layers.7.mlp.shared_expert_gate.weight"
        );
        assert_eq!(
            map_gguf_name_to_hf("blk.7.ffn_up_shexp.weight"),
            "model.layers.7.mlp.shared_expert.up_proj.weight"
        );
    }
}
