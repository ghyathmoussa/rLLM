//! GGUF support for native DeepSeek MLA/MoE checkpoints (`deepseek2`).
//!
//! llama.cpp uses the `deepseek2` architecture for DeepSeek V2, V3, and R1.
//! Routed experts are stored as one stacked tensor per projection, and newer
//! files split `kv_b_proj` into separate key and value matrices.

use std::{collections::HashMap, path::Path, sync::Arc};

use anyhow::{Context, Result};
use candle_core::{
    Device, Tensor,
    quantized::{
        QTensor,
        gguf_file::{Content, Value},
    },
};
use candle_transformers::models::deepseek2::{DeepSeekV2RopeScaling, ScaledRopeType};
use rllm_core::config::ModelConfig;

use crate::{deepseek_v3::DeepseekV3Config, gguf_loader::quantized_matrix, loader::WeightMap};

pub(crate) const ARCHITECTURE: &str = "deepseek2";

/// GGUF `expert_gating_func` values used by DeepSeek checkpoints.
const GATING_SOFTMAX: u64 = 1;
const GATING_SIGMOID: u64 = 2;

struct Metadata<'a>(&'a HashMap<String, Value>);

impl Metadata<'_> {
    fn get(&self, suffix: &str) -> Option<&Value> {
        self.0.get(&format!("{ARCHITECTURE}.{suffix}"))
    }

    fn usize(&self, suffix: &str) -> Result<Option<usize>> {
        self.get(suffix)
            .map(|value| {
                value.to_u64().map(|value| value as usize).map_err(|e| {
                    anyhow::anyhow!("invalid GGUF metadata {ARCHITECTURE}.{suffix}: {e}")
                })
            })
            .transpose()
    }

    fn required_usize(&self, suffix: &str) -> Result<usize> {
        self.usize(suffix)?.ok_or_else(|| {
            anyhow::anyhow!("DeepSeek GGUF metadata is missing {ARCHITECTURE}.{suffix}")
        })
    }

    fn f32(&self, suffix: &str) -> Result<Option<f32>> {
        match self.get(suffix) {
            None => Ok(None),
            Some(Value::F32(value)) => Ok(Some(*value)),
            Some(Value::F64(value)) => Ok(Some(*value as f32)),
            Some(_) => {
                anyhow::bail!("invalid GGUF metadata {ARCHITECTURE}.{suffix}: expected a float")
            }
        }
    }

    fn bool(&self, suffix: &str) -> Result<Option<bool>> {
        match self.get(suffix) {
            None => Ok(None),
            Some(Value::Bool(value)) => Ok(Some(*value)),
            Some(_) => {
                anyhow::bail!("invalid GGUF metadata {ARCHITECTURE}.{suffix}: expected a bool")
            }
        }
    }

    /// Whether experts are routed with V3's sigmoid `noaux_tc` router. Files
    /// that predate the key are DeepSeek V2 and use softmax.
    fn sigmoid_routing(&self) -> Result<bool> {
        match self.usize("expert_gating_func")?.map(|value| value as u64) {
            None | Some(0) | Some(GATING_SOFTMAX) => Ok(false),
            Some(GATING_SIGMOID) => Ok(true),
            Some(other) => anyhow::bail!("unsupported DeepSeek GGUF expert_gating_func {other}"),
        }
    }

    /// Expanded MLA key and value widths per head. Newer files store the
    /// compressed widths in `key_length`/`value_length` and the expanded ones
    /// in the `_mla` keys.
    fn mla_head_dims(&self) -> Result<(usize, usize)> {
        match (self.usize("attention.key_length_mla")?, self.usize("attention.value_length_mla")?) {
            (Some(key), Some(value)) => Ok((key, value)),
            (None, None) => Ok((
                self.required_usize("attention.key_length")?,
                self.required_usize("attention.value_length")?,
            )),
            _ => anyhow::bail!(
                "DeepSeek GGUF must define both attention.key_length_mla and \
                 attention.value_length_mla"
            ),
        }
    }

    fn rope_scaling(&self, context_length: usize) -> Result<Option<DeepSeekV2RopeScaling>> {
        let kind = self
            .get("rope.scaling.type")
            .map(|value| {
                value
                    .to_string()
                    .cloned()
                    .map_err(|e| anyhow::anyhow!("invalid GGUF RoPE scaling type: {e}"))
            })
            .transpose()?;
        let factor = self.f32("rope.scaling.factor")?;
        match kind.as_deref() {
            None | Some("none") => {
                anyhow::ensure!(
                    factor.is_none(),
                    "DeepSeek GGUF has a RoPE factor without a scaling type"
                );
                Ok(None)
            }
            Some(kind @ ("yarn" | "linear")) => {
                let factor = factor.ok_or_else(|| {
                    anyhow::anyhow!("DeepSeek GGUF {kind} RoPE requires rope.scaling.factor")
                })?;
                anyhow::ensure!(
                    factor.is_finite() && factor >= 1.0,
                    "DeepSeek GGUF RoPE factor must be finite and >= 1"
                );
                if kind == "linear" {
                    return Ok(Some(DeepSeekV2RopeScaling::LinearOrDynamic {
                        scaling_type: ScaledRopeType::Linear,
                        factor: f64::from(factor),
                    }));
                }
                // Stored as `0.1 * mscale_all_dim`; every released DeepSeek
                // checkpoint sets `mscale` equal to `mscale_all_dim`.
                let mscale = self.f32("rope.scaling.yarn_log_multiplier")?.unwrap_or(0.0) / 0.1;
                Ok(Some(DeepSeekV2RopeScaling::Yarn {
                    original_max_position_embeddings: self
                        .usize("rope.scaling.original_context_length")?
                        .unwrap_or(context_length),
                    beta_fast: self.f32("rope.scaling.yarn_beta_fast")?.unwrap_or(32.0),
                    beta_slow: self.f32("rope.scaling.yarn_beta_slow")?.unwrap_or(1.0),
                    mscale,
                    mscale_all_dim: mscale,
                    factor,
                    scaling_type: ScaledRopeType::Yarn,
                }))
            }
            Some(other) => {
                anyhow::bail!("unsupported DeepSeek GGUF RoPE scaling type '{other}'")
            }
        }
    }
}

/// Resolved core architecture name and expanded MLA head width.
pub(crate) fn core_architecture(metadata: &HashMap<String, Value>) -> Result<(String, usize)> {
    let metadata = Metadata(metadata);
    let architecture =
        if metadata.sigmoid_routing()? { "DeepseekV3ForCausalLM" } else { "DeepseekV2ForCausalLM" };
    Ok((architecture.to_string(), metadata.mla_head_dims()?.0))
}

/// Build the native DeepSeek configuration carried by a GGUF checkpoint.
pub fn config_from_gguf(path: &Path, core: &ModelConfig) -> Result<DeepseekV3Config> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("opening GGUF file {}", path.display()))?;
    let content =
        Content::read(&mut file).map_err(|e| anyhow::anyhow!("reading GGUF content: {e}"))?;
    let tied = !content.tensor_infos.contains_key("output.weight");
    config_from_metadata(&content.metadata, tied, core)
}

fn config_from_metadata(
    metadata: &HashMap<String, Value>,
    tie_word_embeddings: bool,
    core: &ModelConfig,
) -> Result<DeepseekV3Config> {
    let metadata = Metadata(metadata);
    let (key_dim, v_head_dim) = metadata.mla_head_dims()?;
    let qk_rope_head_dim = metadata.required_usize("rope.dimension_count")?;
    let qk_nope_head_dim = key_dim.checked_sub(qk_rope_head_dim).ok_or_else(|| {
        anyhow::anyhow!("DeepSeek GGUF RoPE width {qk_rope_head_dim} exceeds key width {key_dim}")
    })?;
    let sigmoid = metadata.sigmoid_routing()?;
    let n_routed_experts = metadata.required_usize("expert_count")?;
    let n_group = metadata.usize("expert_group_count")?.unwrap_or(1).max(1);
    let topk_group = metadata.usize("expert_group_used_count")?.unwrap_or(1).max(1);
    // Only the 236B V2 models use group-limited routing, and their GGUF files
    // do not record it. llama.cpp routes them greedily as well.
    if !sigmoid && n_group == 1 && n_routed_experts == 160 {
        tracing::warn!(
            "GGUF metadata does not describe DeepSeek V2 group-limited routing; using greedy top-k"
        );
    }
    let topk_method = match (sigmoid, n_group) {
        (true, _) => "noaux_tc",
        (false, 1) => "greedy",
        (false, _) => "group_limited_greedy",
    };
    let config = DeepseekV3Config {
        vocab_size: core.vocab_size,
        hidden_size: core.hidden_size,
        intermediate_size: core.intermediate_size,
        moe_intermediate_size: metadata.required_usize("expert_feed_forward_length")?,
        num_hidden_layers: core.num_layers,
        num_attention_heads: core.num_attention_heads,
        n_shared_experts: metadata.usize("expert_shared_count")?.unwrap_or(0),
        n_routed_experts,
        num_experts_per_tok: metadata.required_usize("expert_used_count")?,
        first_k_dense_replace: metadata.usize("leading_dense_block_count")?.unwrap_or(0),
        moe_layer_freq: 1,
        q_lora_rank: metadata.usize("attention.q_lora_rank")?.filter(|&rank| rank > 0),
        kv_lora_rank: metadata.required_usize("attention.kv_lora_rank")?,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        n_group,
        topk_group,
        norm_topk_prob: metadata.bool("expert_weights_norm")?.unwrap_or(false),
        routed_scaling_factor: f64::from(metadata.f32("expert_weights_scale")?.unwrap_or(1.0)),
        max_position_embeddings: core.max_model_len,
        rope_theta: core.rope_theta,
        rope_scaling: metadata.rope_scaling(core.max_model_len)?,
        rms_norm_eps: f64::from(metadata.f32("attention.layer_norm_rms_epsilon")?.ok_or_else(
            || {
                anyhow::anyhow!(
                    "DeepSeek GGUF metadata is missing {ARCHITECTURE}.attention.layer_norm_rms_epsilon"
                )
            },
        )?),
        attention_bias: false,
        tie_word_embeddings,
        topk_method: topk_method.to_string(),
        scoring_func: if sigmoid { "sigmoid" } else { "softmax" }.to_string(),
        quantization_config: None,
    };
    config.validate()?;
    Ok(config)
}

/// Translate generic GGUF-to-HF names to the names used by DeepSeek.
pub(crate) fn map_name(hf_name: String) -> String {
    hf_name.replace(".mlp.shared_expert.", ".mlp.shared_experts.")
}

/// Projection prefix when `hf_name` is a stacked routed-expert tensor.
pub(crate) fn stacked_expert_projection(hf_name: &str) -> Option<(&str, &str)> {
    let name = hf_name.strip_suffix(".weight")?;
    let (prefix, projection) = name.rsplit_once(".experts.")?;
    matches!(projection, "gate_proj" | "up_proj" | "down_proj").then_some((prefix, projection))
}

/// Split a CPU `[experts, out, in]` tensor into one matrix per expert on
/// `device`. GGUF blocks never span rows, so each expert is a contiguous range.
pub(crate) fn split_experts(stacked: &QTensor, device: &Device) -> Result<Vec<Arc<QTensor>>> {
    let (experts, out_features, in_features) = stacked.shape().dims3()?;
    let data = stacked.data()?;
    anyhow::ensure!(
        experts > 0 && data.len() % experts == 0,
        "stacked GGUF expert tensor has {} bytes for {experts} experts",
        data.len()
    );
    data.chunks_exact(data.len() / experts)
        .map(|expert| {
            let shape = (out_features, in_features);
            Ok(Arc::new(quantized_matrix(expert, stacked.dtype(), shape, device)?))
        })
        .collect()
}

/// Rebuild `kv_b_proj` from the split `k_b_proj` and `v_b_proj` tensors.
///
/// Per head, `kv_b_proj` holds `qk_nope` key rows followed by `v_head_dim`
/// value rows. The split key tensor is stored transposed.
pub(crate) fn merge_split_kv_b(weights: &mut WeightMap, config: &DeepseekV3Config) -> Result<()> {
    for layer in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{layer}.self_attn");
        let key = weights.weights.remove(&format!("{prefix}.k_b_proj.weight"));
        let value = weights.weights.remove(&format!("{prefix}.v_b_proj.weight"));
        let (key, value) = match (key, value) {
            (None, None) => continue,
            (Some(key), Some(value)) => (key, value),
            _ => anyhow::bail!("{prefix}: GGUF has only one of attn_k_b and attn_v_b"),
        };
        let heads = config.num_attention_heads;
        let rank = config.kv_lora_rank;
        anyhow::ensure!(
            key.dims() == [heads, rank, config.qk_nope_head_dim]
                && value.dims() == [heads, config.v_head_dim, rank],
            "{prefix}: split kv_b tensors have shapes {:?} and {:?}",
            key.dims(),
            value.dims()
        );
        let merged = Tensor::cat(&[&key.transpose(1, 2)?.contiguous()?, &value], 1)?
            .reshape((heads * (config.qk_nope_head_dim + config.v_head_dim), rank))?;
        weights.weights.insert(format!("{prefix}.kv_b_proj.weight"), merged);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, quantized::GgmlDType};
    use rllm_core::config::TokenizerMode;

    use super::*;

    fn lite_metadata() -> HashMap<String, Value> {
        // Values written by llama.cpp for DeepSeek-V2-Lite.
        [
            ("attention.key_length", Value::U32(192)),
            ("attention.value_length", Value::U32(128)),
            ("attention.kv_lora_rank", Value::U32(512)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("expert_count", Value::U32(64)),
            ("expert_feed_forward_length", Value::U32(1408)),
            ("expert_shared_count", Value::U32(2)),
            ("expert_used_count", Value::U32(6)),
            ("expert_weights_scale", Value::F32(1.0)),
            ("leading_dense_block_count", Value::U32(1)),
            ("rope.dimension_count", Value::U32(64)),
            ("rope.scaling.type", Value::String("yarn".into())),
            ("rope.scaling.factor", Value::F32(40.0)),
            ("rope.scaling.original_context_length", Value::U32(4096)),
            ("rope.scaling.yarn_log_multiplier", Value::F32(0.0707)),
        ]
        .into_iter()
        .map(|(key, value)| (format!("deepseek2.{key}"), value))
        .collect()
    }

    fn core() -> ModelConfig {
        ModelConfig {
            model_id: "lite".into(),
            architecture: "DeepseekV2ForCausalLM".into(),
            vocab_size: 102400,
            hidden_size: 2048,
            intermediate_size: 10944,
            num_layers: 27,
            num_attention_heads: 16,
            num_kv_heads: 16,
            head_dim: 192,
            max_model_len: 163840,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: rllm_core::dtype::DType::F16,
            quantization: None,
            tokenizer_mode: TokenizerMode::Auto,
        }
    }

    #[test]
    fn v2_lite_metadata_maps_to_native_config() -> Result<()> {
        let metadata = lite_metadata();
        assert_eq!(core_architecture(&metadata)?, ("DeepseekV2ForCausalLM".to_string(), 192));
        let config = config_from_metadata(&metadata, false, &core())?;
        assert_eq!(
            (config.qk_nope_head_dim, config.qk_rope_head_dim, config.v_head_dim),
            (128, 64, 128)
        );
        assert_eq!((config.n_routed_experts, config.num_experts_per_tok), (64, 6));
        assert_eq!((config.first_k_dense_replace, config.q_lora_rank), (1, None));
        assert_eq!(
            (config.scoring_func.as_str(), config.topk_method.as_str()),
            ("softmax", "greedy")
        );
        let Some(DeepSeekV2RopeScaling::Yarn { mscale, mscale_all_dim, factor, .. }) =
            config.rope_scaling
        else {
            anyhow::bail!("expected YaRN");
        };
        assert_eq!(factor, 40.0);
        assert!((mscale - 0.707).abs() < 1e-5 && mscale == mscale_all_dim);
        Ok(())
    }

    #[test]
    fn newer_mla_and_sigmoid_metadata_select_the_v3_router() -> Result<()> {
        let mut metadata = lite_metadata();
        let mut set = |key: &str, value| metadata.insert(format!("deepseek2.{key}"), value);
        set("attention.key_length", Value::U32(576));
        set("attention.value_length", Value::U32(512));
        set("attention.key_length_mla", Value::U32(192));
        set("attention.value_length_mla", Value::U32(128));
        set("expert_gating_func", Value::U32(2));
        assert_eq!(core_architecture(&metadata)?, ("DeepseekV3ForCausalLM".to_string(), 192));
        let config = config_from_metadata(&metadata, false, &core())?;
        assert_eq!((config.qk_nope_head_dim, config.v_head_dim), (128, 128));
        assert_eq!(config.scoring_func, "sigmoid");
        metadata.remove("deepseek2.attention.value_length_mla");
        assert!(core_architecture(&metadata).is_err());
        Ok(())
    }

    #[test]
    fn missing_or_unsupported_metadata_is_rejected() {
        for key in ["expert_count", "attention.kv_lora_rank", "rope.dimension_count"] {
            let mut metadata = lite_metadata();
            metadata.remove(&format!("deepseek2.{key}"));
            assert!(config_from_metadata(&metadata, false, &core()).is_err(), "{key}");
        }
        let mut metadata = lite_metadata();
        metadata.insert("deepseek2.expert_gating_func".into(), Value::U32(3));
        assert!(core_architecture(&metadata).is_err());
    }

    #[test]
    fn stacked_experts_split_without_requantizing() -> Result<()> {
        let device = Device::Cpu;
        let dense = Tensor::randn(0f32, 1f32, (3, 4, 256), &device)?;
        let stacked = QTensor::quantize(&dense, GgmlDType::Q4K)?;
        let expected = stacked.dequantize(&device)?;
        let experts = split_experts(&stacked, &device)?;
        assert_eq!(experts.len(), 3);
        for (index, expert) in experts.iter().enumerate() {
            assert_eq!(expert.shape().dims(), [4, 256]);
            let difference = (expert.dequantize(&device)? - expected.get(index)?)?;
            assert_eq!(difference.abs()?.max_all()?.to_scalar::<f32>()?, 0.0);
        }
        Ok(())
    }

    #[test]
    fn stacked_expert_names_are_recognized() {
        assert_eq!(
            stacked_expert_projection("model.layers.3.mlp.experts.up_proj.weight"),
            Some(("model.layers.3.mlp", "up_proj"))
        );
        assert_eq!(stacked_expert_projection("model.layers.3.mlp.up_proj.weight"), None);
        assert_eq!(
            map_name("model.layers.3.mlp.shared_expert.up_proj.weight".into()),
            "model.layers.3.mlp.shared_experts.up_proj.weight"
        );
    }

    #[test]
    fn split_kv_b_is_merged_in_per_head_order() -> Result<()> {
        let device = Device::Cpu;
        let mut metadata = lite_metadata();
        let mut set = |key: &str, value| metadata.insert(format!("deepseek2.{key}"), value);
        set("attention.key_length", Value::U32(5));
        set("attention.value_length", Value::U32(4));
        set("attention.kv_lora_rank", Value::U32(6));
        set("rope.dimension_count", Value::U32(2));
        let mut core = core();
        (core.num_layers, core.num_attention_heads) = (1, 2);
        let config = config_from_metadata(&metadata, false, &core)?;
        // Two heads of three key rows and four value rows over rank six.
        let expected = Tensor::arange(0f32, 84f32, &device)?.reshape((2, 7, 6))?;
        let prefix = "model.layers.0.self_attn";
        let mut weights = WeightMap {
            weights: HashMap::from([
                (
                    format!("{prefix}.k_b_proj.weight"),
                    expected.narrow(1, 0, 3)?.transpose(1, 2)?.contiguous()?,
                ),
                (format!("{prefix}.v_b_proj.weight"), expected.narrow(1, 3, 4)?.contiguous()?),
            ]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: device.clone(),
        };
        merge_split_kv_b(&mut weights, &config)?;
        let merged = &weights.weights[&format!("{prefix}.kv_b_proj.weight")];
        assert_eq!(merged.dtype(), DType::F32);
        assert_eq!(merged.to_vec2::<f32>()?, expected.reshape((14, 6))?.to_vec2::<f32>()?);
        Ok(())
    }
}
