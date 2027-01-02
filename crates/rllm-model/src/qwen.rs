use std::{collections::BTreeSet, path::Path};

use anyhow::{Context, Result};
use candle_core::{
    D, DType, Device, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{Content, Value},
    },
};
use candle_transformers::fused_moe::FusedMoeGGUF;
use rllm_core::config::ModelConfig;
use serde::Deserialize;

use crate::{
    layers::{Linear, LlamaAttention, RmsNorm},
    llama::{load_linear, validate_linear_shape},
    loader::{WeightMap, validate_quantized_checkpoint},
    registry::{CausalLM, Model},
    rope::{RotaryEmbedding, YarnScaling},
};

/// Supported text-only Qwen decoder families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenArchitecture {
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
}

impl QwenArchitecture {
    pub fn resolve(identifier: &str) -> Result<Self> {
        match identifier {
            "Qwen2ForCausalLM" | "qwen2" => Ok(Self::Qwen2),
            "Qwen2MoeForCausalLM" | "qwen2_moe" => Ok(Self::Qwen2Moe),
            "Qwen3ForCausalLM" | "qwen3" => Ok(Self::Qwen3),
            "Qwen3MoeForCausalLM" | "qwen3_moe" => Ok(Self::Qwen3Moe),
            unsupported => anyhow::bail!(
                "unsupported Qwen architecture '{unsupported}'; supported text architectures are \
                 Qwen2ForCausalLM, Qwen2MoeForCausalLM, Qwen3ForCausalLM, and \
                 Qwen3MoeForCausalLM"
            ),
        }
    }

    fn is_qwen3(self) -> bool {
        matches!(self, Self::Qwen3 | Self::Qwen3Moe)
    }

    fn is_moe(self) -> bool {
        matches!(self, Self::Qwen2Moe | Self::Qwen3Moe)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QwenCapabilities {
    pub paged_attention: bool,
    pub tensor_parallel: bool,
    pub pipeline_parallel: bool,
    pub lora: bool,
    pub moe: bool,
}

impl QwenCapabilities {
    pub fn for_architecture(architecture: QwenArchitecture) -> Self {
        Self {
            paged_attention: true,
            tensor_parallel: false,
            pipeline_parallel: false,
            lora: !architecture.is_moe(),
            moe: architecture.is_moe(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct QwenConfig {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: Option<String>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    hidden_act: String,
    rms_norm_eps: f64,
    rope_theta: f64,
    max_position_embeddings: usize,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    attention_dropout: f64,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "one")]
    decoder_sparse_step: usize,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    norm_topk_prob: bool,
}

fn one() -> usize {
    1
}

/// Resolved RoPE scaling for a Qwen checkpoint.
#[derive(Debug, Clone, PartialEq)]
enum QwenRopeScaling {
    None,
    Linear(f64),
    Yarn(YarnScaling),
}

/// Translate GGUF RoPE scaling metadata to the Hugging Face `rope_scaling`
/// fields, so that both formats share one validation path.
fn gguf_rope_scaling(
    metadata: &std::collections::HashMap<String, Value>,
    architecture: &str,
) -> Result<Option<serde_json::Value>> {
    let float = |suffix: &str| -> Result<Option<f64>> {
        let key = format!("{architecture}.rope.{suffix}");
        let Some(value) = metadata.get(&key) else { return Ok(None) };
        match value {
            Value::F32(value) => Ok(Some(f64::from(*value))),
            Value::F64(value) => Ok(Some(*value)),
            _ => anyhow::bail!("invalid GGUF metadata {key}: expected a float"),
        }
    };
    let kind_key = format!("{architecture}.rope.scaling.type");
    let kind = metadata
        .get(&kind_key)
        .map(|value| {
            value
                .to_string()
                .map(|value| value.to_string())
                .map_err(|e| anyhow::anyhow!("invalid GGUF metadata {kind_key}: {e}"))
        })
        .transpose()?;
    let factor = float("scaling.factor")?;
    let legacy_factor = float("scale_linear")?;
    let linear = |factor: f64| {
        anyhow::ensure!(
            factor.is_finite() && factor >= 1.0,
            "GGUF linear RoPE factor must be finite and >= 1"
        );
        Ok(Some(serde_json::json!({"type": "linear", "factor": factor})))
    };
    match kind.as_deref() {
        Some("linear") => {
            let factor = factor.ok_or_else(|| {
                anyhow::anyhow!("GGUF linear RoPE requires {architecture}.rope.scaling.factor")
            })?;
            if let Some(legacy) = legacy_factor {
                anyhow::ensure!(
                    (factor - legacy).abs() < 1e-5,
                    "GGUF linear RoPE factors disagree"
                );
            }
            linear(factor)
        }
        Some("yarn") => {
            anyhow::ensure!(
                legacy_factor.is_none(),
                "GGUF YaRN RoPE cannot be combined with {architecture}.rope.scale_linear"
            );
            let factor = factor.ok_or_else(|| {
                anyhow::anyhow!("GGUF YaRN RoPE requires {architecture}.rope.scaling.factor")
            })?;
            for unsupported in ["scaling.yarn_ext_factor", "scaling.yarn_log_multiplier"] {
                anyhow::ensure!(
                    float(unsupported)?.is_none(),
                    "unsupported Qwen GGUF YaRN metadata {architecture}.rope.{unsupported}"
                );
            }
            let mut scaling = serde_json::json!({"type": "yarn", "factor": factor});
            let original_key = format!("{architecture}.rope.scaling.original_context_length");
            if let Some(value) = metadata.get(&original_key) {
                scaling["original_max_position_embeddings"] = value
                    .to_u64()
                    .map_err(|e| anyhow::anyhow!("invalid GGUF metadata {original_key}: {e}"))?
                    .into();
            }
            for (field, suffix) in [
                ("attn_factor", "scaling.attn_factor"),
                ("beta_fast", "scaling.yarn_beta_fast"),
                ("beta_slow", "scaling.yarn_beta_slow"),
            ] {
                if let Some(value) = float(suffix)? {
                    scaling[field] = value.into();
                }
            }
            Ok(Some(scaling))
        }
        Some("none") => {
            anyhow::ensure!(
                factor.is_none() && legacy_factor.is_none(),
                "GGUF unscaled RoPE has scaling factor metadata"
            );
            Ok(None)
        }
        Some(other) => anyhow::bail!("unsupported Qwen GGUF RoPE scaling type '{other}'"),
        None => {
            anyhow::ensure!(factor.is_none(), "GGUF RoPE factor requires {kind_key}");
            legacy_factor.map_or(Ok(None), linear)
        }
    }
}

impl QwenConfig {
    pub fn from_json(content: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(content).context("deserializing Qwen config")?;
        config.validate_fields()?;
        Ok(config)
    }

    pub fn architecture(&self) -> Result<QwenArchitecture> {
        let identifier = self
            .architectures
            .first()
            .map(String::as_str)
            .or(self.model_type.as_deref())
            .ok_or_else(|| {
                anyhow::anyhow!("Qwen config requires 'architectures' or 'model_type'")
            })?;
        QwenArchitecture::resolve(identifier)
    }

    /// Build the Qwen-specific configuration carried by a GGUF checkpoint.
    pub fn from_gguf(path: &Path, core: &ModelConfig) -> Result<Self> {
        let architecture = QwenArchitecture::resolve(&core.architecture)?;
        let mut file = std::fs::File::open(path)
            .with_context(|| format!("opening GGUF file {}", path.display()))?;
        let content =
            Content::read(&mut file).map_err(|e| anyhow::anyhow!("reading GGUF content: {e}"))?;
        let gguf_arch = content
            .metadata
            .get("general.architecture")
            .and_then(|value| value.to_string().ok())
            .ok_or_else(|| anyhow::anyhow!("GGUF metadata is missing general.architecture"))?;
        let rope_scaling = gguf_rope_scaling(&content.metadata, gguf_arch)?;
        let rms_norm_key = format!("{gguf_arch}.attention.layer_norm_rms_epsilon");
        let rms_norm_eps = content
            .metadata
            .get(&rms_norm_key)
            .and_then(|value| match value {
                Value::F32(value) => Some(*value as f64),
                Value::F64(value) => Some(*value),
                _ => None,
            })
            .ok_or_else(|| anyhow::anyhow!("GGUF metadata is missing {rms_norm_key}"))?;
        let tie_word_embeddings = !content.tensor_infos.contains_key("output.weight");
        let metadata_usize = |suffix: &str| {
            let key = format!("{gguf_arch}.{suffix}");
            content
                .metadata
                .get(&key)
                .and_then(|value| value.to_u64().ok())
                .map(|value| value as usize)
        };
        let num_experts = metadata_usize("expert_count");
        let num_experts_per_tok = metadata_usize("expert_used_count");
        let moe_intermediate_size = metadata_usize("expert_feed_forward_length");
        let shared_expert_intermediate_size =
            metadata_usize("expert_shared_feed_forward_length").filter(|&width| width > 0);

        let config = Self {
            architectures: vec![core.architecture.clone()],
            model_type: None,
            vocab_size: core.vocab_size,
            hidden_size: core.hidden_size,
            intermediate_size: core.intermediate_size,
            num_hidden_layers: core.num_layers,
            num_attention_heads: core.num_attention_heads,
            num_key_value_heads: core.num_kv_heads,
            head_dim: Some(core.head_dim),
            hidden_act: "silu".to_string(),
            rms_norm_eps,
            rope_theta: core.rope_theta as f64,
            max_position_embeddings: core.max_model_len,
            rope_scaling,
            attention_bias: None,
            attention_dropout: 0.0,
            use_sliding_window: false,
            sliding_window: None,
            tie_word_embeddings,
            decoder_sparse_step: 1,
            mlp_only_layers: Vec::new(),
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            // Qwen3 normalizes selected routes; Qwen2-MoE combines routed and
            // separately gated shared experts without route renormalization.
            norm_topk_prob: architecture == QwenArchitecture::Qwen3Moe,
        };
        config.validate_fields()?;
        Ok(config)
    }

    fn head_dim(&self) -> Result<usize> {
        if let Some(head_dim) = self.head_dim {
            return Ok(head_dim);
        }
        self.hidden_size
            .checked_div(self.num_attention_heads)
            .ok_or_else(|| anyhow::anyhow!("num_attention_heads must be greater than zero"))
    }

    fn attention_bias(&self, architecture: QwenArchitecture) -> bool {
        if architecture == QwenArchitecture::Qwen2 || architecture == QwenArchitecture::Qwen2Moe {
            true
        } else {
            self.attention_bias.unwrap_or(false)
        }
    }

    fn resolve_rope_scaling(&self) -> Result<QwenRopeScaling> {
        let Some(scaling) = &self.rope_scaling else {
            return Ok(QwenRopeScaling::None);
        };
        let fields =
            scaling.as_object().ok_or_else(|| anyhow::anyhow!("rope_scaling must be an object"))?;
        let scaling_type = fields
            .get("rope_type")
            .or_else(|| fields.get("type"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("rope_scaling requires rope_type or type"))?;
        let allowed: &[&str] = match scaling_type {
            "linear" => &["rope_type", "type", "factor"],
            "yarn" => &[
                "rope_type",
                "type",
                "factor",
                "original_max_position_embeddings",
                "attention_factor",
                "attn_factor",
                "beta_fast",
                "beta_slow",
            ],
            other => anyhow::bail!(
                "unsupported Qwen rope_scaling type '{other}'; only linear and yarn are supported"
            ),
        };
        if let Some(field) = fields.keys().find(|key| !allowed.contains(&key.as_str())) {
            anyhow::bail!("unsupported field '{field}' in {scaling_type} Qwen rope_scaling");
        }
        let number = |field: &str| -> Result<Option<f64>> {
            match fields.get(field) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(value) => value
                    .as_f64()
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .map(Some)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "{scaling_type} rope_scaling field '{field}' must be a positive number"
                        )
                    }),
            }
        };
        let factor = number("factor")?
            .ok_or_else(|| anyhow::anyhow!("{scaling_type} rope_scaling requires factor"))?;
        anyhow::ensure!(factor >= 1.0, "{scaling_type} rope_scaling factor must be >= 1");
        if scaling_type == "linear" {
            return Ok(QwenRopeScaling::Linear(factor));
        }

        let original_max_position_embeddings = match fields.get("original_max_position_embeddings")
        {
            None | Some(serde_json::Value::Null) => self.max_position_embeddings,
            Some(value) => value.as_u64().filter(|&value| value > 0).ok_or_else(|| {
                anyhow::anyhow!("yarn original_max_position_embeddings must be a positive integer")
            })? as usize,
        };
        let beta_fast = number("beta_fast")?.unwrap_or(32.0);
        let beta_slow = number("beta_slow")?.unwrap_or(1.0);
        anyhow::ensure!(beta_fast > beta_slow, "yarn beta_fast must be greater than beta_slow");
        // `attention_factor` (Transformers) is absolute. `attn_factor` (vLLM and
        // llama.cpp) multiplies the default factor; Transformers ignores it.
        let attention_factor = match (number("attention_factor")?, number("attn_factor")?) {
            (Some(_), Some(_)) => {
                anyhow::bail!("yarn attention_factor and attn_factor are mutually exclusive")
            }
            (Some(absolute), None) => absolute,
            (None, relative) => {
                YarnScaling::default_attention_factor(factor) * relative.unwrap_or(1.0)
            }
        };
        Ok(QwenRopeScaling::Yarn(YarnScaling {
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            attention_factor,
        }))
    }

    fn rotary_embedding(&self, head_dim: usize, device: &Device) -> Result<RotaryEmbedding> {
        let positions = self.max_position_embeddings;
        let rope = match self.resolve_rope_scaling()? {
            QwenRopeScaling::None => {
                RotaryEmbedding::new(head_dim, positions, self.rope_theta as f32, device)
            }
            QwenRopeScaling::Linear(factor) => RotaryEmbedding::new_with_linear_scale(
                head_dim,
                positions,
                self.rope_theta as f32,
                factor,
                device,
            ),
            QwenRopeScaling::Yarn(yarn) => {
                // Checkpoints may keep the unscaled max_position_embeddings, so
                // cover the full extended context.
                let extended =
                    (yarn.original_max_position_embeddings as f64 * yarn.factor).ceil() as usize;
                RotaryEmbedding::new_with_yarn(
                    head_dim,
                    positions.max(extended),
                    self.rope_theta,
                    &yarn,
                    device,
                )
            }
        };
        rope.context("creating Qwen rotary embeddings")
    }

    fn validate_fields(&self) -> Result<()> {
        let architecture = self.architecture()?;
        let label = self
            .architectures
            .first()
            .map(String::as_str)
            .or(self.model_type.as_deref())
            .unwrap_or("Qwen");
        for (field, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 {
                anyhow::bail!("{label}: field '{field}' has value 0; expected a positive integer");
            }
        }
        if self.num_key_value_heads > self.num_attention_heads
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            anyhow::bail!(
                "{label}: field 'num_key_value_heads' has value {}; expected a positive divisor of num_attention_heads ({})",
                self.num_key_value_heads,
                self.num_attention_heads
            );
        }
        let head_dim = self.head_dim()?;
        if head_dim == 0 || head_dim % 2 != 0 {
            anyhow::bail!(
                "{label}: field 'head_dim' has value {head_dim}; expected a positive even integer"
            );
        }
        self.num_attention_heads.checked_mul(head_dim).ok_or_else(|| {
            anyhow::anyhow!("{label}: num_attention_heads * head_dim overflows usize")
        })?;
        self.num_key_value_heads.checked_mul(head_dim).ok_or_else(|| {
            anyhow::anyhow!("{label}: num_key_value_heads * head_dim overflows usize")
        })?;
        if !architecture.is_qwen3() && self.hidden_size % self.num_attention_heads != 0 {
            anyhow::bail!(
                "{label}: hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size,
                self.num_attention_heads
            );
        }
        if self.hidden_act != "silu" {
            anyhow::bail!(
                "{label}: field 'hidden_act' has value '{}'; only 'silu' is supported",
                self.hidden_act
            );
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            anyhow::bail!(
                "{label}: field 'rms_norm_eps' has value {}; expected a finite positive number",
                self.rms_norm_eps
            );
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            anyhow::bail!(
                "{label}: field 'rope_theta' has value {}; expected a finite positive number",
                self.rope_theta
            );
        }
        self.resolve_rope_scaling().with_context(|| format!("{label}: invalid rope_scaling"))?;
        if self.use_sliding_window {
            anyhow::bail!(
                "{label}: field 'use_sliding_window' is true (sliding_window={:?}), but sliding-window attention is not fully implemented in rLLM",
                self.sliding_window
            );
        }
        if self.attention_dropout != 0.0 {
            anyhow::bail!(
                "{label}: field 'attention_dropout' has value {}; inference requires 0",
                self.attention_dropout
            );
        }
        if architecture.is_moe() {
            let experts = self
                .num_experts
                .ok_or_else(|| anyhow::anyhow!("{label}: MoE field 'num_experts' is required"))?;
            let top_k = self.num_experts_per_tok.ok_or_else(|| {
                anyhow::anyhow!("{label}: MoE field 'num_experts_per_tok' is required")
            })?;
            let width = self.moe_intermediate_size.ok_or_else(|| {
                anyhow::anyhow!("{label}: MoE field 'moe_intermediate_size' is required")
            })?;
            if experts == 0 || top_k == 0 || top_k > experts || width == 0 {
                anyhow::bail!(
                    "{label}: invalid MoE fields num_experts={experts}, num_experts_per_tok={top_k}, moe_intermediate_size={width}; expected experts > 0, 0 < top-k <= experts, and width > 0"
                );
            }
            if self.decoder_sparse_step == 0 {
                anyhow::bail!(
                    "{label}: field 'decoder_sparse_step' has value 0; expected a positive integer"
                );
            }
            if self.mlp_only_layers.iter().any(|&layer| layer >= self.num_hidden_layers) {
                anyhow::bail!(
                    "{label}: field 'mlp_only_layers' contains an index outside num_hidden_layers ({})",
                    self.num_hidden_layers
                );
            }
        }
        Ok(())
    }

    fn validate_core(&self, core: &ModelConfig) -> Result<()> {
        let architecture = self.architecture()?;
        if architecture != QwenArchitecture::resolve(&core.architecture)? {
            anyhow::bail!(
                "Qwen config architecture does not match resolved core architecture '{}'",
                core.architecture
            );
        }
        let expected = [
            ("vocab_size", self.vocab_size, core.vocab_size),
            ("hidden_size", self.hidden_size, core.hidden_size),
            ("intermediate_size", self.intermediate_size, core.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers, core.num_layers),
            ("num_attention_heads", self.num_attention_heads, core.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads, core.num_kv_heads),
            ("head_dim", self.head_dim()?, core.head_dim),
        ];
        for (field, config_value, core_value) in expected {
            if config_value != core_value {
                anyhow::bail!(
                    "{}: field '{field}' has checkpoint value {config_value}, but runtime config has {core_value}",
                    core.architecture
                );
            }
        }
        Ok(())
    }
}

pub struct QwenForCausalLM {
    model: QwenModel,
    config: ModelConfig,
}

impl QwenForCausalLM {
    pub fn factory(_config: &ModelConfig) -> Result<Box<dyn CausalLM>> {
        anyhow::bail!("QwenForCausalLM::factory requires loaded weights")
    }

    pub fn parse_config(path: &Path) -> Result<QwenConfig> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("reading Qwen config from {}", path.display()))?;
        QwenConfig::from_json(&content)
            .with_context(|| format!("parsing Qwen config from {}", path.display()))
    }

    pub fn from_weights(
        config: ModelConfig,
        qwen_config: QwenConfig,
        weights: WeightMap,
    ) -> Result<Self> {
        qwen_config.validate_core(&config)?;
        let model = QwenModel::new(&config, &qwen_config, weights)?;
        Ok(Self { model, config })
    }
}

impl Model for QwenForCausalLM {
    fn config(&self) -> &ModelConfig {
        &self.config
    }
    fn quantized_layer_count(&self) -> usize {
        self.model.quantized_layer_count
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        self.model.forward(input_ids, positions, kv_cache, lora)
    }

    fn forward_paged(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        metadata: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        self.model.forward_paged(input_ids, positions, cache, metadata, lora)
    }

    fn forward_paged_graph_decode(
        &self,
        input_ids: &Tensor,
        positions_dev: &Tensor,
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<Tensor> {
        self.model.forward_paged_graph_decode(input_ids, positions_dev, cache, device_meta)
    }
}

impl CausalLM for QwenForCausalLM {
    fn generate(&self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            anyhow::bail!("cannot generate from an empty prompt");
        }
        let mut tokens = prompt.to_vec();
        if tokens.len() >= max_tokens {
            return Ok(tokens);
        }
        let mut cache = (0..self.config.num_layers).map(|_| None).collect::<Vec<_>>();
        let input = Tensor::new(prompt, self.model.device())?.reshape((1, prompt.len()))?;
        let positions = (0..prompt.len()).collect::<Vec<_>>();
        let mut logits = self.forward(&input, &positions, &mut cache, None)?;
        while tokens.len() < max_tokens {
            let last = logits.narrow(1, logits.dim(1)? - 1, 1)?;
            let next = argmax(&last)?;
            tokens.push(next);
            if tokens.len() == max_tokens {
                break;
            }
            let position = tokens.len() - 1;
            let input = Tensor::new(&[next], self.model.device())?.reshape((1, 1))?;
            logits = self.forward(&input, &[position], &mut cache, None)?;
        }
        Ok(tokens)
    }
}

struct DenseMlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl DenseMlp {
    fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let gate = self.gate.forward(hidden)?.silu()?;
        let up = self.up.forward(hidden)?;
        self.down.forward(&gate.broadcast_mul(&up)?).map_err(Into::into)
    }

    fn forward_lora(
        &self,
        hidden: &Tensor,
        layer_idx: usize,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let gate = self.gate.forward_lora_batch(hidden, lora, layer_idx, "gate_proj")?.silu()?;
        let up = self.up.forward_lora_batch(hidden, lora, layer_idx, "up_proj")?;
        self.down
            .forward_lora_batch(&gate.broadcast_mul(&up)?, lora, layer_idx, "down_proj")
            .map_err(Into::into)
    }

    fn quantized_count(&self) -> usize {
        usize::from(self.gate.is_quantized())
            + usize::from(self.up.is_quantized())
            + usize::from(self.down.is_quantized())
    }
}

enum QwenExperts {
    Dense { router: Tensor, experts: Vec<DenseMlp>, top_k: usize, normalize: bool },
    Gguf(FusedMoeGGUF),
}

struct QwenMoe {
    experts: QwenExperts,
    shared_expert: Option<DenseMlp>,
    shared_expert_gate: Option<Linear>,
}

impl QwenMoe {
    fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let shape = hidden.shape().clone();
        let width = hidden.dim(D::Minus1)?;
        let tokens = hidden.elem_count() / width;
        let flat = hidden.reshape((tokens, width))?;
        let mut output = match &self.experts {
            QwenExperts::Gguf(experts) => {
                // Match vLLM route selection: vector kernels serve decode and
                // small batches; grouped prefill kernels amortize setup above 64 tokens.
                experts
                    .forward(hidden, tokens > 64)
                    .context("executing grouped GGUF Qwen experts")?
            }
            QwenExperts::Dense { router, experts, top_k, normalize } => {
                let logits =
                    flat.to_dtype(DType::F32)?.matmul(&router.to_dtype(DType::F32)?.t()?)?;
                let probabilities = candle_nn::ops::softmax_last_dim(&logits)?;
                let ids = probabilities
                    .arg_sort_last_dim(false)?
                    .narrow(D::Minus1, 0, *top_k)?
                    .contiguous()?;
                let mut route_weights = probabilities.gather(&ids, D::Minus1)?;
                if *normalize && *top_k > 1 {
                    route_weights = route_weights
                        .broadcast_div(&(route_weights.sum_keepdim(D::Minus1)? + 1e-20)?)?;
                }

                let cpu_ids = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
                let cpu_weights = route_weights
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?;
                let mut routed = flat.zeros_like()?;
                for (expert_id, expert) in experts.iter().enumerate() {
                    let mut token_indices = Vec::new();
                    let mut weights = Vec::new();
                    for token in 0..tokens {
                        for route in 0..*top_k {
                            if cpu_ids[token][route] as usize == expert_id {
                                token_indices.push(token as u32);
                                weights.push(cpu_weights[token][route]);
                            }
                        }
                    }
                    if token_indices.is_empty() {
                        continue;
                    }
                    let indices = Tensor::from_vec(token_indices, weights.len(), hidden.device())?;
                    let selected = expert.forward(&flat.index_select(&indices, 0)?)?;
                    let weights =
                        Tensor::from_vec(weights, (indices.elem_count(), 1), hidden.device())?
                            .to_dtype(selected.dtype())?;
                    routed = routed.index_add(&indices, &selected.broadcast_mul(&weights)?, 0)?;
                }
                routed.reshape(&shape)?
            }
        };

        if let Some(shared) = &self.shared_expert {
            let mut shared_output = shared.forward(hidden)?;
            if let Some(gate) = &self.shared_expert_gate {
                let gate = candle_nn::ops::sigmoid(&gate.forward(hidden)?)?
                    .to_dtype(shared_output.dtype())?;
                shared_output = shared_output.broadcast_mul(&gate)?;
            }
            output = (output + shared_output)?;
        }
        Ok(output)
    }

    fn quantized_count(&self) -> usize {
        let routed = match &self.experts {
            QwenExperts::Dense { experts, .. } => {
                experts.iter().map(DenseMlp::quantized_count).sum::<usize>()
            }
            QwenExperts::Gguf(_) => 3,
        };
        routed
            + self.shared_expert.as_ref().map(DenseMlp::quantized_count).unwrap_or(0)
            + self.shared_expert_gate.as_ref().map(|x| usize::from(x.is_quantized())).unwrap_or(0)
    }
}

enum FeedForward {
    Dense(DenseMlp),
    Moe(QwenMoe),
}

impl FeedForward {
    /// Applies a LoRA adapter's delta on the dense backbone's
    /// `gate/up/down_proj`. MoE routed experts are not LoRA targets (PEFT
    /// adapters are trained against the dense backbone's module names),
    /// so a MoE feed-forward ignores `lora`; pass `None` for the base
    /// (non-LoRA) forward pass.
    fn forward_lora(
        &self,
        hidden: &Tensor,
        layer_idx: usize,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward_lora(hidden, layer_idx, lora),
            Self::Moe(moe) => moe.forward(hidden),
        }
    }

    fn quantized_count(&self) -> usize {
        match self {
            Self::Dense(mlp) => mlp.quantized_count(),
            Self::Moe(moe) => moe.quantized_count(),
        }
    }
}

struct QwenDecoderLayer {
    attention: LlamaAttention,
    feed_forward: FeedForward,
    input_norm: RmsNorm,
    post_attention_norm: RmsNorm,
}

impl QwenDecoderLayer {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        hidden: &Tensor,
        positions: &[usize],
        cache: &mut Option<(Tensor, Tensor)>,
        rope: &RotaryEmbedding,
        layer_idx: usize,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let attention = self.attention.forward(
            &self.input_norm.forward(hidden)?,
            positions,
            cache,
            rope,
            layer_idx,
            lora,
        )?;
        let hidden = (hidden + attention)?;
        let feed_forward = self.feed_forward.forward_lora(
            &self.post_attention_norm.forward(&hidden)?,
            layer_idx,
            lora,
        )?;
        (hidden + feed_forward).map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged(
        &self,
        hidden: &Tensor,
        positions: &[usize],
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        metadata: &rllm_kernels::AttentionMetadata,
        layer: usize,
        rope: &RotaryEmbedding,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let attention = self.attention.forward_paged(
            &self.input_norm.forward(hidden)?,
            positions,
            cache,
            metadata,
            layer,
            rope,
            lora,
        )?;
        let hidden = (hidden + attention)?;
        let feed_forward = self.feed_forward.forward_lora(
            &self.post_attention_norm.forward(&hidden)?,
            layer,
            lora,
        )?;
        (hidden + feed_forward).map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_graph_decode(
        &self,
        hidden: &Tensor,
        positions_dev: &Tensor,
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
        layer: usize,
        rope: &RotaryEmbedding,
    ) -> Result<Tensor> {
        let FeedForward::Dense(mlp) = &self.feed_forward else {
            anyhow::bail!("CUDA graph decode is unsupported for Qwen MoE layers");
        };
        let attention = self.attention.forward_paged_graph_decode(
            &self.input_norm.forward(hidden)?,
            positions_dev,
            cache,
            device_meta,
            layer,
            rope,
        )?;
        let hidden = (hidden + attention)?;
        let feed_forward = mlp.forward(&self.post_attention_norm.forward(&hidden)?)?;
        (hidden + feed_forward).map_err(Into::into)
    }
}

struct QwenModel {
    embed_tokens: Linear,
    layers: Vec<QwenDecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    rope: RotaryEmbedding,
    device: Device,
    quantized_layer_count: usize,
}

impl QwenModel {
    fn new(core: &ModelConfig, config: &QwenConfig, mut weights: WeightMap) -> Result<Self> {
        let device = weights.device.clone();
        let architecture = config.architecture()?;
        let embed_weight = take_tensor(&mut weights, "model.embed_tokens.weight", &device)?;
        let embed_tokens = Linear::new(embed_weight);
        let lm_head = if has_linear(&weights, "lm_head") {
            load_linear("lm_head", &mut weights, core, &device)?
        } else if config.tie_word_embeddings {
            Linear::new(embed_tokens.weight()?.clone())
        } else {
            anyhow::bail!(
                "{}: missing lm_head.weight while tie_word_embeddings is false",
                core.architecture
            );
        };
        validate_linear_shape("lm_head", &lm_head, core.vocab_size, core.hidden_size)?;

        let mlp_only = config.mlp_only_layers.iter().copied().collect::<BTreeSet<_>>();
        let mut layers = Vec::with_capacity(core.num_layers);
        let mut quantized = usize::from(lm_head.is_quantized());
        for layer in 0..core.num_layers {
            let prefix = format!("model.layers.{layer}");
            let projection_bias = config.attention_bias(architecture);
            let q = load_projection(
                &format!("{prefix}.self_attn.q_proj"),
                &mut weights,
                core,
                &device,
                projection_bias,
            )?;
            let k = load_projection(
                &format!("{prefix}.self_attn.k_proj"),
                &mut weights,
                core,
                &device,
                projection_bias,
            )?;
            let v = load_projection(
                &format!("{prefix}.self_attn.v_proj"),
                &mut weights,
                core,
                &device,
                projection_bias,
            )?;
            let o = load_projection(
                &format!("{prefix}.self_attn.o_proj"),
                &mut weights,
                core,
                &device,
                architecture.is_qwen3() && projection_bias,
            )?;
            let attention_width = core.num_attention_heads * core.head_dim;
            let kv_width = core.num_kv_heads * core.head_dim;
            validate_linear_shape(
                &format!("{prefix}.self_attn.q_proj"),
                &q,
                attention_width,
                core.hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.k_proj"),
                &k,
                kv_width,
                core.hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.v_proj"),
                &v,
                kv_width,
                core.hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.o_proj"),
                &o,
                core.hidden_size,
                attention_width,
            )?;
            let mut attention = LlamaAttention::new(
                q,
                k,
                v,
                o,
                core.num_attention_heads,
                core.num_kv_heads,
                core.head_dim,
            );
            if architecture.is_qwen3() {
                attention = attention.with_qk_norm(
                    RmsNorm::new(
                        take_tensor(
                            &mut weights,
                            &format!("{prefix}.self_attn.q_norm.weight"),
                            &device,
                        )?,
                        config.rms_norm_eps,
                    ),
                    RmsNorm::new(
                        take_tensor(
                            &mut weights,
                            &format!("{prefix}.self_attn.k_norm.weight"),
                            &device,
                        )?,
                        config.rms_norm_eps,
                    ),
                );
            }
            for projection in
                [attention.q_proj(), attention.k_proj(), attention.v_proj(), attention.o_proj()]
            {
                quantized += usize::from(projection.is_quantized());
            }

            let sparse = architecture.is_moe()
                && !mlp_only.contains(&layer)
                && (layer + 1) % config.decoder_sparse_step == 0;
            let feed_forward = if sparse {
                FeedForward::Moe(load_moe(
                    &format!("{prefix}.mlp"),
                    core,
                    config,
                    architecture,
                    &mut weights,
                    &device,
                )?)
            } else {
                FeedForward::Dense(load_mlp(&format!("{prefix}.mlp"), core, &mut weights, &device)?)
            };
            quantized += feed_forward.quantized_count();
            layers.push(QwenDecoderLayer {
                attention,
                feed_forward,
                input_norm: RmsNorm::new(
                    take_tensor(
                        &mut weights,
                        &format!("{prefix}.input_layernorm.weight"),
                        &device,
                    )?,
                    config.rms_norm_eps,
                ),
                post_attention_norm: RmsNorm::new(
                    take_tensor(
                        &mut weights,
                        &format!("{prefix}.post_attention_layernorm.weight"),
                        &device,
                    )?,
                    config.rms_norm_eps,
                ),
            });
        }
        let norm = RmsNorm::new(
            take_tensor(&mut weights, "model.norm.weight", &device)?,
            config.rms_norm_eps,
        );
        validate_quantized_checkpoint(core, quantized, &weights)?;
        if !weights.is_empty() {
            tracing::warn!(unconsumed = ?weights.unconsumed_names(), "unconsumed Qwen checkpoint tensors");
        }
        let rope = config.rotary_embedding(core.head_dim, &device)?;
        tracing::info!(
            architecture = ?architecture,
            layers = core.num_layers,
            q_heads = core.num_attention_heads,
            kv_heads = core.num_kv_heads,
            head_dim = core.head_dim,
            quantized_linears = quantized,
            "loaded Qwen causal language model"
        );
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            device,
            quantized_layer_count: quantized,
        })
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        if cache.len() != self.layers.len() {
            anyhow::bail!(
                "Qwen KV cache has {} layers; expected {}",
                cache.len(),
                self.layers.len()
            );
        }
        let mut hidden = embedding_lookup(self.embed_tokens.weight()?, input_ids)?;
        for (layer, decoder) in self.layers.iter().enumerate() {
            hidden = decoder
                .forward(&hidden, positions, &mut cache[layer], &self.rope, layer, lora)
                .with_context(|| format!("Qwen layer {layer}"))?;
        }
        self.lm_head.forward(&self.norm.forward(&hidden)?).map_err(Into::into)
    }

    fn forward_paged(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        metadata: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let mut hidden = embedding_lookup(self.embed_tokens.weight()?, input_ids)?;
        for (layer, decoder) in self.layers.iter().enumerate() {
            hidden = decoder
                .forward_paged(&hidden, positions, cache, metadata, layer, &self.rope, lora)
                .with_context(|| format!("Qwen layer {layer}"))?;
        }
        let hidden = crate::layers::select_logit_positions(hidden, metadata)?;
        self.lm_head.forward(&self.norm.forward(&hidden)?).map_err(Into::into)
    }

    fn forward_paged_graph_decode(
        &self,
        input_ids: &Tensor,
        positions_dev: &Tensor,
        cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<Tensor> {
        let mut hidden = embedding_lookup(self.embed_tokens.weight()?, input_ids)?;
        for (layer, decoder) in self.layers.iter().enumerate() {
            hidden = decoder
                .forward_paged_graph_decode(
                    &hidden,
                    positions_dev,
                    cache,
                    device_meta,
                    layer,
                    &self.rope,
                )
                .with_context(|| format!("Qwen graph decode layer {layer}"))?;
        }
        self.lm_head.forward(&self.norm.forward(&hidden)?).map_err(Into::into)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

fn load_projection(
    prefix: &str,
    weights: &mut WeightMap,
    config: &ModelConfig,
    device: &Device,
    bias: bool,
) -> Result<Linear> {
    let projection = load_linear(prefix, weights, config, device)
        .with_context(|| format!("loading Qwen projection {prefix}"))?;
    if bias {
        let expected = projection.out_features()?;
        let projection_bias = take_tensor(weights, &format!("{prefix}.bias"), device)?;
        anyhow::ensure!(
            projection_bias.dims() == [expected],
            "{prefix}.bias has shape {:?}; expected [{expected}]",
            projection_bias.dims()
        );
        Ok(projection.with_bias(projection_bias))
    } else {
        Ok(projection)
    }
}

fn load_mlp(
    prefix: &str,
    config: &ModelConfig,
    weights: &mut WeightMap,
    device: &Device,
) -> Result<DenseMlp> {
    load_mlp_with_width(prefix, config, config.intermediate_size, weights, device)
}

fn load_mlp_with_width(
    prefix: &str,
    config: &ModelConfig,
    intermediate_width: usize,
    weights: &mut WeightMap,
    device: &Device,
) -> Result<DenseMlp> {
    let gate = load_linear(&format!("{prefix}.gate_proj"), weights, config, device)?;
    let up = load_linear(&format!("{prefix}.up_proj"), weights, config, device)?;
    let down = load_linear(&format!("{prefix}.down_proj"), weights, config, device)?;
    validate_linear_shape(
        &format!("{prefix}.gate_proj"),
        &gate,
        intermediate_width,
        config.hidden_size,
    )?;
    validate_linear_shape(
        &format!("{prefix}.up_proj"),
        &up,
        intermediate_width,
        config.hidden_size,
    )?;
    validate_linear_shape(
        &format!("{prefix}.down_proj"),
        &down,
        config.hidden_size,
        intermediate_width,
    )?;
    Ok(DenseMlp { gate, up, down })
}

fn load_moe(
    prefix: &str,
    core: &ModelConfig,
    config: &QwenConfig,
    architecture: QwenArchitecture,
    weights: &mut WeightMap,
    device: &Device,
) -> Result<QwenMoe> {
    let num_experts = config.num_experts.ok_or_else(|| anyhow::anyhow!("missing num_experts"))?;
    let top_k =
        config.num_experts_per_tok.ok_or_else(|| anyhow::anyhow!("missing num_experts_per_tok"))?;
    let expert_width = config
        .moe_intermediate_size
        .ok_or_else(|| anyhow::anyhow!("missing moe_intermediate_size"))?;

    let packed_gate_name = format!("{prefix}.experts.gate_proj.weight");
    let packed_up_name = format!("{prefix}.experts.up_proj.weight");
    let packed_down_name = format!("{prefix}.experts.down_proj.weight");
    let has_packed_experts = weights.gguf_weights.contains_key(&packed_gate_name)
        || weights.weights.contains_key(&packed_gate_name);

    let experts = if has_packed_experts {
        if !matches!(device, Device::Cuda(_)) {
            anyhow::bail!(
                "Qwen GGUF MoE requires CUDA grouped-expert kernels; device is {device:?}"
            );
        }
        let gate_experts = take_gguf_experts(
            weights,
            &packed_gate_name,
            &[num_experts, expert_width, core.hidden_size],
        )?;
        let up_experts = take_gguf_experts(
            weights,
            &packed_up_name,
            &[num_experts, expert_width, core.hidden_size],
        )?;
        let down_experts = take_gguf_experts(
            weights,
            &packed_down_name,
            &[num_experts, core.hidden_size, expert_width],
        )?;
        let router =
            take_tensor(weights, &format!("{prefix}.gate.weight"), device)?.to_dtype(DType::F32)?;
        if router.dims() != [num_experts, core.hidden_size] {
            anyhow::bail!(
                "Qwen GGUF MoE router {prefix}.gate.weight has shape {:?}; expected [{num_experts}, {}]",
                router.dims(),
                core.hidden_size
            );
        }
        QwenExperts::Gguf(FusedMoeGGUF {
            gate: candle_nn::Linear::new(router, None),
            gate_experts,
            up_experts,
            down_experts,
            act: candle_nn::Activation::Silu,
            norm_topk_prob: config.norm_topk_prob,
            num_experts_per_tok: top_k,
            dtype: DType::F16,
        })
    } else {
        let mut dense_experts = Vec::with_capacity(num_experts);
        for expert in 0..num_experts {
            dense_experts.push(
                load_mlp_with_width(
                    &format!("{prefix}.experts.{expert}"),
                    core,
                    expert_width,
                    weights,
                    device,
                )
                .with_context(|| format!("loading Qwen expert {expert}"))?,
            );
        }
        let router = take_tensor(weights, &format!("{prefix}.gate.weight"), device)?;
        anyhow::ensure!(
            router.dims() == [num_experts, core.hidden_size],
            "Qwen MoE router {prefix}.gate.weight has shape {:?}; expected [{num_experts}, {}]",
            router.dims(),
            core.hidden_size
        );
        QwenExperts::Dense {
            router,
            experts: dense_experts,
            top_k,
            normalize: config.norm_topk_prob,
        }
    };

    let (shared_expert, shared_expert_gate) = if architecture == QwenArchitecture::Qwen2Moe {
        if config.shared_expert_intermediate_size.unwrap_or(0) == 0 {
            (None, None)
        } else {
            (
                Some(load_mlp_with_width(
                    &format!("{prefix}.shared_expert"),
                    core,
                    config.shared_expert_intermediate_size.unwrap_or(expert_width),
                    weights,
                    device,
                )?),
                Some({
                    let gate = load_linear(
                        &format!("{prefix}.shared_expert_gate"),
                        weights,
                        core,
                        device,
                    )?;
                    validate_linear_shape(
                        &format!("{prefix}.shared_expert_gate"),
                        &gate,
                        1,
                        core.hidden_size,
                    )?;
                    gate
                }),
            )
        }
    } else {
        (None, None)
    };

    Ok(QwenMoe { experts, shared_expert, shared_expert_gate })
}

fn take_gguf_experts(
    weights: &mut WeightMap,
    name: &str,
    expected_shape: &[usize],
) -> Result<std::sync::Arc<QTensor>> {
    let tensor = weights.gguf_weights.remove(name).ok_or_else(|| {
        if weights.weights.contains_key(name) {
            anyhow::anyhow!(
                "Qwen GGUF MoE tensor {name} is not quantized; grouped CUDA experts require Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, or Q8_0"
            )
        } else {
            anyhow::anyhow!("missing Qwen GGUF MoE tensor {name}")
        }
    })?;
    if tensor.shape().dims() != expected_shape {
        anyhow::bail!(
            "Qwen GGUF MoE tensor {name} has shape {:?}; expected {expected_shape:?}",
            tensor.shape().dims()
        );
    }
    if !matches!(
        tensor.dtype(),
        GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    ) {
        anyhow::bail!(
            "Qwen GGUF MoE tensor {name} uses {:?}; grouped CUDA experts support Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, and Q8_0",
            tensor.dtype()
        );
    }
    Ok(tensor)
}

fn take_tensor(weights: &mut WeightMap, name: &str, device: &Device) -> Result<Tensor> {
    let tensor = weights
        .weights
        .remove(name)
        .ok_or_else(|| anyhow::anyhow!("missing Qwen checkpoint tensor '{name}'"))?;
    if tensor.device().is_cpu() && !device.is_cpu() {
        tensor.to_device(device).map_err(Into::into)
    } else {
        Ok(tensor)
    }
}

fn has_linear(weights: &WeightMap, prefix: &str) -> bool {
    weights.weights.contains_key(&format!("{prefix}.weight"))
        || weights.weights.contains_key(&format!("{prefix}.qweight"))
        || weights.quantized.contains_key(&format!("{prefix}.weight"))
        || weights.gguf_weights.contains_key(&format!("{prefix}.weight"))
}

fn embedding_lookup(weight: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let (batch, tokens) = ids.dims2()?;
    let hidden = weight.dim(D::Minus1)?;
    let indices = ids.reshape((batch * tokens,))?;
    let indices =
        if indices.dtype() == DType::U32 { indices } else { indices.to_dtype(DType::U32)? };
    weight.index_select(&indices, 0)?.reshape((batch, tokens, hidden)).map_err(Into::into)
}

fn argmax(logits: &Tensor) -> Result<u32> {
    let values =
        logits.flatten_all()?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
    Ok(values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index as u32)
        .unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rllm_core::{config::TokenizerMode, dtype::DType as CoreDType};

    use super::*;

    fn qwen_json(architecture: &str, model_type: &str, moe: bool) -> String {
        let moe_fields = if moe {
            r#", "decoder_sparse_step": 1, "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "num_experts": 2, "num_experts_per_tok": 1, "norm_topk_prob": true"#
        } else {
            ""
        };
        format!(
            r#"{{
            "architectures": ["{architecture}"], "model_type": "{model_type}",
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 8, "hidden_act": "silu",
            "rms_norm_eps": 0.000001, "rope_theta": 10000.0,
            "max_position_embeddings": 32, "tie_word_embeddings": true{moe_fields}
        }}"#
        )
    }

    fn core(architecture: &str) -> ModelConfig {
        ModelConfig {
            model_id: "toy".into(),
            architecture: architecture.into(),
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 24,
            num_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            max_model_len: 32,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: CoreDType::F32,
            quantization: None,
            tokenizer_mode: TokenizerMode::Auto,
        }
    }

    fn weights(architecture: QwenArchitecture, moe: bool) -> Result<WeightMap> {
        let device = Device::Cpu;
        let mut values = HashMap::new();
        let mut add = |name: &str, shape: &[usize]| -> Result<()> {
            values.insert(name.to_string(), Tensor::zeros(shape, DType::F32, &device)?);
            Ok(())
        };
        add("model.embed_tokens.weight", &[32, 16])?;
        add("model.norm.weight", &[16])?;
        add("model.layers.0.input_layernorm.weight", &[16])?;
        add("model.layers.0.post_attention_layernorm.weight", &[16])?;
        add("model.layers.0.self_attn.q_proj.weight", &[16, 16])?;
        add("model.layers.0.self_attn.k_proj.weight", &[8, 16])?;
        add("model.layers.0.self_attn.v_proj.weight", &[8, 16])?;
        add("model.layers.0.self_attn.o_proj.weight", &[16, 16])?;
        if architecture.is_qwen3() {
            add("model.layers.0.self_attn.q_norm.weight", &[8])?;
            add("model.layers.0.self_attn.k_norm.weight", &[8])?;
        } else {
            add("model.layers.0.self_attn.q_proj.bias", &[16])?;
            add("model.layers.0.self_attn.k_proj.bias", &[8])?;
            add("model.layers.0.self_attn.v_proj.bias", &[8])?;
        }
        if moe {
            add("model.layers.0.mlp.gate.weight", &[2, 16])?;
            for expert in 0..2 {
                add(&format!("model.layers.0.mlp.experts.{expert}.gate_proj.weight"), &[8, 16])?;
                add(&format!("model.layers.0.mlp.experts.{expert}.up_proj.weight"), &[8, 16])?;
                add(&format!("model.layers.0.mlp.experts.{expert}.down_proj.weight"), &[16, 8])?;
            }
            if architecture == QwenArchitecture::Qwen2Moe {
                add("model.layers.0.mlp.shared_expert.gate_proj.weight", &[8, 16])?;
                add("model.layers.0.mlp.shared_expert.up_proj.weight", &[8, 16])?;
                add("model.layers.0.mlp.shared_expert.down_proj.weight", &[16, 8])?;
                add("model.layers.0.mlp.shared_expert_gate.weight", &[1, 16])?;
            }
        } else {
            add("model.layers.0.mlp.gate_proj.weight", &[24, 16])?;
            add("model.layers.0.mlp.up_proj.weight", &[24, 16])?;
            add("model.layers.0.mlp.down_proj.weight", &[16, 24])?;
        }
        Ok(WeightMap {
            weights: values,
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device,
        })
    }

    #[test]
    fn resolves_supported_architectures_and_rejects_hybrids() {
        assert_eq!(QwenArchitecture::resolve("qwen2").unwrap(), QwenArchitecture::Qwen2);
        assert_eq!(
            QwenArchitecture::resolve("Qwen3MoeForCausalLM").unwrap(),
            QwenArchitecture::Qwen3Moe
        );
        assert!(QwenArchitecture::resolve("Qwen3NextForCausalLM").is_err());
    }

    #[test]
    fn validates_qwen3_independent_head_dimension() {
        let json = qwen_json("Qwen3ForCausalLM", "qwen3", false)
            .replace("\"hidden_size\": 16", "\"hidden_size\": 12");
        assert!(QwenConfig::from_json(&json).is_ok());
    }

    #[test]
    fn rejects_sliding_window_and_unsupported_rope_scaling() {
        let sliding = qwen_json("Qwen2ForCausalLM", "qwen2", false).replace(
            "\"tie_word_embeddings\": true",
            "\"tie_word_embeddings\": true, \"use_sliding_window\": true",
        );
        assert!(QwenConfig::from_json(&sliding).is_err());
        for scaling in [
            r#"{"type":"longrope","factor":2.0}"#,
            r#"{"type":"yarn"}"#,
            r#"{"type":"yarn","factor":2.0,"original_max_position_embeddings":0}"#,
            r#"{"type":"yarn","factor":2.0,"beta_fast":1,"beta_slow":32}"#,
            r#"{"type":"yarn","factor":2.0,"attention_factor":1.0,"attn_factor":1.0}"#,
            r#"{"type":"yarn","factor":2.0,"mscale":0.7}"#,
            r#"{"type":"linear","factor":0.5}"#,
            r#"{"type":"linear","factor":2.0,"extra":1}"#,
        ] {
            let json = qwen_json("Qwen2ForCausalLM", "qwen2", false).replace(
                "\"tie_word_embeddings\": true",
                &format!("\"tie_word_embeddings\": true, \"rope_scaling\": {scaling}"),
            );
            assert!(QwenConfig::from_json(&json).is_err());
        }
    }

    #[test]
    fn accepts_linear_rope_scaling() -> Result<()> {
        let json = qwen_json("Qwen2ForCausalLM", "qwen2", false).replace(
            "\"tie_word_embeddings\": true",
            "\"tie_word_embeddings\": true, \"rope_scaling\": {\"rope_type\": \"linear\", \"factor\": 2.0}",
        );
        let config = QwenConfig::from_json(&json)?;
        assert_eq!(config.resolve_rope_scaling()?, QwenRopeScaling::Linear(2.0));
        let model = QwenForCausalLM::from_weights(
            core("Qwen2ForCausalLM"),
            config,
            weights(QwenArchitecture::Qwen2, false)?,
        )?;
        assert_eq!(model.generate(&[1, 2], 3)?.len(), 3);
        Ok(())
    }

    fn qwen_with_scaling(scaling: &str) -> Result<QwenConfig> {
        QwenConfig::from_json(&qwen_json("Qwen2ForCausalLM", "qwen2", false).replace(
            "\"tie_word_embeddings\": true",
            &format!("\"tie_word_embeddings\": true, \"rope_scaling\": {scaling}"),
        ))
    }

    fn yarn(config: &QwenConfig) -> Result<YarnScaling> {
        match config.resolve_rope_scaling()? {
            QwenRopeScaling::Yarn(yarn) => Ok(yarn),
            other => anyhow::bail!("expected YaRN, got {other:?}"),
        }
    }

    #[test]
    fn yarn_rope_scaling_resolves_defaults_and_attention_factors() -> Result<()> {
        let defaults = yarn(&qwen_with_scaling(r#"{"rope_type":"yarn","factor":4.0}"#)?)?;
        assert_eq!(defaults.original_max_position_embeddings, 32);
        assert_eq!((defaults.beta_fast, defaults.beta_slow), (32.0, 1.0));
        assert!((defaults.attention_factor - 1.138_629_436).abs() < 1e-8);
        // DeepSeek-R1-0528-Qwen3-8B cancels the default factor with `attn_factor`.
        let relative = yarn(&qwen_with_scaling(
            r#"{"rope_type":"yarn","factor":4.0,"attn_factor":0.8782488562869419}"#,
        )?)?;
        assert!((relative.attention_factor - 1.0).abs() < 1e-6);
        let absolute = yarn(&qwen_with_scaling(
            r#"{"type":"yarn","factor":4.0,"attention_factor":1.5,"beta_fast":16,"beta_slow":2}"#,
        )?)?;
        assert_eq!(absolute.attention_factor, 1.5);
        assert_eq!((absolute.beta_fast, absolute.beta_slow), (16.0, 2.0));
        Ok(())
    }

    #[test]
    fn yarn_model_generates_past_the_original_context() -> Result<()> {
        let config = qwen_with_scaling(
            r#"{"type":"yarn","factor":4.0,"original_max_position_embeddings":32}"#,
        )?;
        let model = QwenForCausalLM::from_weights(
            core("Qwen2ForCausalLM"),
            config,
            weights(QwenArchitecture::Qwen2, false)?,
        )?;
        let prompt = vec![1; 40];
        assert_eq!(model.generate(&prompt, 42)?.len(), 42);
        Ok(())
    }

    #[test]
    fn gguf_yarn_metadata_matches_hugging_face_fields() -> Result<()> {
        let mut metadata = HashMap::new();
        let mut set = |key: &str, value| metadata.insert(format!("qwen3.rope.{key}"), value);
        set("scaling.type", Value::String("yarn".into()));
        set("scaling.factor", Value::F32(4.0));
        set("scaling.original_context_length", Value::U32(32768));
        set("scaling.attn_factor", Value::F32(0.878_248_9));
        let mut config = qwen_with_scaling(r#"{"type":"linear","factor":1.0}"#)?;
        config.rope_scaling = gguf_rope_scaling(&metadata, "qwen3")?;
        let resolved = yarn(&config)?;
        assert_eq!((resolved.factor, resolved.original_max_position_embeddings), (4.0, 32768));
        assert!((resolved.attention_factor - 1.0).abs() < 1e-6);
        metadata.remove("qwen3.rope.scaling.factor");
        assert!(gguf_rope_scaling(&metadata, "qwen3").is_err());
        Ok(())
    }

    #[test]
    fn gguf_linear_rope_metadata_is_not_discarded() -> Result<()> {
        let mut metadata = HashMap::new();
        metadata.insert("qwen2.rope.scaling.type".into(), Value::String("linear".into()));
        metadata.insert("qwen2.rope.scaling.factor".into(), Value::F32(2.0));
        let scaling = gguf_rope_scaling(&metadata, "qwen2")?.unwrap();
        assert_eq!(scaling["type"], "linear");
        assert_eq!(scaling["factor"], 2.0);
        metadata.insert("qwen2.rope.scaling.type".into(), Value::String("longrope".into()));
        assert!(gguf_rope_scaling(&metadata, "qwen2").is_err());
        metadata.remove("qwen2.rope.scaling.type");
        assert!(gguf_rope_scaling(&metadata, "qwen2").is_err());
        metadata.remove("qwen2.rope.scaling.factor");
        metadata.insert("qwen2.rope.scale_linear".into(), Value::F32(4.0));
        assert_eq!(gguf_rope_scaling(&metadata, "qwen2")?.unwrap()["factor"], 4.0);
        Ok(())
    }

    #[test]
    fn dense_qwen2_and_qwen3_forward() -> Result<()> {
        for (name, model_type, architecture) in [
            ("Qwen2ForCausalLM", "qwen2", QwenArchitecture::Qwen2),
            ("Qwen3ForCausalLM", "qwen3", QwenArchitecture::Qwen3),
        ] {
            let qwen = QwenConfig::from_json(&qwen_json(name, model_type, false))?;
            let model =
                QwenForCausalLM::from_weights(core(name), qwen, weights(architecture, false)?)?;
            let input = Tensor::new(&[[1u32, 2]], &Device::Cpu)?;
            let mut cache = vec![None];
            let logits = model.forward(&input, &[0, 1], &mut cache, None)?;
            assert_eq!(logits.dims(), &[1, 2, 32]);
        }
        Ok(())
    }

    #[test]
    fn dense_qwen2_bf16_cpu_forward() -> Result<()> {
        let qwen = QwenConfig::from_json(&qwen_json("Qwen2ForCausalLM", "qwen2", false))?;
        let mut checkpoint = weights(QwenArchitecture::Qwen2, false)?;
        for tensor in checkpoint.weights.values_mut() {
            *tensor = tensor.to_dtype(DType::BF16)?;
        }
        let promoted = crate::loader::promote_cpu_weights_to_f32(&mut checkpoint)?;
        assert!((promoted > 0));
        let mut config = core("Qwen2ForCausalLM");
        config.dtype = CoreDType::F32;
        let model = QwenForCausalLM::from_weights(config, qwen, checkpoint)?;
        let input = Tensor::new(&[[1u32, 2]], &Device::Cpu)?;
        let mut cache = vec![None];
        let logits = model.forward(&input, &[0, 1], &mut cache, None)?;
        assert_eq!(logits.dims(), &[1, 2, 32]);
        assert_eq!(logits.dtype(), DType::F32);
        Ok(())
    }

    #[test]
    fn qwen2_and_qwen3_moe_forward() -> Result<()> {
        for (name, model_type, architecture) in [
            ("Qwen2MoeForCausalLM", "qwen2_moe", QwenArchitecture::Qwen2Moe),
            ("Qwen3MoeForCausalLM", "qwen3_moe", QwenArchitecture::Qwen3Moe),
        ] {
            let qwen = QwenConfig::from_json(&qwen_json(name, model_type, true))?;
            let model =
                QwenForCausalLM::from_weights(core(name), qwen, weights(architecture, true)?)?;
            let input = Tensor::new(&[[1u32]], &Device::Cpu)?;
            let mut cache = vec![None];
            let logits = model.forward(&input, &[0], &mut cache, None)?;
            assert_eq!(logits.dims(), &[1, 1, 32]);
        }
        Ok(())
    }

    #[test]
    fn qwen2_moe_loads_packed_expert_projection() -> Result<()> {
        let device = Device::Cpu;
        let qwen = QwenConfig::from_json(&qwen_json("Qwen2MoeForCausalLM", "qwen2_moe", true))?;
        let mut config = core("Qwen2MoeForCausalLM");
        config.quantization = Some(rllm_core::config::QuantizationConfig {
            kind: rllm_core::config::QuantizationKind::GPTQ,
            bits: Some(4),
            group_size: Some(16),
        });
        let mut checkpoint = weights(QwenArchitecture::Qwen2Moe, true)?;
        let prefix = "model.layers.0.mlp.experts.0.gate_proj";
        checkpoint.weights.remove(&format!("{prefix}.weight"));
        // GPTQ packs eight input channels per int32. This projection is
        // 16 -> 8, so the packed shapes are [2, 8] and [1, 1].
        checkpoint
            .weights
            .insert(format!("{prefix}.qweight"), Tensor::zeros((2, 8), DType::I32, &device)?);
        checkpoint
            .weights
            .insert(format!("{prefix}.qzeros"), Tensor::zeros((1, 1), DType::I32, &device)?);
        checkpoint
            .weights
            .insert(format!("{prefix}.scales"), Tensor::ones((1, 8), DType::F16, &device)?);

        let model = QwenForCausalLM::from_weights(config, qwen, checkpoint)?;
        assert!(model.quantized_layer_count() >= 1);
        let input = Tensor::new(&[[1u32]], &device)?;
        let mut cache = vec![None];
        let logits = model.forward(&input, &[0], &mut cache, None)?;
        assert_eq!(logits.dims(), &[1, 1, 32]);
        Ok(())
    }

    #[test]
    fn lora_adapter_changes_dense_qwen_forward_output() -> Result<()> {
        use crate::lora::{LoadedLoraAdapter, LoraBatchMeta, LoraWeights};

        let device = Device::Cpu;
        let config = core("Qwen2ForCausalLM");
        let qwen = QwenConfig::from_json(&qwen_json("Qwen2ForCausalLM", "qwen2", false))?;
        let mut checkpoint = weights(QwenArchitecture::Qwen2, false)?;
        // Use stable, varied values so the output-change assertion cannot
        // become flaky from a random base or adapter landing near zero.
        let mut names = checkpoint.weights.keys().cloned().collect::<Vec<_>>();
        names.sort();
        for (ordinal, name) in names.into_iter().enumerate() {
            let tensor = checkpoint.weights.get(&name).expect("listed checkpoint tensor");
            let numel = tensor.dims().iter().product::<usize>();
            let shape = tensor.dims().to_vec();
            let values = if name.ends_with("norm.weight") {
                (0..numel).map(|i| 0.9 + (i % 7) as f32 * 0.02).collect::<Vec<_>>()
            } else {
                (0..numel)
                    .map(|i| {
                        let phase = (ordinal * 17 + i * 11) as f32 * 0.13;
                        phase.sin() * 0.1
                    })
                    .collect::<Vec<_>>()
            };
            checkpoint.weights.insert(name, Tensor::from_vec(values, shape, &device)?);
        }
        let model = QwenForCausalLM::from_weights(config.clone(), qwen, checkpoint)?;

        let input = Tensor::new(&[[1u32, 2]], &device)?;
        let mut base_cache = vec![None];
        let base_logits = model.forward(&input, &[0, 1], &mut base_cache, None)?;

        let rank = 4;
        let hidden = config.hidden_size;
        let q_out = config.num_attention_heads * config.head_dim;
        let mut modules = HashMap::new();
        let lora_a =
            (0..rank * hidden).map(|i| ((i * 7 % 13) as f32 - 6.0) / 10.0).collect::<Vec<_>>();
        let lora_b =
            (0..q_out * rank).map(|i| ((i * 5 % 11) as f32 - 5.0) / 8.0).collect::<Vec<_>>();
        modules.insert(
            (0, "q_proj".to_string()),
            LoraWeights {
                a: Tensor::from_vec(lora_a, (rank, hidden), &device)?,
                b: Tensor::from_vec(lora_b, (q_out, rank), &device)?,
                scale: 10.0,
            },
        );
        let adapter = LoadedLoraAdapter {
            config: rllm_core::optimizations::LoraAdapterConfig {
                adapter_id: "test-adapter".into(),
                path: "/tmp/test-adapter".into(),
                rank,
                alpha: (rank as f64 * 10.0) as usize,
                target_modules: vec!["q_proj".into()],
            },
            modules,
        };
        let lora_meta = LoraBatchMeta::single(adapter);

        let mut lora_cache = vec![None];
        let lora_logits = model.forward(&input, &[0, 1], &mut lora_cache, Some(&lora_meta))?;

        assert_eq!(lora_logits.dims(), base_logits.dims());
        let base_vals = base_logits.flatten_all()?.to_vec1::<f32>()?;
        let lora_vals = lora_logits.flatten_all()?.to_vec1::<f32>()?;
        let max_diff = base_vals
            .iter()
            .zip(lora_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "LoRA adapter should perceptibly change the dense Qwen output");
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod gguf_moe_cuda_tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn grouped_kernels_match_dequantized_reference() -> Result<()> {
        const HIDDEN: usize = 256;
        const EXPERT_WIDTH: usize = 256;
        const EXPERTS: usize = 2;

        let device = Device::new_cuda(0)?;
        let make_weight = |phase: f32| -> Result<Tensor> {
            let values = (0..EXPERTS * EXPERT_WIDTH * HIDDEN)
                .map(|index| ((index as f32 * 0.013 + phase).sin()) * 0.02)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (EXPERTS, EXPERT_WIDTH, HIDDEN), &Device::Cpu)
                .map_err(Into::into)
        };
        let gate_cpu = make_weight(0.0)?;
        let up_cpu = make_weight(0.7)?;
        let down_cpu = make_weight(1.3)?;
        let gate_experts = Arc::new(QTensor::quantize_onto(&gate_cpu, GgmlDType::Q8_0, &device)?);
        let up_experts = Arc::new(QTensor::quantize_onto(&up_cpu, GgmlDType::Q8_0, &device)?);
        let down_experts = Arc::new(QTensor::quantize_onto(&down_cpu, GgmlDType::Q8_0, &device)?);

        let mut router_values = vec![0f32; EXPERTS * HIDDEN];
        router_values[0] = 1.0;
        router_values[HIDDEN] = -1.0;
        let router = Tensor::from_vec(router_values, (EXPERTS, HIDDEN), &device)?;
        let fused = FusedMoeGGUF {
            gate: candle_nn::Linear::new(router, None),
            gate_experts: Arc::clone(&gate_experts),
            up_experts: Arc::clone(&up_experts),
            down_experts: Arc::clone(&down_experts),
            act: candle_nn::Activation::Silu,
            norm_topk_prob: true,
            num_experts_per_tok: 1,
            dtype: DType::F16,
        };

        for tokens in [2usize, 65] {
            let mut input_values = vec![0f32; tokens * HIDDEN];
            for token in 0..tokens {
                input_values[token * HIDDEN] = if token % 2 == 0 { 1.0 } else { -1.0 };
                for column in 1..HIDDEN {
                    input_values[token * HIDDEN + column] =
                        ((token * HIDDEN + column) as f32 * 0.007).cos() * 0.1;
                }
            }
            let input = Tensor::from_vec(input_values, (1, tokens, HIDDEN), &device)?;
            let actual = fused.forward(&input, tokens > 64)?;

            let gate = gate_experts.dequantize(&device)?;
            let up = up_experts.dequantize(&device)?;
            let down = down_experts.dequantize(&device)?;
            let flat = input.reshape((tokens, HIDDEN))?;
            let mut reference_tokens = Vec::with_capacity(tokens);
            for token in 0..tokens {
                let expert = token % EXPERTS;
                let x = flat.narrow(0, token, 1)?;
                let gate_w = gate.narrow(0, expert, 1)?.squeeze(0)?;
                let up_w = up.narrow(0, expert, 1)?.squeeze(0)?;
                let down_w = down.narrow(0, expert, 1)?.squeeze(0)?;
                let activated =
                    x.matmul(&gate_w.t()?)?.silu()?.broadcast_mul(&x.matmul(&up_w.t()?)?)?;
                reference_tokens.push(activated.matmul(&down_w.t()?)?);
            }
            let references = reference_tokens.iter().collect::<Vec<_>>();
            let reference = Tensor::cat(&references, 0)?.reshape((1, tokens, HIDDEN))?;
            let max_error = (actual - reference)?.abs()?.max_all()?.to_vec0::<f32>()?;
            assert!(max_error < 2e-3, "grouped GGUF MoE max error {max_error} for {tokens} tokens");
        }
        Ok(())
    }
}
