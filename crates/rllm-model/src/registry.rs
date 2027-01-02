use std::collections::HashMap;

use anyhow::Result;
#[cfg(feature = "candle-backend")]
use candle_core::Tensor;
use rllm_core::config::ModelConfig;

#[cfg(feature = "candle-backend")]
pub trait Model: Send + Sync {
    fn config(&self) -> &ModelConfig;

    fn quantized_layer_count(&self) -> usize {
        0
    }

    /// Legacy forward pass using per-request Candle KV cache tensors.
    ///
    /// `lora` is `None` for the base model, or carries one adapter's
    /// weights to apply on top of every target `Linear` in the model (see
    /// [`crate::lora::LoraBatchMeta`]). CPU-reference scope: one adapter
    /// per call, matching this path's one-request-at-a-time caller.
    fn forward(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor>;

    /// Paged forward pass using global GPU KV cache and PagedAttention kernels.
    ///
    /// Uses `GpuKVCache` for block-addressed K/V storage and `AttentionMetadata`
    /// for batched attention computation. Falls back to `forward()` when CUDA
    /// is not available. Returns logits for `attn_meta.logit_positions` only.
    fn forward_paged(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        attn_meta: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        // Default: fall back to legacy forward (no paged attention).
        // Models that support PagedAttention should override this.
        let _ = gpu_kv_cache;
        let mut kv_cache: Vec<Option<(Tensor, Tensor)>> = vec![None; self.config().num_layers];
        let logits = self.forward(input_ids, positions, &mut kv_cache, lora)?;
        Ok(crate::layers::select_logit_positions(logits, attn_meta)?)
    }

    /// Decode-only paged forward pass using pre-allocated, address-stable
    /// device buffers for `input_ids`, `positions`, and attention metadata.
    ///
    /// Models that support capture-safe decode override this method;
    /// unsupported architectures fail closed with an error.
    fn forward_paged_graph_decode(
        &self,
        _input_ids: &Tensor,
        _positions_dev: &Tensor,
        _gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        _device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<Tensor> {
        anyhow::bail!(
            "CUDA graph decode is unsupported for architecture {}",
            self.config().architecture
        )
    }
}

#[cfg(not(feature = "candle-backend"))]
pub trait Model: Send + Sync {
    fn config(&self) -> &ModelConfig;

    fn quantized_layer_count(&self) -> usize {
        0
    }
}

#[cfg(feature = "candle-backend")]
pub trait CausalLM: Model {
    fn generate(&self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>>;
}

#[cfg(not(feature = "candle-backend"))]
pub trait CausalLM: Model {}

pub type ModelFactory = fn(&ModelConfig) -> Result<Box<dyn CausalLM>>;

pub struct ModelRegistry {
    factories: HashMap<String, ModelFactory>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self { factories: HashMap::new() }
    }

    pub fn register(&mut self, architecture: &str, factory: ModelFactory) {
        self.factories.insert(architecture.to_string(), factory);
    }

    pub fn create(&self, architecture: &str, config: &ModelConfig) -> Result<Box<dyn CausalLM>> {
        let factory = self
            .factories
            .get(architecture)
            .ok_or_else(|| anyhow::anyhow!("unsupported architecture: {architecture}"))?;
        factory(config)
    }

    pub fn default_registry() -> Self {
        let mut reg = Self::new();
        #[cfg(feature = "candle-backend")]
        {
            reg.register("LlamaForCausalLM", crate::llama::LlamaForCausalLM::factory);
            reg.register("MistralForCausalLM", crate::llama::LlamaForCausalLM::factory);
            reg.register("DeepseekForCausalLM", crate::llama::LlamaForCausalLM::factory);
            reg.register("DeepseekV2ForCausalLM", crate::deepseek::DeepseekForCausalLM::factory);
            reg.register("DeepseekV3ForCausalLM", crate::deepseek::DeepseekForCausalLM::factory);
            reg.register("DeepseekR1ForCausalLM", crate::deepseek::DeepseekForCausalLM::factory);
            reg.register("Qwen2ForCausalLM", crate::qwen::QwenForCausalLM::factory);
            reg.register("Qwen2MoeForCausalLM", crate::qwen::QwenForCausalLM::factory);
            reg.register("Qwen3ForCausalLM", crate::qwen::QwenForCausalLM::factory);
            reg.register("Qwen3MoeForCausalLM", crate::qwen::QwenForCausalLM::factory);
        }
        reg
    }
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}
