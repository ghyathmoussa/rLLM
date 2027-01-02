use std::collections::HashMap;
#[cfg(feature = "candle-backend")]
use std::collections::VecDeque;

use anyhow::Result;
use rllm_cache::spec::{KVCacheConfig, KVCacheSpec};
use rllm_core::{config::ModelConfig, ids::RequestId};
use rllm_kernels::cache_ops::GpuKVCache;
#[cfg(feature = "candle-backend")]
use rllm_model::ModelRunner as CandleModelRunner;
use rllm_sampling::Sampler;
use rllm_tensor::Device;

use crate::model_runner::ModelRunner;

const DEFAULT_GPU_MEMORY: usize = 4 * 1024 * 1024 * 1024; // 4 GiB

/// Device worker: owns the model runner, GPU KV cache, and device resources.
///
/// In a single-GPU setup, there is one worker. In a tensor-parallel setup,
/// each GPU rank gets its own worker.
pub struct Worker {
    pub id: u32,
    #[allow(dead_code)]
    model_config: ModelConfig,
    device: Device,
    #[allow(dead_code)]
    block_size: usize,
    model_runner: ModelRunner,
    cache_config: Option<KVCacheConfig>,
    sampler: Option<Sampler>,
    #[cfg(feature = "candle-backend")]
    candle_model: Option<CandleModelRunner>,
    /// Global GPU KV cache for PagedAttention.
    /// Allocated during `initialize_kv_cache()` when CUDA is available.
    gpu_kv_cache: Option<GpuKVCache>,
    /// Monotonic generation incremented whenever KV cache ownership changes
    /// (initialized/reallocated or released by sleep).
    kv_cache_generation: u64,
    /// CUDA graph replay/capture manager.
    pub cuda_graphs: crate::model_runner::CudaGraphCapture,
    /// Conservative opt-in gate for serving-level CUDA decode graph capture
    /// and replay (disabled by default; enable via `RLLM_CUDA_GRAPHS=1` or
    /// [`Self::set_cuda_graph_replay_enabled`]).
    cuda_graph_replay_enabled: bool,
    /// Loaded LoRA adapters, by adapter id. CPU-held; see
    /// `load_lora_adapter`/`unload_lora_adapter`.
    #[cfg(feature = "candle-backend")]
    lora_adapters: HashMap<String, std::sync::Arc<rllm_model::lora::LoadedLoraAdapter>>,
    #[cfg(feature = "candle-backend")]
    lora_adapter_paths: HashMap<String, std::path::PathBuf>,
    #[cfg(feature = "candle-backend")]
    lora_fingerprints: HashMap<String, [u8; 32]>,
    #[cfg(feature = "candle-backend")]
    lora_generations: HashMap<String, u64>,
    #[cfg(feature = "candle-backend")]
    next_lora_generation: u64,
    #[cfg(feature = "candle-backend")]
    lora_cpu_lru: VecDeque<String>,
    #[cfg(feature = "candle-backend")]
    lora_gpu_adapters: HashMap<String, std::sync::Arc<rllm_model::lora::LoadedLoraAdapter>>,
    #[cfg(feature = "candle-backend")]
    lora_gpu_lru: VecDeque<String>,
    /// Per-request LoRA adapter assignment, set by the executor before
    /// calling `execute_model_step`/`forward_paged_batch`.
    request_lora: HashMap<RequestId, String>,
    max_lora_rank: Option<usize>,
    max_loras: usize,
    max_cpu_loras: usize,
    int8_calibration_tokens: Option<Vec<u32>>,
    /// Calibrated scales, applied when the INT8 KV cache is allocated.
    int8_kv_scales: Option<Vec<crate::calibration::LayerScales>>,
}

impl Worker {
    pub fn new(id: u32, model_config: ModelConfig, device: Device, block_size: usize) -> Self {
        let model_runner = ModelRunner::new(model_config.clone(), block_size);
        Self {
            id,
            model_config,
            device,
            block_size,
            model_runner,
            cache_config: None,
            sampler: None,
            #[cfg(feature = "candle-backend")]
            candle_model: None,
            gpu_kv_cache: None,
            kv_cache_generation: 0,
            cuda_graphs: crate::model_runner::CudaGraphCapture::new(),
            cuda_graph_replay_enabled: cuda_graphs_env_enabled(),
            #[cfg(feature = "candle-backend")]
            lora_adapters: HashMap::new(),
            #[cfg(feature = "candle-backend")]
            lora_adapter_paths: HashMap::new(),
            #[cfg(feature = "candle-backend")]
            lora_fingerprints: HashMap::new(),
            #[cfg(feature = "candle-backend")]
            lora_generations: HashMap::new(),
            #[cfg(feature = "candle-backend")]
            next_lora_generation: 1,
            #[cfg(feature = "candle-backend")]
            lora_cpu_lru: VecDeque::new(),
            #[cfg(feature = "candle-backend")]
            lora_gpu_adapters: HashMap::new(),
            #[cfg(feature = "candle-backend")]
            lora_gpu_lru: VecDeque::new(),
            request_lora: HashMap::new(),
            max_lora_rank: None,
            max_loras: 1,
            max_cpu_loras: 8,
            int8_calibration_tokens: None,
            int8_kv_scales: None,
        }
    }

    pub fn set_max_lora_rank(&mut self, rank: usize) {
        self.max_lora_rank = Some(rank);
    }

    /// Set representative token IDs used by INT8 KV-cache calibration.
    pub fn set_int8_calibration_tokens(&mut self, tokens: Vec<u32>) -> Result<()> {
        crate::calibration::validate_calibration_tokens(
            &tokens,
            self.model_config.vocab_size,
            self.model_config.max_model_len,
        )?;
        self.int8_calibration_tokens = Some(tokens);
        Ok(())
    }

    pub fn int8_calibration_tokens(&self) -> Option<&[u32]> {
        self.int8_calibration_tokens.as_deref()
    }
    pub fn set_lora_limits(
        &mut self,
        max_loras: usize,
        max_lora_rank: usize,
        max_cpu_loras: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            max_loras > 0 && max_lora_rank > 0 && max_cpu_loras > 0,
            "LoRA limits must be positive"
        );
        anyhow::ensure!(max_cpu_loras >= max_loras, "max_cpu_loras must be at least max_loras");
        self.max_loras = max_loras;
        self.max_cpu_loras = max_cpu_loras;
        self.max_lora_rank = Some(max_lora_rank);
        Ok(())
    }
    /// Whether this worker reads and writes the shared paged KV cache. When
    /// false, each request keeps its own eager Candle KV tensors.
    pub fn uses_paged_attention(&self) -> bool {
        // Native DeepSeek MLA has no eager serving path on CUDA.
        let always_paged = matches!(
            self.model_config.architecture.as_str(),
            "DeepseekV2ForCausalLM" | "DeepseekV3ForCausalLM" | "DeepseekR1ForCausalLM"
        );
        self.device.is_cuda() && (always_paged || rllm_model::layers::paged_attention_enabled())
    }
    /// Validates and registers a PEFT adapter. Adapter weights are held in a
    /// bounded CPU LRU and copied to a bounded execution-device LRU on demand.
    #[cfg(feature = "candle-backend")]
    pub fn load_lora_adapter(&mut self, adapter_id: &str, dir: &std::path::Path) -> Result<()> {
        anyhow::ensure!(!self.lora_adapter_paths.contains_key(adapter_id), "duplicate adapter");
        let fingerprint = Self::adapter_fingerprint(dir)?;
        let adapter =
            rllm_model::lora::LoadedLoraAdapter::load(adapter_id, dir, &candle_core::Device::Cpu)?;
        anyhow::ensure!(
            fingerprint == Self::adapter_fingerprint(dir)?,
            "adapter files changed while registering {adapter_id}"
        );
        anyhow::ensure!(
            adapter.config.rank <= self.max_lora_rank.unwrap_or(usize::MAX),
            "adapter rank exceeds maximum"
        );
        let cfg = self.model_config();
        anyhow::ensure!(
            matches!(
                cfg.architecture.as_str(),
                "LlamaForCausalLM"
                    | "MistralForCausalLM"
                    | "Qwen2ForCausalLM"
                    | "Qwen3ForCausalLM"
                    | "llama"
                    | "mistral"
                    | "qwen2"
                    | "qwen3"
            ),
            "LoRA is unsupported for {}",
            cfg.architecture
        );
        let rank = adapter.config.rank;
        anyhow::ensure!(rank > 0 && !adapter.modules.is_empty(), "empty or rank-zero adapter");
        let hidden = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim;
        for ((layer, name), weights) in &adapter.modules {
            let (input, output) = match name.as_str() {
                "q_proj" => (hidden, q),
                "k_proj" | "v_proj" => (hidden, cfg.num_kv_heads * cfg.head_dim),
                "o_proj" => (q, hidden),
                "gate_proj" | "up_proj" => (hidden, cfg.intermediate_size),
                "down_proj" => (cfg.intermediate_size, hidden),
                _ => anyhow::bail!("unsupported projection {name}"),
            };
            anyhow::ensure!(
                *layer < cfg.num_layers
                    && weights.a.dims() == [rank, input]
                    && weights.b.dims() == [output, rank],
                "incompatible adapter weights for layer {layer} {name}"
            );
        }
        anyhow::ensure!(
            self.evictable_cpu_adapter().is_some() || self.lora_adapters.len() < self.max_cpu_loras,
            "all CPU LoRA cache entries are active; increase max_cpu_loras or wait for requests to finish"
        );
        self.lora_adapter_paths.insert(adapter_id.to_string(), dir.to_path_buf());
        self.lora_fingerprints.insert(adapter_id.to_string(), fingerprint);
        self.lora_generations.insert(adapter_id.to_string(), self.next_lora_generation);
        self.next_lora_generation = self.next_lora_generation.wrapping_add(1).max(1);
        self.lora_adapters.insert(adapter_id.to_string(), std::sync::Arc::new(adapter));
        self.touch_cpu_lora(adapter_id);
        self.trim_cpu_lora_cache();
        self.invalidate_cuda_graphs("lora_adapter_loaded");
        Ok(())
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn load_lora_adapter(&mut self, _adapter_id: &str, _dir: &std::path::Path) -> Result<()> {
        anyhow::bail!("LoRA loading requires the candle-backend feature")
    }

    /// Unregisters a loaded LoRA adapter. In-use adapters cannot be removed.
    #[cfg(feature = "candle-backend")]
    pub fn unload_lora_adapter(&mut self, adapter_id: &str) -> bool {
        if self.request_lora.values().any(|id| id == adapter_id) {
            return false;
        }
        let removed = self.lora_adapter_paths.remove(adapter_id).is_some();
        self.lora_fingerprints.remove(adapter_id);
        self.lora_generations.remove(adapter_id);
        self.lora_adapters.remove(adapter_id);
        self.lora_gpu_adapters.remove(adapter_id);
        self.lora_cpu_lru.retain(|id| id != adapter_id);
        self.lora_gpu_lru.retain(|id| id != adapter_id);
        if removed {
            self.invalidate_cuda_graphs("lora_adapter_unloaded");
        }
        removed
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn unload_lora_adapter(&mut self, _adapter_id: &str) -> bool {
        false
    }

    /// Lists the ids of all currently loaded LoRA adapters.
    #[cfg(feature = "candle-backend")]
    pub fn loaded_lora_adapter_ids(&self) -> Vec<String> {
        self.lora_adapter_paths.keys().cloned().collect()
    }

    #[cfg(feature = "candle-backend")]
    pub fn lora_cache_namespace(&self, adapter_id: &str) -> Option<String> {
        self.lora_generations.get(adapter_id).map(|generation| format!("{adapter_id}@{generation}"))
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn lora_cache_namespace(&self, _adapter_id: &str) -> Option<String> {
        None
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn loaded_lora_adapter_ids(&self) -> Vec<String> {
        Vec::new()
    }

    /// Assigns a request to serve with a specific LoRA adapter's weights on
    /// every subsequent `execute_model_step`/`forward_paged_batch` call,
    /// until the request is removed. The adapter must already be loaded via
    /// `load_lora_adapter`; an unknown id is rejected rather than silently
    /// falling back to the base model, since serving the wrong weights for
    /// a request is a correctness bug, not a degraded-but-safe fallback.
    pub fn set_request_lora_adapter(
        &mut self,
        request_id: RequestId,
        adapter_id: String,
    ) -> Result<()> {
        #[cfg(feature = "candle-backend")]
        if !self.lora_adapter_paths.contains_key(&adapter_id) {
            anyhow::bail!("LoRA adapter {adapter_id:?} is not loaded");
        }
        let changed =
            self.request_lora.get(&request_id).map(String::as_str) != Some(adapter_id.as_str());
        if changed {
            self.request_lora.insert(request_id, adapter_id);
            self.invalidate_cuda_graphs("lora_request_slot_changed");
        }
        Ok(())
    }

    /// Removes a request's LoRA adapter assignment, if any (the request
    /// will be served with the base model from then on).
    pub fn clear_request_lora_adapter(&mut self, request_id: &RequestId) {
        if self.request_lora.remove(request_id).is_some() {
            self.invalidate_cuda_graphs("lora_request_slot_cleared");
        }
    }

    /// Whether any sequence in `batch` currently has a LoRA adapter assigned.
    pub fn batch_has_active_lora(&self, batch: &crate::batch::InputBatch) -> bool {
        batch.request_ids.iter().any(|rid| self.request_lora.contains_key(rid))
    }

    /// Monotonic generation incremented when the worker's KV cache is
    /// initialized, reallocated, or released by sleep.
    pub fn kv_cache_generation(&self) -> u64 {
        self.kv_cache_generation
    }

    /// Whether opt-in serving-level CUDA decode graph capture/replay is enabled.
    pub fn cuda_graph_replay_enabled(&self) -> bool {
        self.cuda_graph_replay_enabled
    }

    /// Enable or disable opt-in serving-level CUDA decode graph capture/replay.
    /// Disabling invalidates any captured graphs so stale handles are released.
    pub fn set_cuda_graph_replay_enabled(&mut self, enabled: bool) {
        if self.cuda_graph_replay_enabled && !enabled {
            self.invalidate_cuda_graphs("cuda_graph_replay_disabled");
        }
        self.cuda_graph_replay_enabled = enabled;
    }

    /// Check whether the worker's model architecture, quantization, and dtype
    /// are supported for capture-safe CUDA decode graphs.
    pub fn check_cuda_graph_model_support(
        &self,
    ) -> std::result::Result<(), crate::model_runner::CudaGraphFallbackReason> {
        use crate::model_runner::CudaGraphFallbackReason;
        let arch_supported = matches!(
            self.model_config.architecture.as_str(),
            "LlamaForCausalLM"
                | "MistralForCausalLM"
                | "DeepseekForCausalLM"
                | "Qwen2ForCausalLM"
                | "Qwen3ForCausalLM"
        );
        if !arch_supported {
            return Err(CudaGraphFallbackReason::UnsupportedArchitecture);
        }
        if self.model_config.quantization.is_some() || self.quantized_layer_count() > 0 {
            return Err(CudaGraphFallbackReason::UnsupportedQuantization);
        }
        let dtype_supported = matches!(
            self.model_config.dtype,
            rllm_core::dtype::DType::F16
                | rllm_core::dtype::DType::BF16
                | rllm_core::dtype::DType::F32
        );
        if !dtype_supported {
            return Err(CudaGraphFallbackReason::UnsupportedDtype);
        }
        Ok(())
    }

    /// Conservatively check whether `batch` could be eligible for CUDA decode
    /// graph replay given current worker batch/lifecycle state (active LoRA,
    /// preemption, prefix-cache transitions, and KV cache generation).
    pub fn check_cuda_graph_decode_eligibility(
        &self,
        batch: &crate::batch::InputBatch,
    ) -> std::result::Result<(), crate::model_runner::CudaGraphFallbackReason> {
        let ctx = crate::model_runner::CudaGraphDecodeContext {
            has_active_lora: self.batch_has_active_lora(batch),
            has_preemption: self.model_runner.last_step_had_preemption(),
            has_prefix_cache_transition: self.model_runner.last_step_had_prefix_cache_transition(),
            kv_cache_generation: Some(self.kv_cache_generation),
        };
        self.cuda_graphs.check_decode_batch_eligibility_with_context(batch, ctx)?;
        if !self.cuda_graph_replay_enabled {
            return Err(crate::model_runner::CudaGraphFallbackReason::Disabled);
        }
        Ok(())
    }

    /// Full serving eligibility check for opt-in CUDA decode graph replay:
    /// requires explicit opt-in, CUDA build, loaded model, paged attention
    /// with allocated GPU KV cache, supported architecture/dtype/unquantized
    /// weights, non-default capture-capable CUDA stream, and eligible batch.
    pub fn check_cuda_graph_serving_eligibility(
        &self,
        batch: &crate::batch::InputBatch,
    ) -> std::result::Result<(), crate::model_runner::CudaGraphFallbackReason> {
        use crate::model_runner::CudaGraphFallbackReason;
        if !self.cuda_graph_replay_enabled {
            return Err(CudaGraphFallbackReason::Disabled);
        }
        if !cfg!(all(has_cuda, feature = "candle-backend")) {
            return Err(CudaGraphFallbackReason::CudaFeatureDisabled);
        }
        if !self.has_loaded_model() {
            return Err(CudaGraphFallbackReason::ModelNotLoaded);
        }
        if !self.uses_paged_attention() || self.gpu_kv_cache.is_none() {
            return Err(CudaGraphFallbackReason::PagedAttentionDisabled);
        }
        self.check_cuda_graph_model_support()?;
        #[cfg(feature = "candle-backend")]
        if !self
            .candle_model
            .as_ref()
            .is_some_and(CandleModelRunner::is_capture_capable_cuda_stream)
        {
            return Err(CudaGraphFallbackReason::UnsupportedStream);
        }
        self.check_cuda_graph_decode_eligibility(batch)
    }

    fn invalidate_cuda_graphs(&mut self, reason: &'static str) {
        tracing::debug!(worker_id = self.id, reason, "Invalidating CUDA graphs");
        self.cuda_graphs.clear_all();
    }

    #[cfg(feature = "candle-backend")]
    fn lora_batch_meta_for(
        &mut self,
        request_id: &RequestId,
    ) -> Option<std::sync::Arc<rllm_model::lora::LoadedLoraAdapter>> {
        let adapter_id = self.request_lora.get(request_id)?.clone();
        self.adapter_for_execution(&adapter_id).ok()
    }

    /// Construct token-level LoRA routing for the flattened request order
    /// used by `InputBatch` and paged attention.
    #[cfg(feature = "candle-backend")]
    pub fn lora_batch_meta_for_batch(
        &mut self,
        request_ids: &[RequestId],
        tokens_per_seq: &[usize],
    ) -> Result<rllm_model::lora::LoraBatchMeta> {
        anyhow::ensure!(
            request_ids.len() == tokens_per_seq.len(),
            "LoRA batch sequence metadata mismatch"
        );
        let mut adapter_ids = Vec::new();
        let mut adapter_slots = HashMap::new();
        let mut token_slots = Vec::with_capacity(tokens_per_seq.iter().sum());
        for (&request_id, &token_count) in request_ids.iter().zip(tokens_per_seq) {
            let slot = if let Some(adapter_id) = self.request_lora.get(&request_id).cloned() {
                let slot = if let Some(&slot) = adapter_slots.get(&adapter_id) {
                    slot
                } else {
                    let slot = adapter_ids.len();
                    adapter_slots.insert(adapter_id.clone(), slot);
                    adapter_ids.push(self.adapter_for_execution(&adapter_id)?);
                    slot
                };
                Some(slot)
            } else {
                None
            };
            token_slots.extend(std::iter::repeat_n(slot, token_count));
        }
        anyhow::ensure!(
            adapter_ids.len() <= self.max_loras,
            "batch has {} LoRA adapters, max_loras is {}",
            adapter_ids.len(),
            self.max_loras
        );
        if adapter_ids.is_empty() {
            Ok(rllm_model::lora::LoraBatchMeta::none())
        } else {
            Ok(rllm_model::lora::LoraBatchMeta::mixed(adapter_ids, token_slots))
        }
    }

    #[cfg(feature = "candle-backend")]
    fn touch_cpu_lora(&mut self, adapter_id: &str) {
        self.lora_cpu_lru.retain(|id| id != adapter_id);
        self.lora_cpu_lru.push_back(adapter_id.to_string());
    }

    #[cfg(feature = "candle-backend")]
    fn evictable_cpu_adapter(&self) -> Option<String> {
        self.lora_cpu_lru.front().cloned()
    }

    #[cfg(feature = "candle-backend")]
    fn trim_cpu_lora_cache(&mut self) {
        while self.lora_adapters.len() > self.max_cpu_loras {
            let Some(id) = self.evictable_cpu_adapter() else { break };
            self.lora_adapters.remove(&id);
            self.lora_cpu_lru.retain(|entry| entry != &id);
        }
    }

    #[cfg(feature = "candle-backend")]
    fn adapter_for_execution(
        &mut self,
        adapter_id: &str,
    ) -> Result<std::sync::Arc<rllm_model::lora::LoadedLoraAdapter>> {
        if !self.lora_adapter_paths.contains_key(adapter_id) {
            anyhow::bail!("LoRA adapter {adapter_id:?} is not loaded");
        }
        if let Some(adapter) = self.lora_gpu_adapters.get(adapter_id).cloned() {
            self.lora_gpu_lru.retain(|id| id != adapter_id);
            self.lora_gpu_lru.push_back(adapter_id.to_string());
            return Ok(adapter);
        }
        let cpu_adapter = if let Some(adapter) = self.lora_adapters.get(adapter_id).cloned() {
            adapter
        } else {
            let path = self.lora_adapter_paths[adapter_id].clone();
            anyhow::ensure!(
                self.lora_fingerprints.get(adapter_id).copied()
                    == Some(Self::adapter_fingerprint(&path)?),
                "adapter files changed after registration for {adapter_id}; unload and reload it to create a new cache generation"
            );
            let adapter = std::sync::Arc::new(rllm_model::lora::LoadedLoraAdapter::load(
                adapter_id,
                &path,
                &candle_core::Device::Cpu,
            )?);
            self.lora_adapters.insert(adapter_id.to_string(), adapter.clone());
            self.touch_cpu_lora(adapter_id);
            self.trim_cpu_lora_cache();
            adapter
        };
        let device = self
            .candle_model
            .as_ref()
            .map(|m| m.device().clone())
            .unwrap_or_else(|| candle_core::Device::Cpu);
        if matches!(device, candle_core::Device::Cpu) {
            self.touch_cpu_lora(adapter_id);
            return Ok(cpu_adapter);
        }
        let mut evicted_gpu_slot = false;
        while self.lora_gpu_adapters.len() >= self.max_loras {
            let candidate = self.lora_gpu_lru.front().cloned();
            let Some(candidate) = candidate else {
                anyhow::bail!("all GPU LoRA slots are active; max_loras is {}", self.max_loras);
            };
            self.lora_gpu_adapters.remove(&candidate);
            self.lora_gpu_lru.retain(|id| id != &candidate);
            evicted_gpu_slot = true;
        }
        let adapter = match cpu_adapter.to_device(&device) {
            Ok(adapter) => std::sync::Arc::new(adapter),
            Err(err) => {
                if evicted_gpu_slot {
                    self.invalidate_cuda_graphs("lora_gpu_slot_evicted");
                }
                return Err(err.into());
            }
        };
        self.lora_gpu_adapters.insert(adapter_id.to_string(), adapter.clone());
        self.lora_gpu_lru.push_back(adapter_id.to_string());
        self.invalidate_cuda_graphs("lora_gpu_slot_updated");
        Ok(adapter)
    }

    #[cfg(feature = "candle-backend")]
    fn adapter_fingerprint(dir: &std::path::Path) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for name in ["adapter_config.json", "adapter_model.safetensors"] {
            let bytes = std::fs::read(dir.join(name))?;
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
        Ok(hasher.finalize().into())
    }

    /// Initialize the CUDA device for this worker.
    ///
    /// Sets the active GPU to the device index. No-op for CPU mode.
    pub fn initialize_cuda_device(&mut self) -> Result<()> {
        match &self.device {
            Device::Cuda { index, .. } => {
                tracing::info!(worker_id = self.id, gpu = index, "CUDA device selected");
            }
            Device::Cpu => {
                tracing::info!(worker_id = self.id, "Using CPU device");
            }
        }
        Ok(())
    }

    /// Initialize the RNG seed for reproducible sampling.
    pub fn initialize_rng_seed(&mut self, seed: u64) -> Result<()> {
        let sampler = Sampler::from_seed(seed);
        self.sampler = Some(sampler);
        tracing::info!(worker_id = self.id, seed, "RNG seed initialized");
        Ok(())
    }

    /// Load model weights from the local path or Hugging Face ID in `model_config.model_id`.
    ///
    /// With `candle-backend`, this parses the Hugging Face `config.json`, loads
    /// SafeTensors weights onto the selected Candle device, and stores the
    /// runnable CausalLM. Without that feature it logs and leaves the worker in
    /// dummy-execution mode.
    pub fn load_model_weights(&mut self) -> Result<()> {
        #[cfg(feature = "candle-backend")]
        {
            tracing::info!(
                worker_id = self.id,
                model = %self.model_config.model_id,
                "Loading model weights via Candle backend"
            );
            let loaded = CandleModelRunner::from_model_ref_with_config(
                &self.model_config.model_id,
                self.model_config.clone(),
            )?;
            // A CUDA worker must never silently fall back to CPU. CPU workers,
            // however, are valid for native macOS and CPU-only Linux builds.
            if self.device.is_cuda() && !loaded.is_cuda() {
                anyhow::bail!(
                    "Candle loaded model on {}, not CUDA. Refusing to serve because true GPU inference was requested.",
                    loaded.device_description()
                );
            }
            tracing::info!(
                worker_id = self.id,
                architecture = %loaded.config().architecture,
                vocab_size = loaded.config().vocab_size,
                num_layers = loaded.config().num_layers,
                max_model_len = loaded.config().max_model_len,
                device = %loaded.device_description(),
                "Model weights loaded"
            );
            self.model_config = loaded.config().clone();
            self.model_runner = ModelRunner::new(self.model_config.clone(), self.block_size);
            self.candle_model = Some(loaded);
            self.invalidate_cuda_graphs("model_reloaded");
        }
        #[cfg(not(feature = "candle-backend"))]
        {
            tracing::warn!(
                worker_id = self.id,
                model = %self.model_config.model_id,
                "Model weight loading skipped (candle-backend feature not enabled)"
            );
        }
        Ok(())
    }

    /// True when a real Candle model has been loaded.
    pub fn has_loaded_model(&self) -> bool {
        #[cfg(feature = "candle-backend")]
        {
            self.candle_model.is_some()
        }
        #[cfg(not(feature = "candle-backend"))]
        {
            false
        }
    }

    /// Install an already-constructed Candle `ModelRunner`.
    #[cfg(feature = "candle-backend")]
    pub fn set_candle_model(&mut self, model: CandleModelRunner) {
        self.model_config = model.config().clone();
        self.model_runner = ModelRunner::new(self.model_config.clone(), self.block_size);
        self.candle_model = Some(model);
        self.invalidate_cuda_graphs("model_reloaded");
    }

    /// Generate the next token using the loaded Candle model, if available.
    ///
    /// This first integration path uses the model crate's greedy generation API
    /// over the current prompt+generated context. It is intentionally simple and
    /// correct; later work can replace it with batched logits and paged KV cache
    /// reuse without changing the executor contract.
    pub fn generate_next_token(&self, context_token_ids: &[u32]) -> Result<Option<u32>> {
        #[cfg(feature = "candle-backend")]
        {
            let Some(model) = &self.candle_model else {
                return Ok(None);
            };
            if context_token_ids.is_empty() {
                anyhow::bail!("cannot generate from an empty token context");
            }
            let target_len = context_token_ids.len() + 1;
            let generated = model.generate(context_token_ids, target_len)?;
            let token = generated
                .get(context_token_ids.len())
                .copied()
                .ok_or_else(|| anyhow::anyhow!("model did not return a next token"))?;
            Ok(Some(token))
        }
        #[cfg(not(feature = "candle-backend"))]
        {
            let _ = context_token_ids;
            Ok(None)
        }
    }

    /// Execute one stateful forward step on the model for a single request.
    #[cfg(feature = "candle-backend")]
    pub fn execute_model_step(
        &mut self,
        request_id: &rllm_core::ids::RequestId,
        input_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Option<candle_core::Tensor>> {
        let lora_adapter = self.lora_batch_meta_for(request_id);
        let lora_meta =
            lora_adapter.map(rllm_model::lora::LoraBatchMeta::single_shared).unwrap_or_default();
        let Some(model) = &self.candle_model else {
            return Ok(None);
        };
        let kv_cache = self
            .model_runner
            .get_kv_cache_mut(request_id)
            .ok_or_else(|| anyhow::anyhow!("request state not found for {:?}", request_id))?;
        let device = model.device();
        let input_ids =
            candle_core::Tensor::new(input_tokens, device)?.reshape((1, input_tokens.len()))?;
        let logits = model.forward(&input_ids, positions, kv_cache, Some(&lora_meta))?;
        Ok(Some(logits))
    }

    /// Determine free GPU memory (bytes) available right now.
    ///
    /// With the `cuda` feature this queries the driver (`cuMemGetInfo`) against
    /// the current context — call it *after* `load_model_weights` so the model
    /// weights are already resident and excluded from the free figure. Falls
    /// back to a fixed estimate if the query fails or CUDA is unavailable.
    /// Returns 0 for CPU.
    pub fn determine_available_memory(&self) -> Result<usize> {
        match &self.device {
            Device::Cuda { .. } => {
                #[cfg(feature = "cuda")]
                {
                    match cudarc::driver::result::mem_get_info() {
                        Ok((free, total)) => {
                            tracing::info!(
                                worker_id = self.id,
                                free_bytes = free,
                                total_bytes = total,
                                "Queried GPU memory"
                            );
                            Ok(free)
                        }
                        Err(e) => {
                            tracing::warn!(
                                worker_id = self.id,
                                error = %e,
                                fallback_bytes = DEFAULT_GPU_MEMORY,
                                "cuMemGetInfo failed; using default GPU memory estimate"
                            );
                            Ok(DEFAULT_GPU_MEMORY)
                        }
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    tracing::info!(
                        worker_id = self.id,
                        bytes = DEFAULT_GPU_MEMORY,
                        "Returning default GPU memory estimate (cuda feature disabled)"
                    );
                    Ok(DEFAULT_GPU_MEMORY)
                }
            }
            Device::Cpu => Ok(0),
        }
    }

    /// Compute how many KV-cache blocks fit in available GPU memory.
    ///
    /// vLLM-style profiling: weights are already resident, so `free` excludes
    /// them. We keep the process under `gpu_memory_utilization * total`, reserve
    /// what is already used (weights + context), apply a safety margin for
    /// activations/fragmentation, then divide by the per-block byte cost. The
    /// result is capped at `max_blocks` (the worst-case need, so we never
    /// allocate more than the model could ever address).
    ///
    /// Call **after** `load_model_weights`. Errors if not even a minimal cache
    /// fits, with guidance on how to proceed.
    pub fn fit_kv_blocks(
        &self,
        spec: &KVCacheSpec,
        gpu_memory_utilization: f32,
        max_blocks: usize,
    ) -> Result<usize> {
        // Per-block cost in bytes (K + V, all layers).
        let bytes_per_block = spec.bytes_per_block();
        if bytes_per_block == 0 {
            anyhow::bail!("KV cache spec has zero bytes per block");
        }

        // Safety margin held back for activation peaks and allocator fragmentation.
        const KV_SAFETY_FRACTION: f64 = 0.95;
        // Always keep at least this many blocks or refuse to start.
        const MIN_GPU_BLOCKS: usize = 256;

        let free = self.determine_available_memory()?;
        let lora_reserve = self.lora_gpu_reservation_bytes();
        let attention_reserve = self
            .attention_scratch_bytes(spec)
            .saturating_add(self.graph_attention_scratch_bytes(spec));

        // When we can read the total too, bound the whole process to
        // `utilization * total`; otherwise fall back to `utilization * free`.
        #[cfg(feature = "cuda")]
        let (free, total) = match &self.device {
            Device::Cuda { .. } => cudarc::driver::result::mem_get_info().unwrap_or((free, free)),
            Device::Cpu => (free, free),
        };
        #[cfg(not(feature = "cuda"))]
        let total = free;

        let util = gpu_memory_utilization.clamp(0.01, 1.0) as f64;
        let budget = (total as f64 * util) as usize; // total process cap
        let already_used = total.saturating_sub(free); // weights + context
        let kv_budget = budget
            .saturating_sub(already_used)
            .saturating_sub(lora_reserve)
            .saturating_sub(attention_reserve);
        let kv_budget = (kv_budget as f64 * KV_SAFETY_FRACTION) as usize;

        let mem_blocks = kv_budget / bytes_per_block;
        let num_blocks = mem_blocks.min(max_blocks);

        tracing::info!(
            worker_id = self.id,
            free_bytes = free,
            total_bytes = total,
            gpu_memory_utilization = util,
            bytes_per_block,
            mem_blocks,
            max_blocks,
            lora_reserve_bytes = lora_reserve,
            attention_reserve_bytes = attention_reserve,
            chosen_blocks = num_blocks,
            "Profiled KV cache size"
        );

        if num_blocks < MIN_GPU_BLOCKS {
            anyhow::bail!(
                "insufficient GPU memory for KV cache: only {num_blocks} block(s) fit \
                 (need >= {MIN_GPU_BLOCKS}). Free={free} bytes, total={total} bytes, \
                 bytes/block={bytes_per_block}. Try a smaller model, a shorter \
                 --max-model-len, or a higher --gpu-memory-utilization."
            );
        }

        Ok(num_blocks)
    }

    /// Temporary memory one attention layer needs at the longest context.
    fn attention_scratch_bytes(&self, spec: &KVCacheSpec) -> usize {
        rllm_kernels::fast_attention::AttentionShape {
            num_q_heads: self.model_config.num_attention_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            block_size: spec.block_size,
        }
        .scratch_bytes(self.model_config.max_model_len)
    }

    /// Split-attention buffers owned by all configured graph shapes at once.
    fn graph_attention_scratch_bytes(&self, spec: &KVCacheSpec) -> usize {
        if !self.cuda_graph_replay_enabled {
            return 0;
        }
        let shape = rllm_kernels::fast_attention::AttentionShape {
            num_q_heads: self.model_config.num_attention_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            block_size: spec.block_size,
        };
        let splits = rllm_kernels::fast_attention::AttentionShape::splits(
            self.model_config.max_model_len.div_ceil(spec.block_size) * spec.block_size,
        );
        self.cuda_graphs
            .graphs()
            .iter()
            .map(|graph| {
                shape.partial_len(graph.batch_size, splits) * std::mem::size_of::<f32>()
                    + graph.batch_size * 3 * std::mem::size_of::<i32>()
            })
            .sum()
    }

    /// Conservative adapter-slot reservation used while sizing the KV cache.
    /// LoRA tensors are staged in fp32 today, so four bytes per scalar bounds
    /// the GPU copy even when the source checkpoint uses a narrower dtype.
    fn lora_gpu_reservation_bytes(&self) -> usize {
        let rank = self.max_lora_rank.unwrap_or(0);
        if rank == 0 || self.max_loras == 0 {
            return 0;
        }
        let cfg = &self.model_config;
        let hidden = cfg.hidden_size;
        let q = cfg.num_attention_heads.saturating_mul(cfg.head_dim);
        let kv = cfg.num_kv_heads.saturating_mul(cfg.head_dim);
        let intermediate = cfg.intermediate_size;
        let per_layer = rank
            .saturating_mul(2usize.saturating_mul(hidden).saturating_add(2usize.saturating_mul(kv)))
            .saturating_add(rank.saturating_mul(
                2usize.saturating_mul(q).saturating_add(2usize.saturating_mul(hidden)),
            ))
            .saturating_add(rank.saturating_mul(
                2usize.saturating_mul(hidden).saturating_add(2usize.saturating_mul(intermediate)),
            ))
            .saturating_add(rank.saturating_mul(
                2usize.saturating_mul(intermediate).saturating_add(2usize.saturating_mul(hidden)),
            ));
        per_layer
            .saturating_mul(cfg.num_layers)
            .saturating_mul(self.max_loras)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Initialize the physical KV cache from a config.
    ///
    /// Stores the config for later use by the model runner.
    /// Actual GPU allocation happens when the `cuda` feature is enabled.
    pub fn initialize_kv_cache(&mut self, config: &KVCacheConfig) -> Result<()> {
        let bytes_per_cache = config.spec.num_layers
            * config.num_blocks
            * config.spec.block_size
            * config.spec.num_kv_heads
            * config.spec.head_dim
            * 2
            * config.spec.dtype.bytes_per_scalar();
        tracing::info!(
            worker_id = self.id,
            num_blocks = config.num_blocks,
            block_size = config.spec.block_size,
            allocated_bytes = bytes_per_cache,
            "Initializing KV cache"
        );
        if self.device.is_cuda() {
            rllm_metrics::record_gpu_memory_allocated(bytes_per_cache);
        }

        // Allocate physical GPU KV cache when CUDA is available.
        #[cfg(has_cuda)]
        {
            let mut cache = GpuKVCache::new(
                config.num_blocks,
                config.spec.num_layers,
                config.spec.num_kv_heads,
                config.spec.head_dim,
                config.spec.block_size,
                config.spec.dtype,
            )
            .map_err(|e| anyhow::anyhow!("GPU KV cache allocation failed: {e}"))?;
            for (layer, (k, v)) in self.int8_kv_scales.iter().flatten().enumerate() {
                cache.set_kv_scales(layer, k, v)?;
            }
            tracing::info!(
                worker_id = self.id,
                gpu_cache_bytes = cache.total_bytes(),
                num_layers = cache.num_layers(),
                "GPU KV cache allocated"
            );
            self.gpu_kv_cache = Some(cache);
        }

        self.cache_config = Some(config.clone());
        self.kv_cache_generation = self.kv_cache_generation.saturating_add(1);
        self.invalidate_cuda_graphs("kv_cache_initialized");
        Ok(())
    }

    /// Measure INT8 KV cache scales with a forward pass over the calibration
    /// tokens. No-op for other cache dtypes.
    ///
    /// Must be called before `initialize_kv_cache()`, which applies the scales.
    pub fn calibrate_kv_cache(&mut self, spec: &KVCacheSpec) -> Result<()> {
        self.int8_kv_scales = crate::calibration::calibrate_kv_scales(self, spec)?;
        Ok(())
    }

    /// Warm up worker kernels and, when explicitly opted in via
    /// `cuda_graph_replay_enabled` (`RLLM_CUDA_GRAPHS=1`), capture fixed-shape
    /// CUDA decode graphs on the model's non-default CUDA stream using
    /// pre-allocated, address-stable device buffers.
    ///
    /// Any ineligible configuration or capture error fails closed cleanly,
    /// leaving the affected graph slot uncaptured so execution uses eager
    /// paged forward.
    pub fn warm_up(&mut self) -> Result<()> {
        if !self.cuda_graph_replay_enabled || !self.cuda_graphs.is_enabled() {
            tracing::info!(
                worker_id = self.id,
                "Warmup completed (serving CUDA graph capture disabled)"
            );
            return Ok(());
        }

        if let Err(reason) = self.check_cuda_graph_model_support() {
            tracing::info!(
                worker_id = self.id,
                reason = %reason,
                "Skipping CUDA decode graph capture; using eager paged decode"
            );
            return Ok(());
        }

        #[cfg(all(has_cuda, feature = "candle-backend"))]
        {
            if !self.uses_paged_attention() || self.gpu_kv_cache.is_none() {
                tracing::info!(
                    worker_id = self.id,
                    reason = %crate::model_runner::CudaGraphFallbackReason::PagedAttentionDisabled,
                    "Skipping CUDA decode graph capture"
                );
                return Ok(());
            }
            let Some(model) = self.candle_model.as_ref() else {
                tracing::info!(
                    worker_id = self.id,
                    reason = %crate::model_runner::CudaGraphFallbackReason::ModelNotLoaded,
                    "Skipping CUDA decode graph capture"
                );
                return Ok(());
            };
            if !model.is_capture_capable_cuda_stream() {
                tracing::warn!(
                    worker_id = self.id,
                    reason = %crate::model_runner::CudaGraphFallbackReason::UnsupportedStream,
                    "Skipping CUDA decode graph capture on legacy default stream"
                );
                return Ok(());
            }

            let Some(gpu_cache) = self.gpu_kv_cache.as_ref() else {
                return Ok(());
            };
            let Some(cache_config) = self.cache_config.as_ref() else {
                return Ok(());
            };
            let device = model.device().clone();
            let vocab_size = self.model_config.vocab_size;
            let max_blocks_per_seq =
                self.model_config.max_model_len.div_ceil(self.block_size.max(1)).max(1);
            let attention_shape = rllm_kernels::fast_attention::AttentionShape {
                num_q_heads: self.model_config.num_attention_heads,
                num_kv_heads: cache_config.spec.num_kv_heads,
                head_dim: cache_config.spec.head_dim,
                block_size: cache_config.spec.block_size,
            };
            let logits_dtype = match self.model_config.dtype {
                rllm_core::dtype::DType::F16 => candle_core::DType::F16,
                rllm_core::dtype::DType::BF16 => candle_core::DType::BF16,
                rllm_core::dtype::DType::F32 => candle_core::DType::F32,
                _ => {
                    tracing::info!(
                        worker_id = self.id,
                        reason = %crate::model_runner::CudaGraphFallbackReason::UnsupportedDtype,
                        "Skipping CUDA decode graph capture"
                    );
                    return Ok(());
                }
            };
            let kv_gen = self.kv_cache_generation;
            let batch_sizes: Vec<usize> =
                self.cuda_graphs.graphs().iter().map(|g| g.batch_size).collect();

            for bs in batch_sizes {
                let bufs = match crate::model_runner::CudaGraphDecodeBuffers::new(
                    bs,
                    max_blocks_per_seq,
                    &attention_shape,
                    vocab_size,
                    logits_dtype,
                    &device,
                ) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::warn!(
                            worker_id = self.id,
                            batch_size = bs,
                            error = %err,
                            "Failed to allocate stable CUDA graph buffers; shape will fall back to eager"
                        );
                        continue;
                    }
                };

                // Eager warmup pass on the same non-default stream before
                // capture so cuBLAS workspace and PTX modules are initialized
                // outside `cuStreamBeginCapture`.
                let device_meta = bufs.device_meta();
                let warmup_res = model
                    .forward_paged_graph_decode(
                        &bufs.input_ids,
                        &bufs.positions,
                        gpu_cache,
                        device_meta,
                    )
                    .and_then(|logits| bufs.copy_logits_from_on_stream(&logits))
                    .and_then(|()| bufs.synchronize());
                if let Err(err) = warmup_res {
                    tracing::warn!(
                        worker_id = self.id,
                        batch_size = bs,
                        error = %err,
                        "CUDA graph pre-capture warmup failed; shape will fall back to eager"
                    );
                    continue;
                }

                let Some(slot) = self.cuda_graphs.get_slot_mut(bs) else {
                    continue;
                };
                let capture_res = slot.capture_on_candle_device(&device, || {
                    let logits = model.forward_paged_graph_decode(
                        &bufs.input_ids,
                        &bufs.positions,
                        gpu_cache,
                        device_meta,
                    )?;
                    bufs.copy_logits_from_on_stream(&logits)?;
                    // Drop intermediate logits tensor before `end_capture` so
                    // stream-ordered allocations pair cleanly inside the graph.
                    drop(logits);
                    Ok(())
                });
                match capture_res {
                    Ok(()) => {
                        slot.captured_kv_generation = Some(kv_gen);
                        slot.captured_max_blocks_per_seq = Some(max_blocks_per_seq);
                        slot.decode_buffers = Some(bufs);
                    }
                    Err(err) => {
                        slot.clear();
                        tracing::warn!(
                            worker_id = self.id,
                            batch_size = bs,
                            error = %err,
                            "CUDA decode graph capture failed; shape will fall back to eager"
                        );
                    }
                }
            }

            tracing::info!(
                worker_id = self.id,
                captured = self.cuda_graphs.num_captured(),
                configured = self.cuda_graphs.graphs().len(),
                kv_cache_generation = kv_gen,
                "CUDA decode graph warmup finished"
            );
            Ok(())
        }
        #[cfg(not(all(has_cuda, feature = "candle-backend")))]
        {
            tracing::info!(
                worker_id = self.id,
                reason = %crate::model_runner::CudaGraphFallbackReason::CudaFeatureDisabled,
                "Warmup completed without CUDA graph capture"
            );
            Ok(())
        }
    }

    /// Attempt exact-shape CUDA decode graph replay for `batch`.
    ///
    /// Returns `Ok(logits)` on a verified replay, or `Err(reason)` when the
    /// caller must fall back to eager paged forward. Any buffer update or
    /// `cuGraphLaunch` failure invalidates the slot and fails closed to eager
    /// so no stale logits are ever returned.
    #[cfg(feature = "candle-backend")]
    pub fn try_replay_cuda_graph_decode(
        &mut self,
        batch: &crate::batch::InputBatch,
    ) -> std::result::Result<candle_core::Tensor, crate::model_runner::CudaGraphFallbackReason>
    {
        self.check_cuda_graph_serving_eligibility(batch)?;

        #[cfg(has_cuda)]
        {
            use crate::model_runner::CudaGraphFallbackReason;
            let bs = batch.num_seqs;
            let Some(slot) = self.cuda_graphs.get_slot_mut(bs) else {
                return Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: bs });
            };
            if !slot.is_ready() {
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            }
            let Some(buffers) = slot.decode_buffers.as_mut() else {
                slot.clear();
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            };
            if let Err(err) = buffers.update_from_batch(batch) {
                tracing::warn!(
                    worker_id = self.id,
                    batch_size = bs,
                    error = %err,
                    "CUDA graph input buffer update failed; invalidating slot and falling back to eager"
                );
                slot.clear();
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            }
            if let Err(err) = slot.replay() {
                tracing::warn!(
                    worker_id = self.id,
                    batch_size = bs,
                    error = %err,
                    "CUDA graph replay failed; invalidating slot and falling back to eager"
                );
                slot.clear();
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            }
            let Some(buffers) = slot.decode_buffers.as_ref() else {
                slot.clear();
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            };
            if let Err(err) = buffers.synchronize() {
                tracing::warn!(
                    worker_id = self.id,
                    batch_size = bs,
                    error = %err,
                    "CUDA graph stream sync failed; invalidating slot and falling back to eager"
                );
                slot.clear();
                return Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: bs });
            }
            Ok(buffers.logits.clone())
        }
        #[cfg(not(has_cuda))]
        {
            Err(crate::model_runner::CudaGraphFallbackReason::CudaFeatureDisabled)
        }
    }

    /// Execute a dummy decode step for CUDA graph capture.
    #[cfg(feature = "candle-backend")]
    pub fn execute_dummy_decode(&self, batch_size: usize) -> Result<()> {
        let device =
            self.worker_model_device().ok_or_else(|| anyhow::anyhow!("model device not found"))?;

        // 1. Create dummy input tensors
        let token_ids = vec![0u32; batch_size];
        let input_ids =
            candle_core::Tensor::new(&token_ids[..], device)?.reshape((1, batch_size))?;

        let positions = vec![0usize; batch_size];

        // 2. Build dummy AttentionMetadata for decode
        let seq_lens = vec![1u32; batch_size];
        // Map each sequence to physical block 0
        let block_tables = vec![vec![0i32]; batch_size];
        let mut attn_meta = rllm_kernels::AttentionMetadata::for_decode(
            seq_lens,
            block_tables,
            1, // max_num_blocks_per_seq
        );

        // Map tokens to block 0 offsets
        let slot_mapping: Vec<i64> =
            (0..batch_size).map(|i| (i % self.block_size) as i64).collect();
        attn_meta.slot_mapping = slot_mapping;

        // 3. Run forward pass
        let _logits = self.forward_paged_batch(&input_ids, &positions, &attn_meta, None)?;
        Ok(())
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn execute_dummy_decode(&self, _batch_size: usize) -> Result<()> {
        Ok(())
    }

    /// Put the worker to sleep at the given level:
    /// - Level 0: pause scheduling only
    /// - Level 1: offload weights, discard KV
    /// - Level 2: discard all GPU memory
    pub fn sleep(&mut self, level: u32) -> Result<()> {
        tracing::info!(worker_id = self.id, level, "Worker sleeping");
        match level {
            0 => {}
            1 | 2 => {
                let released_kv =
                    self.cache_config.take().is_some() | self.gpu_kv_cache.take().is_some();
                rllm_metrics::record_gpu_memory_allocated(0);
                if released_kv {
                    self.kv_cache_generation = self.kv_cache_generation.saturating_add(1);
                    self.invalidate_cuda_graphs("worker_sleep");
                } else if self.cuda_graphs.num_captured() > 0 {
                    self.invalidate_cuda_graphs("worker_sleep");
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Wake up from sleep, re-initializing resources as needed.
    pub fn wake_up(&mut self) -> Result<()> {
        tracing::info!(worker_id = self.id, "Worker waking up");
        // KV cache reallocation occurs in a subsequent `initialize_kv_cache`
        // call (which invalidates graphs). Only clear here if captured handles
        // somehow remain so no-op wake_up calls do not unnecessarily invalidate.
        if self.cuda_graphs.num_captured() > 0 {
            self.invalidate_cuda_graphs("worker_wake_up");
        }
        Ok(())
    }

    /// Get a reference to the model runner.
    pub fn model_runner(&self) -> &ModelRunner {
        &self.model_runner
    }

    /// Get a mutable reference to the model runner.
    pub fn model_runner_mut(&mut self) -> &mut ModelRunner {
        &mut self.model_runner
    }

    /// Get the device for this worker.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Get the model config.
    pub fn model_config(&self) -> &ModelConfig {
        &self.model_config
    }

    /// Get the cache config, if initialized.
    pub fn cache_config(&self) -> Option<&KVCacheConfig> {
        self.cache_config.as_ref()
    }

    /// Get the sampler, if initialized.
    pub fn sampler(&mut self) -> Option<&mut Sampler> {
        self.sampler.as_mut()
    }

    /// Take the sampler out, replacing it with None.
    /// Used when the executor needs ownership of the sampler.
    pub fn take_sampler(&mut self) -> Option<Sampler> {
        self.sampler.take()
    }

    /// Get a reference to the GPU KV cache, if allocated.
    pub fn gpu_kv_cache(&self) -> Option<&GpuKVCache> {
        self.gpu_kv_cache.as_ref()
    }

    /// Get a mutable reference to the GPU KV cache, if allocated.
    pub fn gpu_kv_cache_mut(&mut self) -> Option<&mut GpuKVCache> {
        self.gpu_kv_cache.as_mut()
    }

    /// Get a reference to the candle model, if loaded.
    #[cfg(feature = "candle-backend")]
    pub fn candle_model(&self) -> Option<&CandleModelRunner> {
        self.candle_model.as_ref()
    }

    /// Get the Candle device from the loaded model.
    #[cfg(feature = "candle-backend")]
    pub fn worker_model_device(&self) -> Option<&candle_core::Device> {
        self.candle_model.as_ref().map(|m| m.device())
    }

    #[cfg(not(feature = "candle-backend"))]
    pub fn worker_model_device(&self) -> Option<&()> {
        None
    }

    pub fn quantized_layer_count(&self) -> usize {
        #[cfg(feature = "candle-backend")]
        {
            self.candle_model.as_ref().map(|m| m.quantized_layer_count()).unwrap_or(0)
        }
        #[cfg(not(feature = "candle-backend"))]
        {
            0
        }
    }

    /// Number of linears using the model's packed GPTQ/AWQ representation.
    ///
    /// The Candle model reports the number of quantized linears after loading;
    /// for the only packed formats currently supported by the model path that
    /// count is exactly the number of packed layers. Other quantized formats
    /// (INT8, GGUF, etc.) use different representations and report zero here.
    pub fn packed_layer_count(&self) -> usize {
        match self.model_config.quantization.as_ref().map(|q| q.kind) {
            Some(rllm_core::config::QuantizationKind::GPTQ)
            | Some(rllm_core::config::QuantizationKind::AWQ) => self.quantized_layer_count(),
            _ => 0,
        }
    }

    /// Execute a batched paged forward pass using the global GPU KV cache.
    ///
    /// This is the high-performance path: all requests in the batch share a
    /// single kernel launch through `model.forward_paged()`, with K/V data
    /// scatter-written to and read from the block-addressed `GpuKVCache`.
    ///
    /// `lora` applies the same adapter (or none) to every sequence in the
    /// batch. Mixing *different* adapters within one batched paged call
    /// needs per-token slot routing (SGMV/BGMV), which is CUDA-kernel work
    /// out of scope for the CPU-reference pass — see docs/multi-lora.md.
    #[cfg(feature = "candle-backend")]
    pub fn forward_paged_batch(
        &self,
        input_ids: &candle_core::Tensor,
        positions: &[usize],
        attn_meta: &rllm_kernels::AttentionMetadata,
        lora: Option<&rllm_model::lora::LoraBatchMeta>,
    ) -> Result<candle_core::Tensor> {
        let gpu_cache = self
            .gpu_kv_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GPU KV cache not initialized"))?;
        let model =
            self.candle_model.as_ref().ok_or_else(|| anyhow::anyhow!("model not loaded"))?;

        let logits = model.forward_paged(input_ids, positions, gpu_cache, attn_meta, lora)?;
        Ok(logits)
    }
}

/// Opt-in environment gate for serving-level CUDA decode graphs.
/// Disabled by default; enabled only when `RLLM_CUDA_GRAPHS` is `1`, `true`, or `on`.
pub fn cuda_graphs_env_enabled() -> bool {
    std::env::var("RLLM_CUDA_GRAPHS").is_ok_and(|value| {
        matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
    })
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use super::*;

    fn toy_config() -> ModelConfig {
        ModelConfig {
            model_id: "test".into(),
            architecture: "LlamaForCausalLM".into(),
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            max_model_len: 32,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: rllm_core::dtype::DType::F32,
            quantization: None,
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        }
    }

    fn write_fake_adapter(dir: &std::path::Path) {
        use safetensors::tensor::{Dtype, TensorView, serialize_to_file};

        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string(&serde_json::json!({
                "r": 2,
                "lora_alpha": 4,
                "target_modules": ["q_proj"],
            }))
            .unwrap(),
        )
        .unwrap();

        let a_data: Vec<f32> = vec![0.0; 2 * 8];
        let b_data: Vec<f32> = vec![0.0; 8 * 2];
        let a_bytes: Vec<u8> = a_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a_view = TensorView::new(Dtype::F32, vec![2, 8], &a_bytes).unwrap();
        let b_view = TensorView::new(Dtype::F32, vec![8, 2], &b_bytes).unwrap();
        let metadata: Option<std::collections::HashMap<String, String>> = None;
        serialize_to_file(
            vec![
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    a_view,
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    b_view,
                ),
            ],
            metadata,
            &dir.join("adapter_model.safetensors"),
        )
        .unwrap();
    }

    #[test]
    fn load_unload_and_assign_lora_adapter() {
        let mut worker = Worker::new(0, toy_config(), Device::cpu(), 16);
        let dir = tempfile::tempdir().unwrap();
        write_fake_adapter(dir.path());

        worker.load_lora_adapter("adapter-a", dir.path()).unwrap();
        let first_generation = worker.lora_cache_namespace("adapter-a").unwrap();
        assert_eq!(worker.loaded_lora_adapter_ids(), vec!["adapter-a".to_string()]);

        let request_id = rllm_core::ids::RequestId::new();
        worker.set_request_lora_adapter(request_id, "adapter-a".to_string()).unwrap();
        assert_eq!(
            worker.lora_batch_meta_for(&request_id).map(|a| a.config.adapter_id.clone()),
            Some("adapter-a".to_string())
        );

        assert!(!worker.unload_lora_adapter("adapter-a"));
        worker.clear_request_lora_adapter(&request_id);
        assert!(worker.lora_batch_meta_for(&request_id).is_none());

        assert!(worker.unload_lora_adapter("adapter-a"));
        assert!(worker.loaded_lora_adapter_ids().is_empty());
        assert!(!worker.unload_lora_adapter("adapter-a"), "already unloaded");
        worker.load_lora_adapter("adapter-a", dir.path()).unwrap();
        assert_ne!(first_generation, worker.lora_cache_namespace("adapter-a").unwrap());
    }

    #[test]
    fn cpu_adapter_lru_reloads_active_adapter_from_registered_path() {
        let mut worker = Worker::new(0, toy_config(), Device::cpu(), 16);
        worker.set_lora_limits(1, 64, 1).unwrap();
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        write_fake_adapter(first.path());
        write_fake_adapter(second.path());
        worker.load_lora_adapter("adapter-a", first.path()).unwrap();
        let request_id = rllm_core::ids::RequestId::new();
        worker.set_request_lora_adapter(request_id, "adapter-a".into()).unwrap();
        worker.load_lora_adapter("adapter-b", second.path()).unwrap();

        assert_eq!(worker.loaded_lora_adapter_ids().len(), 2);
        assert_eq!(worker.lora_adapters.len(), 1, "CPU cache remains bounded");
        assert!(worker.lora_adapters.contains_key("adapter-b"));
        let meta = worker.lora_batch_meta_for_batch(&[request_id], &[2]).unwrap();
        assert!(meta.is_active(), "evicted adapter is reloaded from its registered path");
        assert_eq!(worker.lora_adapters.len(), 1);
    }

    #[test]
    fn evicted_adapter_rejects_changed_source_files() {
        let mut worker = Worker::new(0, toy_config(), Device::cpu(), 16);
        worker.set_lora_limits(1, 64, 1).unwrap();
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        write_fake_adapter(first.path());
        write_fake_adapter(second.path());
        worker.load_lora_adapter("adapter-a", first.path()).unwrap();
        worker.load_lora_adapter("adapter-b", second.path()).unwrap();
        let request_id = rllm_core::ids::RequestId::new();
        worker.set_request_lora_adapter(request_id, "adapter-a".into()).unwrap();

        let config_path = first.path().join("adapter_config.json");
        let mut config = std::fs::read(&config_path).unwrap();
        config.push(b' ');
        std::fs::write(config_path, config).unwrap();
        let result = worker.lora_batch_meta_for_batch(&[request_id], &[1]);
        assert!(result.unwrap_err().to_string().contains("changed after registration"));
    }

    #[test]
    fn lora_shape_validation_accepts_llama_and_dense_qwen_and_rejects_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        write_fake_adapter(dir.path());
        for architecture in ["LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM"] {
            let mut config = toy_config();
            config.architecture = architecture.into();
            let mut worker = Worker::new(0, config, Device::cpu(), 16);
            worker.load_lora_adapter("valid", dir.path()).unwrap();
        }

        let mut config = toy_config();
        config.architecture = "Qwen3ForCausalLM".into();
        config.num_attention_heads = 3;
        config.head_dim = 4;
        let mut worker = Worker::new(0, config, Device::cpu(), 16);
        assert!(worker.load_lora_adapter("wrong-shape", dir.path()).is_err());
    }

    #[test]
    fn assigning_an_unknown_adapter_is_rejected() {
        let mut worker = Worker::new(0, toy_config(), Device::cpu(), 16);
        let request_id = rllm_core::ids::RequestId::new();
        let result = worker.set_request_lora_adapter(request_id, "does-not-exist".to_string());
        assert!(result.is_err());
        assert_eq!(
            worker.cuda_graphs.invalidation_count(),
            0,
            "failed adapter assignment must not invalidate CUDA graphs"
        );
    }

    #[test]
    fn lora_lifecycle_invalidates_graphs_only_on_actual_state_changes() {
        let mut worker = Worker::new(0, toy_config(), Device::cpu(), 16);
        let dir = tempfile::tempdir().unwrap();
        write_fake_adapter(dir.path());
        let request_id = rllm_core::ids::RequestId::new();

        // Successful load invalidates once.
        worker.load_lora_adapter("adapter-a", dir.path()).unwrap();
        assert_eq!(worker.cuda_graphs.invalidation_count(), 1);

        // Duplicate load fails and does not invalidate.
        assert!(worker.load_lora_adapter("adapter-a", dir.path()).is_err());
        assert_eq!(worker.cuda_graphs.invalidation_count(), 1);

        // Assigning adapter invalidates once; repeating the same assignment is a no-op.
        worker.set_request_lora_adapter(request_id, "adapter-a".to_string()).unwrap();
        assert_eq!(worker.cuda_graphs.invalidation_count(), 2);
        worker.set_request_lora_adapter(request_id, "adapter-a".to_string()).unwrap();
        assert_eq!(worker.cuda_graphs.invalidation_count(), 2);

        // Active LoRA triggers conservative fallback in worker eligibility check.
        let batch = crate::batch::InputBatch {
            request_ids: vec![request_id],
            token_ids: vec![1],
            positions: vec![0],
            seq_lens: vec![1],
            block_tables: vec![vec![0]],
            slot_mappings: vec![0],
            num_prefill_tokens: 0,
            num_decode_tokens: 1,
            num_seqs: 1,
            max_num_blocks_per_seq: 1,
            tokens_per_seq: vec![1],
            is_prefill: vec![false],
        };
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(crate::model_runner::CudaGraphFallbackReason::ActiveLora)
        );

        // Unloading an in-use adapter fails and does not invalidate.
        assert!(!worker.unload_lora_adapter("adapter-a"));
        assert_eq!(worker.cuda_graphs.invalidation_count(), 2);

        // Clearing assignment invalidates once; clearing again is a no-op.
        worker.clear_request_lora_adapter(&request_id);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 3);
        worker.clear_request_lora_adapter(&request_id);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 3);
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(crate::model_runner::CudaGraphFallbackReason::GraphNotCaptured { batch_size: 1 })
        );

        // Successful unload invalidates once; unloading again is a no-op.
        assert!(worker.unload_lora_adapter("adapter-a"));
        assert_eq!(worker.cuda_graphs.invalidation_count(), 4);
        assert!(!worker.unload_lora_adapter("adapter-a"));
        assert_eq!(worker.cuda_graphs.invalidation_count(), 4);
    }

    #[test]
    fn failed_model_weight_load_does_not_invalidate_cuda_graphs() {
        let empty_dir = tempfile::tempdir().unwrap();
        let mut config = toy_config();
        config.model_id = empty_dir.path().to_string_lossy().to_string();
        let mut worker = Worker::new(0, config, Device::cpu(), 16);

        assert!(worker.load_model_weights().is_err());
        assert_eq!(worker.cuda_graphs.invalidation_count(), 0);
    }
}

#[cfg(test)]
mod cuda_graph_lifecycle_tests {
    use super::*;

    fn test_config() -> ModelConfig {
        ModelConfig {
            model_id: "test".into(),
            architecture: "LlamaForCausalLM".into(),
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            max_model_len: 32,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: rllm_core::dtype::DType::F32,
            quantization: None,
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        }
    }

    fn test_kv_config(num_blocks: usize) -> KVCacheConfig {
        KVCacheConfig {
            num_blocks,
            spec: KVCacheSpec {
                block_size: 16,
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 4,
                dtype: rllm_core::dtype::DType::F16,
                sliding_window: None,
            },
        }
    }

    fn decode_batch_for(request_ids: Vec<RequestId>) -> crate::batch::InputBatch {
        let num_seqs = request_ids.len();
        crate::batch::InputBatch {
            request_ids,
            token_ids: vec![1; num_seqs],
            positions: vec![0; num_seqs],
            seq_lens: vec![1; num_seqs],
            block_tables: vec![vec![0]; num_seqs],
            slot_mappings: vec![0; num_seqs],
            num_prefill_tokens: 0,
            num_decode_tokens: num_seqs,
            num_seqs,
            max_num_blocks_per_seq: 1,
            tokens_per_seq: vec![1; num_seqs],
            is_prefill: vec![false; num_seqs],
        }
    }

    #[test]
    fn kv_cache_init_reallocation_and_sleep_wake_invalidation() {
        let mut worker = Worker::new(0, test_config(), Device::cpu(), 16);
        assert_eq!(worker.kv_cache_generation(), 0);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 0);

        // Seed observable slot metadata to verify clear_all resets it.
        {
            let slot = worker.cuda_graphs.get_slot_mut(1).unwrap();
            slot.capture_duration_ns = 99;
            slot.captured_kv_generation = Some(0);
        }

        // Initial KV cache setup invalidates and bumps generation.
        worker.initialize_kv_cache(&test_kv_config(8)).unwrap();
        assert_eq!(worker.kv_cache_generation(), 1);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 1);
        assert_eq!(worker.cuda_graphs.get_slot_mut(1).unwrap().capture_duration_ns, 0);
        assert_eq!(worker.cuda_graphs.get_slot_mut(1).unwrap().captured_kv_generation, None);

        // Reallocation invalidates and bumps generation again.
        worker.initialize_kv_cache(&test_kv_config(16)).unwrap();
        assert_eq!(worker.kv_cache_generation(), 2);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 2);

        // Level 0 and unknown sleep levels are no-ops.
        worker.sleep(0).unwrap();
        worker.sleep(99).unwrap();
        assert_eq!(worker.kv_cache_generation(), 2);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 2);
        assert!(worker.cache_config().is_some());

        // Level 1 releases KV cache, bumps generation, and invalidates once.
        worker.sleep(1).unwrap();
        assert!(worker.cache_config().is_none());
        assert!(worker.gpu_kv_cache().is_none());
        assert_eq!(worker.kv_cache_generation(), 3);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 3);

        // Repeated sleep and no-op wake_up do not unnecessarily invalidate.
        worker.sleep(2).unwrap();
        worker.wake_up().unwrap();
        assert_eq!(worker.kv_cache_generation(), 3);
        assert_eq!(worker.cuda_graphs.invalidation_count(), 3);

        // Clearing an absent LoRA assignment is also a no-op.
        worker.clear_request_lora_adapter(&RequestId::new());
        assert_eq!(worker.cuda_graphs.invalidation_count(), 3);
    }

    #[test]
    fn worker_eligibility_checks_preemption_and_kv_generation_mismatch() {
        let mut worker = Worker::new(0, test_config(), Device::cpu(), 16);
        worker.initialize_kv_cache(&test_kv_config(8)).unwrap();
        let rid = RequestId::new();
        let batch = decode_batch_for(vec![rid]);

        // Stale KV generation recorded on a slot is rejected explicitly.
        worker.cuda_graphs.get_slot_mut(1).unwrap().captured_kv_generation = Some(0);
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(crate::model_runner::CudaGraphFallbackReason::KvCacheGenerationChanged {
                captured_generation: 0,
                current_generation: 1,
            })
        );

        // Matching generation falls back to GraphNotCaptured (never implies replay).
        worker.cuda_graphs.get_slot_mut(1).unwrap().captured_kv_generation = Some(1);
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(crate::model_runner::CudaGraphFallbackReason::GraphNotCaptured { batch_size: 1 })
        );

        // Preemption observed by ModelRunner::build_tensors triggers PreemptionInStep.
        worker.model_runner_mut().add_request(rid, vec![1, 2]);
        let mut preempt_out = rllm_scheduler::SchedulerOutput::empty();
        preempt_out.preempted.push(rid);
        worker.model_runner_mut().build_tensors(&preempt_out).unwrap();
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(crate::model_runner::CudaGraphFallbackReason::PreemptionInStep)
        );
    }

    #[test]
    fn worker_serving_eligibility_opt_in_arch_quant_and_dtype_gates() {
        use crate::model_runner::CudaGraphFallbackReason;

        let mut worker = Worker::new(0, test_config(), Device::cpu(), 16);
        let batch = decode_batch_for(vec![RequestId::new()]);

        // Serving replay is opt-in (disabled by default unless env var is set).
        worker.set_cuda_graph_replay_enabled(false);
        assert!(!worker.cuda_graph_replay_enabled());
        assert_eq!(
            worker.check_cuda_graph_serving_eligibility(&batch),
            Err(CudaGraphFallbackReason::Disabled)
        );

        // Supported dense architectures + F16/BF16/F32 pass model support check.
        for arch in [
            "LlamaForCausalLM",
            "MistralForCausalLM",
            "DeepseekForCausalLM",
            "Qwen2ForCausalLM",
            "Qwen3ForCausalLM",
        ] {
            let mut cfg = test_config();
            cfg.architecture = arch.into();
            cfg.dtype = rllm_core::dtype::DType::F16;
            let w = Worker::new(0, cfg, Device::cpu(), 16);
            assert!(w.check_cuda_graph_model_support().is_ok(), "{arch} should be supported");
        }

        // Unsupported architectures (DeepSeek MLA, Qwen MoE) fail closed.
        for arch in ["DeepseekV3ForCausalLM", "Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM"] {
            let mut cfg = test_config();
            cfg.architecture = arch.into();
            let w = Worker::new(0, cfg, Device::cpu(), 16);
            assert_eq!(
                w.check_cuda_graph_model_support(),
                Err(CudaGraphFallbackReason::UnsupportedArchitecture)
            );
        }

        // Quantized models fail closed.
        let mut qcfg = test_config();
        qcfg.quantization = Some(rllm_core::config::QuantizationConfig {
            kind: rllm_core::config::QuantizationKind::AWQ,
            bits: Some(4),
            group_size: Some(128),
        });
        let qw = Worker::new(0, qcfg, Device::cpu(), 16);
        assert_eq!(
            qw.check_cuda_graph_model_support(),
            Err(CudaGraphFallbackReason::UnsupportedQuantization)
        );

        // Unsupported model dtype fails closed.
        let mut dcfg = test_config();
        dcfg.dtype = rllm_core::dtype::DType::INT8;
        let dw = Worker::new(0, dcfg, Device::cpu(), 16);
        assert_eq!(
            dw.check_cuda_graph_model_support(),
            Err(CudaGraphFallbackReason::UnsupportedDtype)
        );

        // Disabling replay after enabling invalidates any captured graphs.
        worker.set_cuda_graph_replay_enabled(true);
        assert!(worker.cuda_graph_replay_enabled());
        #[cfg(not(all(has_cuda, feature = "candle-backend")))]
        assert_eq!(
            worker.check_cuda_graph_serving_eligibility(&batch),
            Err(CudaGraphFallbackReason::CudaFeatureDisabled)
        );
        let before = worker.cuda_graphs.invalidation_count();
        worker.set_cuda_graph_replay_enabled(false);
        assert_eq!(worker.cuda_graphs.invalidation_count(), before + 1);
    }

    #[test]
    fn worker_prefix_cache_transition_triggers_conservative_fallback() {
        use crate::model_runner::CudaGraphFallbackReason;

        let mut worker = Worker::new(0, test_config(), Device::cpu(), 16);
        worker.initialize_kv_cache(&test_kv_config(8)).unwrap();
        let rid = RequestId::new();
        worker.model_runner_mut().add_request(rid, vec![1, 2, 3]);

        // Mark request as prefix-cache hit.
        let mut cached_out = rllm_scheduler::SchedulerOutput::empty();
        cached_out.scheduled_cached.push(rid);
        worker.model_runner_mut().build_tensors(&cached_out).unwrap();

        // First decode step after prefix-cache hit falls back with PrefixCacheTransition.
        let decode_out = rllm_scheduler::SchedulerOutput {
            scheduled_new: vec![],
            scheduled_cached: vec![],
            num_cached_tokens: HashMap::new(),
            scheduled_running: vec![rid],
            continuing_prefill: vec![],
            num_scheduled_tokens: HashMap::from([(rid, 1)]),
            block_tables: HashMap::from([(rid, vec![rllm_core::ids::BlockId(0)])]),
            token_budget_used: 1,
            preempted: vec![],
            finished: vec![],
            stats: rllm_scheduler::SchedulerStats::default(),
        };
        let batch = worker.model_runner_mut().build_tensors(&decode_out).unwrap();
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch),
            Err(CudaGraphFallbackReason::PrefixCacheTransition)
        );

        // Next steady-state decode step clears the transition flag.
        let batch2 = worker.model_runner_mut().build_tensors(&decode_out).unwrap();
        assert_eq!(
            worker.check_cuda_graph_decode_eligibility(&batch2),
            Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: 1 })
        );
    }

    #[cfg(all(has_cuda, feature = "candle-backend"))]
    #[test]
    #[ignore = "requires NVIDIA GPU and local dense Llama/Qwen checkpoint in RLLM17_MODEL_DIR"]
    fn cuda_graph_decode_matches_eager_paged_logits_and_lifecycle() -> anyhow::Result<()> {
        let model_dir = std::env::var("RLLM17_MODEL_DIR")
            .expect("set RLLM17_MODEL_DIR to a local dense Llama/Qwen checkpoint directory");
        let config_path = std::path::Path::new(&model_dir).join("config.json");
        let mut cfg = rllm_model::hf_config::parse_hf_config(&config_path)?;
        cfg.model_id = model_dir;

        let mut eager_worker = Worker::new(0, cfg.clone(), Device::cuda(0), 16);
        eager_worker.set_cuda_graph_replay_enabled(false);
        eager_worker.load_model_weights()?;

        let mut graph_worker = Worker::new(1, cfg, Device::cuda(0), 16);
        graph_worker.cuda_graphs =
            crate::model_runner::CudaGraphCapture::with_batch_sizes(vec![1, 2]);
        graph_worker.set_cuda_graph_replay_enabled(true);
        graph_worker.load_model_weights()?;
        assert!(
            graph_worker
                .candle_model()
                .is_some_and(CandleModelRunner::is_capture_capable_cuda_stream),
            "CUDA model must initialize on a non-default capture-capable stream"
        );

        let model_cfg = graph_worker.model_config().clone();
        let kv_cfg = KVCacheConfig {
            num_blocks: 64,
            spec: KVCacheSpec {
                block_size: 16,
                num_layers: model_cfg.num_layers,
                num_kv_heads: model_cfg.num_kv_heads,
                head_dim: model_cfg.head_dim,
                dtype: rllm_core::dtype::DType::F16,
                sliding_window: None,
            },
        };
        eager_worker.initialize_kv_cache(&kv_cfg)?;
        graph_worker.initialize_kv_cache(&kv_cfg)?;
        graph_worker.warm_up()?;
        assert_eq!(graph_worker.cuda_graphs.num_captured(), 2);

        // Prefill two sequences eagerly on both workers so KV state matches.
        let r1 = RequestId::new();
        let r2 = RequestId::new();
        for w in [&mut eager_worker, &mut graph_worker] {
            w.model_runner_mut().add_request(r1, vec![1, 2, 3, 4]);
            w.model_runner_mut().add_request(r2, vec![5, 6, 7]);
        }
        let prefill_out = rllm_scheduler::SchedulerOutput {
            scheduled_new: vec![r1, r2],
            scheduled_cached: vec![],
            num_cached_tokens: HashMap::new(),
            scheduled_running: vec![],
            continuing_prefill: vec![],
            num_scheduled_tokens: HashMap::from([(r1, 4), (r2, 3)]),
            block_tables: HashMap::from([
                (r1, vec![rllm_core::ids::BlockId(0)]),
                (r2, vec![rllm_core::ids::BlockId(1)]),
            ]),
            token_budget_used: 7,
            preempted: vec![],
            finished: vec![],
            stats: rllm_scheduler::SchedulerStats::default(),
        };
        for w in [&mut eager_worker, &mut graph_worker] {
            let b = w.model_runner_mut().build_tensors(&prefill_out)?;
            let meta = w.model_runner().build_attention_metadata(&b);
            let dev = w.worker_model_device().unwrap().clone();
            let ids = candle_core::Tensor::new(&b.token_ids[..], &dev)?
                .to_dtype(candle_core::DType::U32)?
                .reshape((1, b.token_ids.len()))?;
            let pos: Vec<usize> = b.positions.iter().map(|&p| p as usize).collect();
            let _ = w.forward_paged_batch(&ids, &pos, &meta, None)?;
            w.model_runner_mut().advance_computed(&r1, 4)?;
            w.model_runner_mut().advance_computed(&r2, 3)?;
            w.model_runner_mut().store_generated_token(&r1, 8)?;
            w.model_runner_mut().store_generated_token(&r2, 9)?;
        }

        // Fixed-shape decode (batch size 2), then completion shrinking to batch size 1.
        let steps = [(vec![r1, r2], vec![]), (vec![r1], vec![r2])];
        let tol = if model_cfg.dtype == rllm_core::dtype::DType::F32 { 1e-4 } else { 2e-2 };
        for (running, finished) in steps {
            let mut num_sched = HashMap::new();
            let mut bts = HashMap::new();
            for (idx, &rid) in running.iter().enumerate() {
                num_sched.insert(rid, 1);
                bts.insert(rid, vec![rllm_core::ids::BlockId(idx as u32)]);
            }
            let out = rllm_scheduler::SchedulerOutput {
                scheduled_new: vec![],
                scheduled_cached: vec![],
                num_cached_tokens: HashMap::new(),
                scheduled_running: running.clone(),
                continuing_prefill: vec![],
                num_scheduled_tokens: num_sched,
                block_tables: bts,
                token_budget_used: running.len(),
                preempted: vec![],
                finished,
                stats: rllm_scheduler::SchedulerStats::default(),
            };

            let eb = eager_worker.model_runner_mut().build_tensors(&out)?;
            let emeta = eager_worker.model_runner().build_attention_metadata(&eb);
            let edev = eager_worker.worker_model_device().unwrap().clone();
            let eids = candle_core::Tensor::new(&eb.token_ids[..], &edev)?
                .to_dtype(candle_core::DType::U32)?
                .reshape((1, eb.token_ids.len()))?;
            let epos: Vec<usize> = eb.positions.iter().map(|&p| p as usize).collect();
            let eager_logits = eager_worker
                .forward_paged_batch(&eids, &epos, &emeta, None)?
                .to_device(&candle_core::Device::Cpu)?
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let gb = graph_worker.model_runner_mut().build_tensors(&out)?;
            let graph_logits = graph_worker
                .try_replay_cuda_graph_decode(&gb)
                .map_err(|r| anyhow::anyhow!("expected graph replay, got fallback: {r}"))?
                .to_device(&candle_core::Device::Cpu)?
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            assert_eq!(eager_logits.len(), graph_logits.len());
            let vocab = model_cfg.vocab_size;
            for (seq, (erow, grow)) in
                eager_logits.chunks(vocab).zip(graph_logits.chunks(vocab)).enumerate()
            {
                let max_err =
                    erow.iter().zip(grow).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < tol, "seq {seq} max logit error {max_err} >= {tol}");
                let e_tok = erow
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                let g_tok = grow
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                assert_eq!(e_tok, g_tok, "seq {seq} argmax token mismatch");
                eager_worker.model_runner_mut().store_generated_token(&running[seq], e_tok)?;
                eager_worker.model_runner_mut().advance_computed(&running[seq], 1)?;
                graph_worker.model_runner_mut().store_generated_token(&running[seq], g_tok)?;
                graph_worker.model_runner_mut().advance_computed(&running[seq], 1)?;
            }
        }

        // Preemption in a decode step must fall back to eager instead of replaying a graph.
        let r3 = RequestId::new();
        graph_worker.model_runner_mut().add_request(r3, vec![1, 2]);
        let preempt_out = rllm_scheduler::SchedulerOutput {
            scheduled_new: vec![],
            scheduled_cached: vec![],
            num_cached_tokens: HashMap::new(),
            scheduled_running: vec![r1],
            continuing_prefill: vec![],
            num_scheduled_tokens: HashMap::from([(r1, 1)]),
            block_tables: HashMap::from([(r1, vec![rllm_core::ids::BlockId(0)])]),
            token_budget_used: 1,
            preempted: vec![r3],
            finished: vec![],
            stats: rllm_scheduler::SchedulerStats::default(),
        };
        let preempt_batch = graph_worker.model_runner_mut().build_tensors(&preempt_out)?;
        assert_eq!(
            graph_worker.try_replay_cuda_graph_decode(&preempt_batch).err(),
            Some(crate::model_runner::CudaGraphFallbackReason::PreemptionInStep)
        );
        assert_eq!(graph_worker.cuda_graphs.num_captured(), 2);

        // Lifecycle invalidation on sleep drops all captured graph handles.
        graph_worker.sleep(1)?;
        assert_eq!(graph_worker.cuda_graphs.num_captured(), 0);
        Ok(())
    }
    #[cfg(all(has_cuda, feature = "candle-backend"))]
    mod v19 {
        use rllm_core::dtype::DType;

        use super::*;

        /// Most sequences in one batch. Each owns 40 cache blocks, 640 tokens.
        const MAX_BATCH: usize = 8;

        /// Load the checkpoint, in `dtype` instead of its own precision if given.
        fn load_worker(dtype: Option<DType>) -> anyhow::Result<Worker> {
            let dir = std::env::var("RLLM17_MODEL_DIR")?;
            let mut cfg = rllm_model::hf_config::parse_hf_config(
                &std::path::Path::new(&dir).join("config.json"),
            )?;
            cfg.model_id = dir;
            cfg.dtype = dtype.unwrap_or(cfg.dtype);
            anyhow::ensure!(cfg.max_model_len >= 528 && cfg.vocab_size > 64);
            let mut worker = Worker::new(0, cfg, Device::cuda(0), 16);
            worker.set_cuda_graph_replay_enabled(false);
            worker.load_model_weights()?;
            Ok(worker)
        }

        fn cache(worker: &mut Worker, dtype: DType) -> anyhow::Result<KVCacheConfig> {
            let cfg = worker.model_config();
            let config = KVCacheConfig {
                num_blocks: 40 * MAX_BATCH,
                spec: KVCacheSpec {
                    block_size: 16,
                    num_layers: cfg.num_layers,
                    num_kv_heads: cfg.num_kv_heads,
                    head_dim: cfg.head_dim,
                    dtype,
                    sliding_window: None,
                },
            };
            if dtype == DType::INT8 {
                let path = std::env::var("RLLM19_CALIBRATION_TOKENS")?;
                worker.set_int8_calibration_tokens(crate::calibration::load_calibration_tokens(
                    std::path::Path::new(&path),
                )?)?;
                worker.calibrate_kv_cache(&config.spec)?;
            }
            worker.initialize_kv_cache(&config)?;
            Ok(config)
        }

        fn batch(start: usize, count: usize, size: usize) -> crate::batch::InputBatch {
            batch_with(start, count, size, 11)
        }

        /// The first sequence is the same for any `salt`; its neighbours are not.
        fn batch_with(
            start: usize,
            count: usize,
            size: usize,
            salt: usize,
        ) -> crate::batch::InputBatch {
            let mut b = decode_batch_for((0..size).map(|_| RequestId::new()).collect());
            b.token_ids = (0..size)
                .flat_map(|seq| {
                    (start..start + count).map(move |p| 1 + ((p * 7 + seq * salt) % 63) as u32)
                })
                .collect();
            b.positions =
                (0..size).flat_map(|_| (start..start + count).map(|p| p as u32)).collect();
            b.seq_lens = vec![(start + count) as u32; size];
            b.tokens_per_seq = vec![count; size];
            b.is_prefill = vec![count > 1; size];
            b.num_prefill_tokens = if count > 1 { count * size } else { 0 };
            b.num_decode_tokens = if count == 1 { size } else { 0 };
            b.max_num_blocks_per_seq = (start + count).div_ceil(16);
            b.block_tables = (0..size)
                .map(|seq| {
                    (0..b.max_num_blocks_per_seq).map(|block| (seq * 40 + block) as u32).collect()
                })
                .collect();
            b.slot_mappings = (0..size)
                .flat_map(|seq| (start..start + count).map(move |p| (seq * 640 + p) as i64))
                .collect();
            b
        }

        fn host(tensor: candle_core::Tensor) -> anyhow::Result<Vec<f32>> {
            Ok(tensor
                .to_device(&candle_core::Device::Cpu)?
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1()?)
        }

        fn eager(worker: &Worker, b: &crate::batch::InputBatch) -> anyhow::Result<Vec<f32>> {
            let mut meta = worker.model_runner().build_attention_metadata(b);
            meta.logit_positions =
                Some((1..=b.num_seqs).map(|s| s * b.tokens_per_seq[0] - 1).collect());
            let dev = worker.worker_model_device().unwrap();
            let ids = candle_core::Tensor::new(b.token_ids.as_slice(), dev)?
                .reshape((1, b.token_ids.len()))?;
            let pos = b.positions.iter().map(|&p| p as usize).collect::<Vec<_>>();
            host(worker.forward_paged_batch(&ids, &pos, &meta, None)?)
        }

        /// How far the logits `b` of one token are from `a`.
        struct Drift {
            max_error: f32,
            /// Error norm relative to the spread of `a`: about 1 for unrelated logits.
            relative: f32,
            top_changed: bool,
        }

        fn compare(label: &str, a: &[f32], b: &[f32]) -> Drift {
            assert_eq!(a.len(), b.len());
            assert!(a.iter().chain(b).all(|v| v.is_finite()), "{label}: NaN/Inf");
            let top_and_gap = |row: &[f32]| {
                let top = (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
                let second = (0..row.len()).filter(|&i| i != top).map(|i| row[i]);
                (top, row[top] - second.fold(f32::NEG_INFINITY, f32::max))
            };
            let ((top_a, gap_a), (top_b, gap_b)) = (top_and_gap(a), top_and_gap(b));
            let mean = a.iter().sum::<f32>() / a.len() as f32;
            let norm = |values: &mut dyn Iterator<Item = f32>| values.map(|v| v * v).sum::<f32>();
            let spread = norm(&mut a.iter().map(|v| v - mean)).sqrt();
            let drift = Drift {
                max_error: a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max),
                relative: norm(&mut a.iter().zip(b).map(|(a, b)| a - b)).sqrt() / spread,
                top_changed: top_a != top_b,
            };
            println!(
                "{label}: max_logit_difference={} relative={:.5} top1_top2_gap={gap_a}/{gap_b} \
                 top_changed={}",
                drift.max_error, drift.relative, drift.top_changed
            );
            drift
        }

        fn prompt(
            worker: &mut Worker,
            config: &KVCacheConfig,
            chunks: &[usize],
            size: usize,
            salt: usize,
        ) -> anyhow::Result<Vec<f32>> {
            // Reallocation retains the worker's calibrated INT8 scales.
            worker.initialize_kv_cache(config)?;
            let mut start = 0;
            let mut logits = Vec::new();
            for &count in chunks {
                logits = eager(worker, &batch_with(start, count, size, salt))?;
                start += count;
            }
            logits.truncate(worker.model_config().vocab_size);
            Ok(logits)
        }

        /// Separates rounding from logic errors when a request shares its batch.
        ///
        /// Rounding depends on the shape of a batch but not on its contents, so
        /// replacing the neighbours' tokens must not change a single bit. Changing
        /// the batch size does change rounding: drift must then shrink with the
        /// model's precision. Lossy caches keep more of it because a tiny change
        /// can move a stored value by a whole quantization step.
        #[test]
        #[ignore = "requires NVIDIA GPU, RLLM17_MODEL_DIR and RLLM19_CALIBRATION_TOKENS"]
        fn paged_logits_batch_split_and_attention_diagnostics() -> anyhow::Result<()> {
            let mut failures = Vec::new();
            for model_dtype in [None, Some(DType::F32)] {
                let mut worker = load_worker(model_dtype)?;
                for dtype in [DType::F16, DType::FP8E4M3, DType::FP8E5M2, DType::INT8] {
                    let cfg = cache(&mut worker, dtype)?;
                    let name = format!("model {:?}, cache {dtype:?}", worker.model_config().dtype);
                    let mut check = |case: String, a: &[f32], b: &[f32], limit: f32| {
                        let label = format!("{name}, {case}");
                        let drift = compare(&label, a, b);
                        if drift.relative.is_nan() || drift.relative > limit {
                            failures.push(format!("{label}: {} > {limit}", drift.relative));
                        }
                    };
                    // Splitting a prompt changes the attention arithmetic, which
                    // stays F16, and a lossy cache amplifies that.
                    let split_limit = if dtype == DType::F16 { 0.05 } else { 0.25 };
                    // About five times the 0.0022 measured on an A100.
                    let exact = model_dtype.is_some() && dtype == DType::F16;
                    let batch_limit = if exact { 0.01 } else { split_limit };

                    let whole = prompt(&mut worker, &cfg, &[32], 1, 11)?;
                    let repeat = prompt(&mut worker, &cfg, &[32], 1, 11)?;
                    check("unchanged repeat".into(), &whole, &repeat, 0.0);

                    // A prompt alone, then prompt and decode steps, each against
                    // the same steps with neighbours.
                    for chunks in [&[32][..], &[32, 1, 1, 1, 1, 1, 1, 1, 1]] {
                        let alone = prompt(&mut worker, &cfg, chunks, 1, 11)?;
                        for size in [2, MAX_BATCH] {
                            let batched = prompt(&mut worker, &cfg, chunks, size, 11)?;
                            let case = format!("batch of {size}, {} steps", chunks.len());
                            check(case, &alone, &batched, batch_limit);
                            let others = prompt(&mut worker, &cfg, chunks, size, 29)?;
                            let case = format!("other neighbours, batch of {size}");
                            check(case, &batched, &others, 0.0);
                        }
                    }
                    for chunks in [&[16, 16][..], &[8, 8, 8, 8], &[5, 5, 5, 5, 5, 7]] {
                        let split = prompt(&mut worker, &cfg, chunks, 1, 11)?;
                        check(format!("split {chunks:?}"), &whole, &split, split_limit);
                    }
                    // Just below and at GEMM_MIN_TOKENS for the last chunk.
                    let seven = prompt(&mut worker, &cfg, &[25, 7], 1, 11)?;
                    let eight = prompt(&mut worker, &cfg, &[24, 8], 1, 11)?;
                    check("last chunk 7 or 8".into(), &seven, &eight, split_limit);
                }
            }
            assert!(failures.is_empty(), "{failures:#?}");
            Ok(())
        }

        #[test]
        #[ignore = "requires NVIDIA GPU, RLLM17_MODEL_DIR and RLLM19_CALIBRATION_TOKENS"]
        fn graph_decode_cache_formats_and_boundaries() -> anyhow::Result<()> {
            let mut worker = load_worker(None)?;
            let mut eager_worker = load_worker(None)?;
            worker.cuda_graphs =
                crate::model_runner::CudaGraphCapture::with_batch_sizes(vec![1, 2]);
            for dtype in [DType::F16, DType::FP8E4M3, DType::FP8E5M2, DType::INT8] {
                let cfg = cache(&mut worker, dtype)?;
                eager_worker.int8_kv_scales = worker.int8_kv_scales.clone();
                for size in [1, 2] {
                    eager_worker.initialize_kv_cache(&cfg)?;
                    worker.initialize_kv_cache(&cfg)?;
                    worker.set_cuda_graph_replay_enabled(true);
                    worker.warm_up()?;
                    assert_eq!(worker.cuda_graphs.num_captured(), 2);
                    eager(&worker, &batch(0, 248, size))?;
                    eager(&eager_worker, &batch(0, 248, size))?;
                    let mut changed = 0;
                    for position in 248..=520 {
                        let b = batch(position, 1, size);
                        // Independent KV histories, identical input tokens and scales.
                        let expected = eager(&eager_worker, &b)?;
                        let actual = host(
                            worker
                                .try_replay_cuda_graph_decode(&b)
                                .map_err(|r| anyhow::anyhow!("expected replay, got {r}"))?,
                        )?;
                        let vocab = worker.model_config().vocab_size;
                        for (a, b) in expected.chunks(vocab).zip(actual.chunks(vocab)) {
                            let label = format!("{dtype:?} bs={size} position={position}");
                            let drift = compare(&label, a, b);
                            // Both run the same kernels: allow two rounding steps of
                            // the largest logit, and a new top token only on a tie.
                            let peak = a.iter().fold(0.0f32, |peak, v| peak.max(v.abs()));
                            let step = match worker.model_config().dtype {
                                DType::F32 => 1e-5,
                                DType::BF16 => 1.0 / 128.0,
                                _ => 1.0 / 1024.0,
                            };
                            assert!(drift.max_error <= 2.0 * step * peak, "{label}: graph differs");
                            changed += usize::from(drift.top_changed);
                        }
                    }
                    println!("{dtype:?} bs={size}: {changed} near-tied top tokens changed");
                    worker.set_cuda_graph_replay_enabled(false);
                }
            }
            Ok(())
        }
    }
}
