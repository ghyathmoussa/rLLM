use anyhow::Result;
use rllm_cache::spec::KVCacheConfig;
use rllm_core::{ids::RequestId, request::SamplingParams};
use rllm_scheduler::SchedulerOutput;

pub trait Executor: Send + Sync {
    /// Initialize the device, load weights, and allocate the KV cache.
    ///
    /// The requested `kv_cache_configs[*].num_blocks` is treated as an upper
    /// bound; the executor profiles real GPU memory and may allocate fewer
    /// blocks to fit. Returns the **actual** number of GPU blocks allocated,
    /// which the caller must use to size the scheduler's block manager.
    fn initialize(
        &mut self,
        kv_cache_configs: &[KVCacheConfig],
        gpu_memory_utilization: f32,
    ) -> Result<usize>;
    fn determine_available_memory(&self) -> Result<usize>;
    fn execute_model(&mut self, scheduler_output: &SchedulerOutput) -> Result<ExecutorOutput>;
    fn add_request(
        &mut self,
        request_id: RequestId,
        prompt_token_ids: Vec<u32>,
        sampling_params: SamplingParams,
        lora_adapter_id: Option<String>,
    ) -> Result<()>;
    fn abort_request(&mut self, _request_id: &RequestId) {}
    fn shutdown(&mut self);

    /// Loads a LoRA adapter from a directory containing
    /// `adapter_config.json` and `adapter_model.safetensors`, registering
    /// it under `adapter_id` for later requests to select via
    /// `add_request`'s `lora_adapter_id`.
    fn load_lora_adapter(&mut self, adapter_id: &str, dir: &std::path::Path) -> Result<()> {
        let _ = (adapter_id, dir);
        anyhow::bail!("this executor does not support Multi-LoRA")
    }

    /// Unregisters a loaded LoRA adapter. Returns `false` if no adapter
    /// was registered under that id.
    fn unload_lora_adapter(&mut self, _adapter_id: &str) -> bool {
        false
    }

    /// Lists the ids of all currently loaded LoRA adapters.
    fn loaded_lora_adapter_ids(&self) -> Vec<String> {
        Vec::new()
    }

    /// Stable namespace for the currently loaded contents of an adapter id.
    /// The scheduler folds this into prefix-cache salt so reloading changed
    /// weights under the same public name cannot hit KV blocks from an older
    /// generation.
    fn lora_cache_namespace(&self, _adapter_id: &str) -> Option<String> {
        None
    }
}

#[derive(Debug)]
pub struct ExecutorOutput {
    /// Per-request outputs. In the base case (no speculative decoding),
    /// each entry contains exactly 1 token. With speculative decoding,
    /// a single forward pass can produce multiple accepted tokens.
    pub per_request_outputs: Vec<PerRequestOutput>,
}

impl ExecutorOutput {
    pub fn empty() -> Self {
        Self { per_request_outputs: Vec::new() }
    }

    /// Returns true when no outputs were produced.
    pub fn is_empty(&self) -> bool {
        self.per_request_outputs.is_empty()
    }

    /// Total number of output tokens across all requests.
    pub fn num_tokens(&self) -> usize {
        self.per_request_outputs.iter().map(|o| o.token_ids.len()).sum()
    }

    /// Convenience: flat list of all sampled token IDs.
    pub fn all_token_ids(&self) -> Vec<u32> {
        self.per_request_outputs.iter().flat_map(|o| o.token_ids.iter().copied()).collect()
    }

    /// Convenience: flat list of all logprobs.
    pub fn all_logprobs(&self) -> Vec<Option<f32>> {
        self.per_request_outputs.iter().flat_map(|o| o.logprobs.iter().copied()).collect()
    }
}

#[derive(Debug)]
pub struct PerRequestOutput {
    pub request_id: RequestId,
    pub token_ids: Vec<u32>,
    pub logprobs: Vec<Option<f32>>,
}
