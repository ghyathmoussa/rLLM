use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use rllm_core::{config::ModelConfig, ids::RequestId};
use rllm_kernels::AttentionMetadata;
use rllm_sampling::Sampler;
use rllm_scheduler::SchedulerOutput;
use rllm_tensor::PinnedBuffer;

use crate::batch::InputBatch;

/// Per-request state tracked by the model runner across steps.
#[derive(Debug, Clone)]
struct RunnerRequestState {
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    num_computed_tokens: usize,
    #[cfg(feature = "candle-backend")]
    kv_cache: Vec<Option<(candle_core::Tensor, candle_core::Tensor)>>,
}

impl RunnerRequestState {
    fn new(prompt_token_ids: Vec<u32>, _num_layers: usize) -> Self {
        Self {
            prompt_token_ids,
            generated_token_ids: Vec::new(),
            num_computed_tokens: 0,
            #[cfg(feature = "candle-backend")]
            kv_cache: vec![None; _num_layers],
        }
    }

    fn _total_tokens(&self) -> usize {
        self.prompt_token_ids.len() + self.generated_token_ids.len()
    }
}

/// Builds input tensors and attention metadata from scheduler output.
///
/// The runner maintains per-request token state (prompt + generated tokens)
/// internally because `SchedulerOutput` only carries structural data
/// (which requests, token counts, block tables), not actual token IDs.
pub struct ModelRunner {
    #[allow(dead_code)]
    model_config: ModelConfig,
    #[allow(dead_code)]
    block_size: usize,
    request_states: HashMap<RequestId, RunnerRequestState>,
    /// Pinned host buffer for async CPU copy of output token IDs.
    output_buffer: PinnedBuffer,
    /// Cached output from last model execution for async copy.
    cached_sampled_ids: Vec<u32>,
    /// Sampler for token generation. Can be replaced with a seeded sampler.
    sampler: Sampler,
    /// Per-request cached logits from the last model forward pass.
    cached_logits: HashMap<RequestId, Vec<f32>>,
    /// Per-request sampling params (set by executor when adding requests).
    request_sampling_params: HashMap<RequestId, rllm_core::request::SamplingParams>,
    /// EOS token ID for the loaded model.
    eos_token_id: u32,
    /// Speculative draft tokens per request, set by executor before building tensors.
    speculative_drafts: HashMap<RequestId, Vec<u32>>,
    /// Whether the most recent `build_tensors` call saw any preempted requests.
    last_step_had_preemption: bool,
    /// Whether the most recent `build_tensors` call saw any finished requests.
    last_step_had_finished: bool,
    /// Requests whose prompt hit the prefix cache and have not yet completed
    /// their first decode step after the prefix-cache transition.
    prefix_cached_transition_requests: HashSet<RequestId>,
    /// Whether the most recent `build_tensors` call included a decode sequence
    /// transitioning from a prefix-cached prompt.
    last_step_had_prefix_cache_transition: bool,
}

impl ModelRunner {
    pub fn new(model_config: ModelConfig, block_size: usize) -> Self {
        let output_buffer = PinnedBuffer::alloc_typed::<u32>(4096);
        Self {
            model_config,
            block_size,
            request_states: HashMap::new(),
            output_buffer,
            cached_sampled_ids: Vec::new(),
            sampler: Sampler::new(),
            cached_logits: HashMap::new(),
            request_sampling_params: HashMap::new(),
            eos_token_id: 0,
            speculative_drafts: HashMap::new(),
            last_step_had_preemption: false,
            last_step_had_finished: false,
            prefix_cached_transition_requests: HashSet::new(),
            last_step_had_prefix_cache_transition: false,
        }
    }

    /// Register a new request with its prompt tokens.
    pub fn add_request(&mut self, request_id: RequestId, prompt_token_ids: Vec<u32>) {
        let num_layers = self.model_config.num_layers;
        self.request_states
            .insert(request_id, RunnerRequestState::new(prompt_token_ids, num_layers));
    }

    /// Set speculative draft tokens for a request (used before building tensors).
    pub fn set_speculative_drafts(&mut self, request_id: RequestId, drafts: Vec<u32>) {
        self.speculative_drafts.insert(request_id, drafts);
    }

    /// Take and remove speculative draft tokens for a request.
    pub fn take_speculative_drafts(&mut self, request_id: &RequestId) -> Option<Vec<u32>> {
        self.speculative_drafts.remove(request_id)
    }

    /// Check if a request has speculative draft tokens set.
    pub fn has_speculative_drafts(&self, request_id: &RequestId) -> bool {
        self.speculative_drafts.contains_key(request_id)
    }

    /// Remove a finished or preempted request.
    pub fn remove_request(&mut self, request_id: &RequestId) {
        self.request_states.remove(request_id);
        self.cached_logits.remove(request_id);
        self.request_sampling_params.remove(request_id);
        self.speculative_drafts.remove(request_id);
        self.prefix_cached_transition_requests.remove(request_id);
    }

    #[cfg(feature = "candle-backend")]
    pub fn get_kv_cache_mut(
        &mut self,
        request_id: &RequestId,
    ) -> Option<&mut Vec<Option<(candle_core::Tensor, candle_core::Tensor)>>> {
        self.request_states.get_mut(request_id).map(|s| &mut s.kv_cache)
    }

    /// Truncate per-request eager Candle KV cache tensors back to `valid_len`
    /// along the sequence dimension (dim 2) after speculative draft rejection
    /// or a failed step.
    #[cfg(feature = "candle-backend")]
    pub fn truncate_kv_cache(&mut self, request_id: &RequestId, valid_len: usize) -> Result<()> {
        let state = self
            .request_states
            .get_mut(request_id)
            .ok_or_else(|| anyhow::anyhow!("request {:?} not found", request_id))?;

        for (layer_idx, layer_kv) in state.kv_cache.iter_mut().enumerate() {
            if valid_len == 0 {
                *layer_kv = None;
                continue;
            }
            if let Some((k, v)) = layer_kv.as_mut() {
                let k_len = k.dim(2).with_context(|| {
                    format!(
                        "reading key cache seq dim for request {:?} layer {layer_idx}",
                        request_id
                    )
                })?;
                let v_len = v.dim(2).with_context(|| {
                    format!(
                        "reading value cache seq dim for request {:?} layer {layer_idx}",
                        request_id
                    )
                })?;
                anyhow::ensure!(
                    k_len == v_len,
                    "KV cache length mismatch for request {:?} layer {layer_idx}: k={k_len}, v={v_len}",
                    request_id
                );
                anyhow::ensure!(
                    valid_len <= k_len,
                    "cannot truncate KV cache for request {:?} layer {layer_idx} to {valid_len}: current length is {k_len}",
                    request_id
                );
                if k_len > valid_len {
                    *k = k.narrow(2, 0, valid_len)?.contiguous()?;
                    *v = v.narrow(2, 0, valid_len)?.contiguous()?;
                }
            }
        }
        Ok(())
    }

    /// Store a generated token for a running request.
    pub fn store_generated_token(&mut self, request_id: &RequestId, token_id: u32) -> Result<()> {
        let state = self
            .request_states
            .get_mut(request_id)
            .ok_or_else(|| anyhow::anyhow!("request {:?} not found", request_id))?;
        state.generated_token_ids.push(token_id);
        Ok(())
    }

    /// Advance computed tokens after a prefill step (no new generated token yet).
    pub fn advance_computed(&mut self, request_id: &RequestId, n_tokens: usize) -> Result<()> {
        let state = self
            .request_states
            .get_mut(request_id)
            .ok_or_else(|| anyhow::anyhow!("request {:?} not found", request_id))?;
        state.num_computed_tokens += n_tokens;
        Ok(())
    }

    /// Get the number of computed tokens for a request.
    pub fn num_computed(&self, request_id: &RequestId) -> usize {
        self.request_states.get(request_id).map(|s| s.num_computed_tokens).unwrap_or(0)
    }

    /// Get the prompt length for a request.
    pub fn prompt_len(&self, request_id: &RequestId) -> usize {
        self.request_states.get(request_id).map(|s| s.prompt_token_ids.len()).unwrap_or(0)
    }

    /// Check if a request is tracked.
    pub fn has_request(&self, request_id: &RequestId) -> bool {
        self.request_states.contains_key(request_id)
    }

    /// Whether the most recent [`Self::build_tensors`] call observed any
    /// preempted requests in `SchedulerOutput::preempted`.
    pub fn last_step_had_preemption(&self) -> bool {
        self.last_step_had_preemption
    }

    /// Whether the most recent [`Self::build_tensors`] call observed any
    /// finished requests in `SchedulerOutput::finished`.
    pub fn last_step_had_finished(&self) -> bool {
        self.last_step_had_finished
    }

    /// Whether the most recent [`Self::build_tensors`] call decoded a sequence
    /// transitioning from a prefix-cached prompt.
    pub fn last_step_had_prefix_cache_transition(&self) -> bool {
        self.last_step_had_prefix_cache_transition
    }

    /// Build flat input tensors from a `SchedulerOutput`.
    ///
    /// Processes requests in order: prefill (new + cached) then decode (running).
    /// For prefill requests, selects the prompt token slice starting at
    /// `num_computed_tokens`. For decode requests, uses the last generated token.
    pub fn build_tensors(&mut self, scheduler_output: &SchedulerOutput) -> Result<InputBatch> {
        self.last_step_had_preemption = !scheduler_output.preempted.is_empty();
        self.last_step_had_finished = !scheduler_output.finished.is_empty();
        self.last_step_had_prefix_cache_transition = false;

        // Clean up finished requests. A preempted request stays registered but
        // its generated history is folded into the prompt and its KV state is
        // reset so the scheduler can safely prefill it again.
        for rid in &scheduler_output.finished {
            self.remove_request(rid);
        }
        for rid in &scheduler_output.preempted {
            self.prefix_cached_transition_requests.remove(rid);
            self.speculative_drafts.remove(rid);
            if let Some(state) = self.request_states.get_mut(rid) {
                state.prompt_token_ids.append(&mut state.generated_token_ids);
                state.num_computed_tokens = 0;
                #[cfg(feature = "candle-backend")]
                state.kv_cache.iter_mut().for_each(|layer| *layer = None);
                self.cached_logits.remove(rid);
            }
        }

        // Prefill starts after the blocks supplied by the prefix cache.
        for (rid, &cached) in &scheduler_output.num_cached_tokens {
            if cached > 0 {
                self.prefix_cached_transition_requests.insert(*rid);
            }
            if let Some(state) = self.request_states.get_mut(rid) {
                state.num_computed_tokens = cached;
            }
        }

        // A fully cached prompt has no token rows in this batch, but the next
        // decode position still starts after its cached prefix.
        for rid in &scheduler_output.scheduled_cached {
            self.prefix_cached_transition_requests.insert(*rid);
            if let Some(state) = self.request_states.get_mut(rid) {
                state.num_computed_tokens = state.prompt_token_ids.len();
            }
        }

        if scheduler_output.num_scheduled() == 0 {
            return Ok(InputBatch::empty());
        }

        // Collect all scheduled request IDs in order: new, then cached, then running.
        let mut ordered_ids: Vec<RequestId> = Vec::new();
        ordered_ids.extend_from_slice(&scheduler_output.scheduled_new);
        // scheduled_cached requests are fully cached (no tokens to process)
        // but they may transition to decode next step, so skip them here.
        ordered_ids.extend_from_slice(&scheduler_output.scheduled_running);

        let mut request_ids = Vec::new();
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut seq_lens = Vec::new();
        let mut block_tables = Vec::new();
        let mut slot_mappings = Vec::new();
        let mut tokens_per_seq = Vec::new();
        let mut is_prefill = Vec::new();
        let mut num_prefill_tokens = 0usize;
        let mut num_decode_tokens = 0usize;
        let mut max_num_blocks_per_seq = 0usize;

        // Prefill = first chunk (new) or a later chunk of a chunked prefill.
        let new_set: HashSet<RequestId> = scheduler_output
            .scheduled_new
            .iter()
            .chain(scheduler_output.continuing_prefill.iter())
            .copied()
            .collect();

        for rid in &ordered_ids {
            let state = match self.request_states.get(rid) {
                Some(s) => s,
                None => {
                    // Request state not found — may not have been added yet.
                    // Skip silently; the engine core should call add_request first.
                    continue;
                }
            };

            let n_scheduled = scheduler_output.num_scheduled_tokens.get(rid).copied().unwrap_or(0);

            if n_scheduled == 0 {
                continue;
            }

            let is_pref = new_set.contains(rid);
            let computed = state.num_computed_tokens;

            // Determine tokens and positions for this request.
            let mut req_tokens;
            let req_positions;

            if is_pref {
                // Prefill: take prompt tokens from computed offset.
                let start = computed;
                let end = (start + n_scheduled).min(state.prompt_token_ids.len());
                if start >= state.prompt_token_ids.len() {
                    continue;
                }
                req_tokens = state.prompt_token_ids[start..end].to_vec();
                req_positions = (start..end)
                    .map(|p| u32::try_from(p).context("position exceeds u32"))
                    .collect::<Result<Vec<_>>>()?;
                num_prefill_tokens += req_tokens.len();
            } else {
                // Decode: last generated token, possibly extended with speculative drafts.
                if self.prefix_cached_transition_requests.remove(rid) {
                    self.last_step_had_prefix_cache_transition = true;
                }
                let last_token = state
                    .generated_token_ids
                    .last()
                    .copied()
                    .unwrap_or_else(|| *state.prompt_token_ids.last().unwrap_or(&0));
                req_tokens = vec![last_token];

                // Consume speculative draft tokens for this step only (never
                // leave stale drafts for subsequent steps) and cap to the
                // scheduler's allocated token budget for this sequence.
                let max_drafts = n_scheduled.saturating_sub(1);
                if let Some(drafts) = self.speculative_drafts.remove(rid) {
                    let take_len = drafts.len().min(max_drafts);
                    req_tokens.extend_from_slice(&drafts[..take_len]);
                }

                let n_req = req_tokens.len();
                req_positions = (0..n_req)
                    .map(|j| u32::try_from(computed + j).context("position exceeds u32"))
                    .collect::<Result<Vec<_>>>()?;
                num_decode_tokens += n_req;
            }

            let n_tokens = req_tokens.len();
            let seq_len = u32::try_from(computed + n_tokens).context("seq_len exceeds u32")?;

            // Get block table and compute slot mappings.
            let bt: Vec<u32> = scheduler_output
                .block_tables
                .get(rid)
                .map(|ids| ids.iter().map(|b| b.0).collect())
                .unwrap_or_default();

            max_num_blocks_per_seq = max_num_blocks_per_seq.max(bt.len());

            let slots = compute_slot_mappings(&req_positions, &bt, self.block_size);

            request_ids.push(*rid);
            token_ids.extend_from_slice(&req_tokens);
            positions.extend_from_slice(&req_positions);
            seq_lens.push(seq_len);
            block_tables.push(bt);
            slot_mappings.extend_from_slice(&slots);
            tokens_per_seq.push(n_tokens);
            is_prefill.push(is_pref);
        }

        Ok(InputBatch {
            request_ids,
            token_ids,
            positions,
            seq_lens,
            block_tables,
            slot_mappings,
            num_prefill_tokens,
            num_decode_tokens,
            num_seqs: tokens_per_seq.len(),
            max_num_blocks_per_seq,
            tokens_per_seq,
            is_prefill,
        })
    }

    /// Build `AttentionMetadata` from an `InputBatch`.
    ///
    /// Sequences stay in batch order. Query rows, slots, and logits are laid out
    /// in that order, and it can interleave decodes with later prompt chunks, so
    /// regrouping here would attach rows to another sequence's cache blocks.
    pub fn build_attention_metadata(&self, batch: &InputBatch) -> AttentionMetadata {
        if batch.num_seqs == 0 {
            return AttentionMetadata::new();
        }

        // A decode row carries more than one token when it verifies drafts.
        let tokens_per_seq = batch.tokens_per_seq.iter().map(|&count| count as u32).collect();
        let block_tables = batch
            .block_tables
            .iter()
            .map(|table| table.iter().map(|&block| block as i32).collect())
            .collect();
        let mut meta = AttentionMetadata::for_prefill(
            batch.seq_lens.clone(),
            tokens_per_seq,
            block_tables,
            batch.max_num_blocks_per_seq,
        );
        meta.num_prefill_tokens = batch
            .tokens_per_seq
            .iter()
            .zip(&batch.is_prefill)
            .filter_map(|(&count, &is_prefill)| is_prefill.then_some(count))
            .sum();
        meta.num_decode_tokens =
            batch.tokens_per_seq.iter().sum::<usize>() - meta.num_prefill_tokens;
        meta.slot_mapping = batch.slot_mappings.clone();
        meta.detect_common_prefix_blocks();
        meta
    }

    /// Set the sampler (e.g., with a specific seed).
    pub fn set_sampler(&mut self, sampler: Sampler) {
        self.sampler = sampler;
    }

    /// Set the EOS token ID for the model.
    pub fn set_eos_token_id(&mut self, eos_token_id: u32) {
        self.eos_token_id = eos_token_id;
    }

    /// Store sampling params for a request (used by executor).
    pub fn set_sampling_params(
        &mut self,
        request_id: RequestId,
        params: rllm_core::request::SamplingParams,
    ) {
        self.request_sampling_params.insert(request_id, params);
    }

    /// Get the prompt and generated token IDs for a request (for sampling context).
    pub fn get_context_token_ids(&self, request_id: &RequestId) -> Option<(Vec<u32>, Vec<u32>)> {
        self.request_states
            .get(request_id)
            .map(|s| (s.prompt_token_ids.clone(), s.generated_token_ids.clone()))
    }

    /// Get the sampling params for a request.
    pub fn get_sampling_params(
        &self,
        request_id: &RequestId,
    ) -> Option<&rllm_core::request::SamplingParams> {
        self.request_sampling_params.get(request_id)
    }

    /// Get a mutable reference to the sampler.
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    /// Get the model's vocab size from config.
    pub fn vocab_size(&self) -> usize {
        self.model_config.vocab_size
    }

    /// Write K/V to cache during forward.
    ///
    /// When CUDA is available, calls the `cache_write_f16` FFI kernel to scatter
    /// new K/V data into the physical cache at slot-mapped positions.
    /// Without CUDA, this is a no-op (the candle model manages its own KV cache).
    pub fn write_kv_to_cache(&mut self) -> Result<()> {
        // CUDA-gated: when has_cuda is enabled and GPU cache pointers are set,
        // call rllm_kernels::cache_ops::cache_write_f16 with the appropriate
        // pointers and metadata from the current InputBatch.
        // For now, the candle model manages its own KV cache internally,
        // so this is a no-op when using the candle backend.
        Ok(())
    }

    /// Run PagedAttention for decode.
    ///
    /// When CUDA is available, calls the paged attention decode/prefill FFI
    /// kernels. Without CUDA, the candle model's built-in attention is used.
    pub fn run_paged_attention(&mut self) -> Result<()> {
        // CUDA-gated: when has_cuda is enabled and GPU cache pointers are set,
        // call rllm_kernels::attention::paged_attention_decode_f16 or
        // paged_attention_prefill_f16 depending on the batch composition.
        // For now, the candle model handles attention internally.
        Ok(())
    }

    /// Return logits for the sampled positions from the last forward pass.
    ///
    /// Returns an empty vec if no logits have been cached.
    pub fn return_logits(&self, request_id: &RequestId) -> Vec<f32> {
        self.cached_logits.get(request_id).cloned().unwrap_or_default()
    }

    /// Store logits from a model forward pass for a specific request.
    pub fn store_logits(&mut self, request_id: RequestId, logits: Vec<f32>) {
        self.cached_logits.insert(request_id, logits);
    }

    /// Cache execution model state if sampling is separated from forward.
    pub fn cache_execute_model_state(&mut self, sampled_ids: Vec<u32>) {
        self.cached_sampled_ids = sampled_ids;
    }

    /// Async copy sampled token IDs to a pinned host buffer.
    ///
    /// Returns the copied token IDs from the pinned buffer.
    pub fn async_output_copy(&mut self, sampled_ids: &[u32]) -> Result<Vec<u32>> {
        if sampled_ids.is_empty() {
            return Ok(vec![]);
        }

        // Resize pinned buffer if needed.
        let needed = std::mem::size_of_val(sampled_ids);
        if self.output_buffer.len() < needed {
            self.output_buffer = PinnedBuffer::alloc_typed::<u32>(sampled_ids.len().max(4096));
        }

        // Copy to pinned buffer (simulates async GPU→CPU copy).
        unsafe {
            let dst = self.output_buffer.as_mut_ptr() as *mut u32;
            std::ptr::copy_nonoverlapping(sampled_ids.as_ptr(), dst, sampled_ids.len());
        }

        // Read back from pinned buffer.
        let result = unsafe {
            let src = self.output_buffer.as_ptr() as *const u32;
            std::slice::from_raw_parts(src, sampled_ids.len()).to_vec()
        };

        Ok(result)
    }

    /// Model-runner hook for serving-level CUDA decode graph capture.
    ///
    /// An isolated `cudarc` RAII capture/replay primitive exists on
    /// [`CudaGraphInstance`] / [`CudaGraphCapture`], and paged attention is
    /// implemented for CUDA execution, but serving-level capture and replay
    /// remain disabled until non-default stream initialization and
    /// address-stable device buffers are wired (see `docs/plans/v1.7.0/PLAN.md`).
    pub fn capture_cuda_graph(&mut self) -> Result<()> {
        tracing::debug!(
            "Serving-level CUDA graph capture is disabled; isolated primitive exists on CudaGraphInstance"
        );
        Ok(())
    }
}

// ── CUDA Graph Capture Infrastructure ────────────────────────────────────

/// Explicit reason why a decode step fell back to eager execution instead of
/// replaying a captured CUDA graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CudaGraphFallbackReason {
    #[error("CUDA graphs are disabled")]
    Disabled,
    #[error("batch is empty")]
    EmptyBatch,
    #[error("batch contains prefill tokens; only decode-only batches are eligible")]
    ContainsPrefill,
    #[error("batch contains multi-token decode sequences (speculative verification)")]
    SpeculativeDecode,
    #[error("batch has active LoRA adapters; CUDA graph LoRA routing is not wired")]
    ActiveLora,
    #[error("scheduler step included preemption; falling back to eager execution")]
    PreemptionInStep,
    #[error("decode batch includes a prefix-cache transition; falling back to eager execution")]
    PrefixCacheTransition,
    #[error(
        "KV cache generation changed since graph capture (captured {captured_generation}, current {current_generation})"
    )]
    KvCacheGenerationChanged { captured_generation: u64, current_generation: u64 },
    #[error("no CUDA graph configured for exact batch size {batch_size}")]
    ShapeNotCaptured { batch_size: usize },
    #[error("CUDA graph slot for batch size {batch_size} is not captured")]
    GraphNotCaptured { batch_size: usize },
    #[error("CUDA graph capture requires a non-default CUDA stream")]
    UnsupportedStream,
    #[error("CUDA graph decode is unsupported for this model architecture")]
    UnsupportedArchitecture,
    #[error("CUDA graph decode is unsupported for this model dtype")]
    UnsupportedDtype,
    #[error("CUDA graph decode is unsupported for quantized models")]
    UnsupportedQuantization,
    #[error("CUDA graph decode requires paged attention and an allocated GPU KV cache")]
    PagedAttentionDisabled,
    #[error("CUDA graph decode requires a loaded model")]
    ModelNotLoaded,
    #[error("batch block table width {required} exceeds captured graph capacity {capacity}")]
    BlockTableCapacityExceeded { required: usize, capacity: usize },
    #[error("CUDA feature is not enabled in this build")]
    CudaFeatureDisabled,
    #[error("executor replay is not wired for stable device input/metadata/KV buffers")]
    ExecutorReplayNotWired,
}

/// Runtime context checked alongside [`InputBatch`] for conservative CUDA graph
/// decode eligibility.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CudaGraphDecodeContext {
    /// Whether any sequence in the batch has an active LoRA adapter.
    pub has_active_lora: bool,
    /// Whether the current scheduler step preempted any request.
    pub has_preemption: bool,
    /// Whether any decode sequence in this step transitioned from a prefix cache hit.
    pub has_prefix_cache_transition: bool,
    /// Current worker KV cache generation, if tracked by the caller.
    pub kv_cache_generation: Option<u64>,
}

/// Pre-allocated, address-stable device buffers owned by a captured decode
/// CUDA graph slot.
///
/// Allocated once on the model's non-default CUDA stream before capture and
/// updated in place before each `cuGraphLaunch` so kernel nodes baked into the
/// graph always read from and write to unchanging device addresses.
#[cfg(all(has_cuda, feature = "candle-backend"))]
pub struct CudaGraphDecodeBuffers {
    pub batch_size: usize,
    pub max_blocks_per_seq: usize,
    pub num_splits: usize,
    pub vocab_size: usize,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    pub input_ids: candle_core::Tensor,
    pub positions: candle_core::Tensor,
    pub logits: candle_core::Tensor,
    slot_mapping: cudarc::driver::CudaSlice<i64>,
    block_tables: cudarc::driver::CudaSlice<i32>,
    items: cudarc::driver::CudaSlice<i32>,
    partials: cudarc::driver::CudaSlice<f32>,
}

#[cfg(all(has_cuda, feature = "candle-backend"))]
impl std::fmt::Debug for CudaGraphDecodeBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaGraphDecodeBuffers")
            .field("batch_size", &self.batch_size)
            .field("max_blocks_per_seq", &self.max_blocks_per_seq)
            .field("vocab_size", &self.vocab_size)
            .field("logits_dtype", &self.logits.dtype())
            .finish()
    }
}

#[cfg(all(has_cuda, feature = "candle-backend"))]
impl CudaGraphDecodeBuffers {
    /// Allocate fixed-shape device buffers on a non-default Candle CUDA device.
    ///
    /// `slot_mapping` is initialized to `-1` (skip KV writes during warmup/capture),
    /// `block_tables` to `0` in column 0 / `-1` elsewhere, and `seq_lens` to `1`.
    pub fn new(
        batch_size: usize,
        max_blocks_per_seq: usize,
        attention_shape: &rllm_kernels::fast_attention::AttentionShape,
        vocab_size: usize,
        logits_dtype: candle_core::DType,
        device: &candle_core::Device,
    ) -> Result<Self> {
        anyhow::ensure!(batch_size > 0, "CUDA graph decode batch_size must be positive");
        anyhow::ensure!(max_blocks_per_seq > 0, "max_blocks_per_seq must be positive");
        anyhow::ensure!(vocab_size > 0, "vocab_size must be positive");

        let stream = match device {
            candle_core::Device::Cuda(cuda_dev) => cuda_dev.cuda_stream(),
            _ => anyhow::bail!("CudaGraphDecodeBuffers requires a Candle CUDA device"),
        };
        anyhow::ensure!(
            !stream.cu_stream().is_null(),
            "{}",
            CudaGraphFallbackReason::UnsupportedStream
        );

        let input_ids =
            candle_core::Tensor::zeros((1, batch_size), candle_core::DType::U32, device)?;
        let positions = candle_core::Tensor::zeros((batch_size,), candle_core::DType::U32, device)?;
        let logits = candle_core::Tensor::zeros((1, batch_size, vocab_size), logits_dtype, device)?;

        let init_slots = vec![-1i64; batch_size];
        let mut init_bt = vec![-1i32; batch_size * max_blocks_per_seq];
        for seq in 0..batch_size {
            init_bt[seq * max_blocks_per_seq] = 0;
        }
        let init_items: Vec<i32> =
            (0..batch_size).flat_map(|seq| [seq as i32, seq as i32, 1]).collect();
        let num_splits = rllm_kernels::fast_attention::AttentionShape::splits(
            max_blocks_per_seq * attention_shape.block_size,
        );

        let slot_mapping = stream
            .clone_htod(&init_slots[..])
            .map_err(|e| anyhow::anyhow!("alloc slot_mapping buffer: {e}"))?;
        let block_tables = stream
            .clone_htod(&init_bt[..])
            .map_err(|e| anyhow::anyhow!("alloc block_tables buffer: {e}"))?;
        let items = stream
            .clone_htod(&init_items[..])
            .map_err(|e| anyhow::anyhow!("alloc decode items buffer: {e}"))?;
        let partials = stream
            .alloc_zeros::<f32>(attention_shape.partial_len(batch_size, num_splits))
            .map_err(|e| anyhow::anyhow!("alloc split partials buffer: {e}"))?;
        stream.synchronize().map_err(|e| anyhow::anyhow!("sync after buffer allocation: {e}"))?;

        Ok(Self {
            batch_size,
            max_blocks_per_seq,
            num_splits,
            vocab_size,
            stream,
            input_ids,
            positions,
            logits,
            slot_mapping,
            block_tables,
            items,
            partials,
        })
    }

    /// Return the stable raw device pointers for `PagedAttentionOp`.
    pub fn device_meta(&self) -> rllm_model::layers::PagedDecodeDeviceMeta {
        use cudarc::driver::DevicePtr;
        let (slot_mapping_ptr, _gs) = self.slot_mapping.device_ptr(&self.stream);
        let (block_tables_ptr, _gb) = self.block_tables.device_ptr(&self.stream);
        let (items_ptr, _gi) = self.items.device_ptr(&self.stream);
        let (partials_ptr, _gp) = self.partials.device_ptr(&self.stream);
        rllm_model::layers::PagedDecodeDeviceMeta {
            slot_mapping_ptr,
            block_tables_ptr,
            items_ptr,
            partials_ptr,
            num_splits: self.num_splits,
            num_seqs: self.batch_size,
            max_num_blocks_per_seq: self.max_blocks_per_seq,
        }
    }

    /// Copy freshly produced model `logits` into the graph-owned stable
    /// `self.logits` buffer on the capture stream (must be called inside
    /// stream capture before `end_capture`).
    pub fn copy_logits_from_on_stream(&self, src_logits: &candle_core::Tensor) -> Result<()> {
        let src = src_logits.contiguous()?;
        anyhow::ensure!(
            src.dims() == self.logits.dims() && src.dtype() == self.logits.dtype(),
            "captured logits shape/dtype {:?}/{:?} does not match stable buffer {:?}/{:?}",
            src.dims(),
            src.dtype(),
            self.logits.dims(),
            self.logits.dtype()
        );
        let (src_ptr, src_bytes) = tensor_cuda_ptr_and_bytes(&src, &self.stream)?;
        let (dst_ptr, dst_bytes) = tensor_cuda_ptr_and_bytes(&self.logits, &self.stream)?;
        anyhow::ensure!(src_bytes == dst_bytes, "logits byte size mismatch");
        let cu = self.stream.cu_stream() as usize;
        unsafe {
            rllm_kernels::cuda::block_copy(
                src_ptr as *const u8,
                dst_ptr as *mut u8,
                src_bytes as i64,
                cu,
            )
            .map_err(|e| anyhow::anyhow!("graph logits copy failed: {e}"))?;
        }
        Ok(())
    }

    /// Update all graph-owned device input and metadata buffers in place from
    /// an exact-shape decode `InputBatch` before launching the captured graph.
    ///
    /// Synchronizes the stream before returning so host slice lifetimes never
    /// outlive host-to-device copies.
    pub fn update_from_batch(&mut self, batch: &InputBatch) -> Result<()> {
        anyhow::ensure!(
            batch.num_seqs == self.batch_size && batch.token_ids.len() == self.batch_size,
            "decode batch size {} does not match buffer batch size {}",
            batch.num_seqs,
            self.batch_size
        );
        anyhow::ensure!(
            batch.positions.len() == self.batch_size
                && batch.slot_mappings.len() == self.batch_size
                && batch.seq_lens.len() == self.batch_size
                && batch.block_tables.len() == self.batch_size,
            "decode batch metadata length mismatch for batch size {}",
            self.batch_size
        );
        anyhow::ensure!(
            batch.max_num_blocks_per_seq <= self.max_blocks_per_seq,
            "{}",
            CudaGraphFallbackReason::BlockTableCapacityExceeded {
                required: batch.max_num_blocks_per_seq,
                capacity: self.max_blocks_per_seq,
            }
        );

        let mut flat_bt = vec![-1i32; self.batch_size * self.max_blocks_per_seq];
        for (seq_idx, bt) in batch.block_tables.iter().enumerate() {
            let start = seq_idx * self.max_blocks_per_seq;
            for (col, &block_id) in bt.iter().enumerate() {
                flat_bt[start + col] =
                    i32::try_from(block_id).context("physical block id exceeds i32")?;
            }
        }
        let seq_lens_i32: Vec<i32> = batch
            .seq_lens
            .iter()
            .map(|&s| i32::try_from(s).context("seq_len exceeds i32"))
            .collect::<Result<_>>()?;
        let items: Vec<i32> = seq_lens_i32
            .iter()
            .enumerate()
            .flat_map(|(seq, &len)| [seq as i32, seq as i32, len])
            .collect();
        anyhow::ensure!(
            seq_lens_i32.iter().all(|&len| {
                len > 0
                    && rllm_kernels::fast_attention::AttentionShape::splits(len as usize)
                        <= self.num_splits
            }),
            "decode sequence exceeds captured split capacity"
        );

        // Ensure the capture stream is idle before synchronous H2D updates.
        self.stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("sync before H2D input update: {e}"))?;

        let (input_ptr, input_bytes) = tensor_cuda_ptr_and_bytes(&self.input_ids, &self.stream)?;
        let (pos_ptr, pos_bytes) = tensor_cuda_ptr_and_bytes(&self.positions, &self.stream)?;
        anyhow::ensure!(input_bytes == std::mem::size_of_val(batch.token_ids.as_slice()));
        anyhow::ensure!(pos_bytes == std::mem::size_of_val(batch.positions.as_slice()));

        unsafe {
            rllm_kernels::cache_ops::gpu_memcpy_h2d(
                input_ptr as *mut u8,
                batch.token_ids.as_ptr() as *const u8,
                input_bytes,
            )
            .map_err(|e| anyhow::anyhow!("H2D input_ids update failed: {e}"))?;
            rllm_kernels::cache_ops::gpu_memcpy_h2d(
                pos_ptr as *mut u8,
                batch.positions.as_ptr() as *const u8,
                pos_bytes,
            )
            .map_err(|e| anyhow::anyhow!("H2D positions update failed: {e}"))?;
        }

        self.stream
            .memcpy_htod(batch.slot_mappings.as_slice(), &mut self.slot_mapping)
            .map_err(|e| anyhow::anyhow!("H2D slot_mapping update failed: {e}"))?;
        self.stream
            .memcpy_htod(flat_bt.as_slice(), &mut self.block_tables)
            .map_err(|e| anyhow::anyhow!("H2D block_tables update failed: {e}"))?;
        self.stream
            .memcpy_htod(items.as_slice(), &mut self.items)
            .map_err(|e| anyhow::anyhow!("H2D decode items update failed: {e}"))?;
        self.stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("sync after H2D metadata update: {e}"))?;

        Ok(())
    }

    /// Synchronize the owning CUDA stream after graph replay so `self.logits`
    /// is safe to read.
    pub fn synchronize(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| anyhow::anyhow!("CUDA stream synchronize failed: {e}"))
    }
}

#[cfg(all(has_cuda, feature = "candle-backend"))]
fn tensor_cuda_ptr_and_bytes(
    tensor: &candle_core::Tensor,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
) -> Result<(u64, usize)> {
    use cudarc::driver::DevicePtr;
    let (storage, layout) = tensor.storage_and_layout();
    anyhow::ensure!(layout.is_contiguous(), "CUDA graph buffer tensor must be contiguous");
    let elems = layout.shape().elem_count();
    let offset = layout.start_offset();
    match &*storage {
        candle_core::Storage::Cuda(cuda_storage) => match &cuda_storage.slice {
            candle_core::cuda_backend::CudaStorageSlice::U32(s) => {
                let (p, _g) = s.device_ptr(stream);
                Ok((p + (offset * 4) as u64, elems * 4))
            }
            candle_core::cuda_backend::CudaStorageSlice::F16(s) => {
                let (p, _g) = s.device_ptr(stream);
                Ok((p + (offset * 2) as u64, elems * 2))
            }
            candle_core::cuda_backend::CudaStorageSlice::BF16(s) => {
                let (p, _g) = s.device_ptr(stream);
                Ok((p + (offset * 2) as u64, elems * 2))
            }
            candle_core::cuda_backend::CudaStorageSlice::F32(s) => {
                let (p, _g) = s.device_ptr(stream);
                Ok((p + (offset * 4) as u64, elems * 4))
            }
            _ => {
                anyhow::bail!("unsupported tensor dtype {:?} for CUDA graph buffer", tensor.dtype())
            }
        },
        _ => anyhow::bail!("CUDA graph buffer tensor must reside on CUDA"),
    }
}

/// RAII guard that temporarily disables `cudarc`'s per-slice event tracking
/// while a stream is in CUDA graph capture mode and restores the prior setting
/// on exit.
///
/// In `cudarc` 0.19.7, creating any non-default stream enables
/// `is_managing_stream_synchronization()`, causing `DevicePtr`/`DevicePtrMut`
/// to call `cuStreamWaitEvent` on pre-capture `CudaEvent`s during capture. That
/// violates CUDA stream capture isolation (`CUDA_ERROR_STREAM_CAPTURE_ISOLATION`,
/// stored in `CudaContext::error_state`) and invalidates the capture before the
/// captured kernel/memcpy runs.
#[cfg(feature = "cuda")]
struct CaptureEventTrackingGuard {
    ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    restore_event_tracking: bool,
}

#[cfg(feature = "cuda")]
impl CaptureEventTrackingGuard {
    fn enter(ctx: &std::sync::Arc<cudarc::driver::CudaContext>) -> Self {
        let was_enabled = ctx.is_event_tracking();
        if was_enabled {
            // SAFETY: The caller synchronizes the capture stream before
            // entering capture, and all captured operations execute
            // sequentially on this single stream until `end_capture` finishes.
            unsafe {
                ctx.disable_event_tracking();
            }
        }
        Self { ctx: std::sync::Arc::clone(ctx), restore_event_tracking: was_enabled }
    }
}

#[cfg(feature = "cuda")]
impl Drop for CaptureEventTrackingGuard {
    fn drop(&mut self) {
        if self.restore_event_tracking {
            // SAFETY: Restores the context's prior event-tracking setting after
            // stream capture has ended.
            unsafe {
                self.ctx.enable_event_tracking();
            }
        }
    }
}

/// Validate whether a captured CUDA graph with `host_memcpy_nodes`
/// host-memory memcpy nodes and `owned_host_memcpys` graph-owned host source
/// allocations is safe to upload and replay.
///
/// CUDA stream capture records raw `srcHost`/`dstHost` pointers into
/// `CU_GRAPH_NODE_TYPE_MEMCPY` nodes without copying host bytes. Our vendored
/// `cudarc` deep-copies `memcpy_htod` sources during stream capture into
/// graph-owned, address-stable allocations; any remaining unowned host-memory
/// memcpy node is rejected fail-closed before upload or replay.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn validate_captured_graph_host_memcpys(
    host_memcpy_nodes: usize,
    owned_host_memcpys: usize,
    batch_size: usize,
) -> Result<()> {
    if host_memcpy_nodes > owned_host_memcpys {
        let unowned = host_memcpy_nodes - owned_host_memcpys;
        anyhow::bail!(
            "captured CUDA graph contains {unowned} unowned host-memory memcpy node(s) \
             (total={host_memcpy_nodes}, owned={owned_host_memcpys}, batch_size={batch_size}); \
             refusing to replay graph with unowned host pointers"
        );
    }
    Ok(())
}

/// Count captured graph nodes whose memcpy parameters read from host memory
/// (`CU_MEMORYTYPE_HOST` source), and fail closed if any node writes to a host
/// destination (`CU_MEMORYTYPE_HOST` destination).
///
/// # Safety
/// `cu_graph` must be a valid, non-null `CUgraph` handle belonging to the
/// currently bound CUDA context.
#[cfg(feature = "cuda")]
unsafe fn count_host_memcpy_nodes(cu_graph: cudarc::driver::sys::CUgraph) -> Result<usize> {
    use cudarc::driver::sys;

    let mut num_nodes: usize = 0;
    // SAFETY: `cu_graph` is valid per caller contract; passing null queries node count.
    unsafe { sys::cuGraphGetNodes(cu_graph, std::ptr::null_mut(), &mut num_nodes) }
        .result()
        .map_err(|e| anyhow::anyhow!("cuGraphGetNodes (count) failed: {e}"))?;
    if num_nodes == 0 {
        return Ok(0);
    }

    let mut nodes = vec![std::ptr::null_mut(); num_nodes];
    // SAFETY: `nodes` is sized for `num_nodes` `CUgraphNode` entries.
    unsafe { sys::cuGraphGetNodes(cu_graph, nodes.as_mut_ptr(), &mut num_nodes) }
        .result()
        .map_err(|e| anyhow::anyhow!("cuGraphGetNodes failed: {e}"))?;
    nodes.truncate(num_nodes);

    let mut host_memcpy_nodes = 0usize;
    for node in nodes {
        let mut node_type = std::mem::MaybeUninit::<sys::CUgraphNodeType>::uninit();
        // SAFETY: `node` was returned by `cuGraphGetNodes` for `cu_graph`.
        unsafe { sys::cuGraphNodeGetType(node, node_type.as_mut_ptr()) }
            .result()
            .map_err(|e| anyhow::anyhow!("cuGraphNodeGetType failed: {e}"))?;
        // SAFETY: `cuGraphNodeGetType` succeeded and initialized `node_type`.
        let node_type = unsafe { node_type.assume_init() };
        if node_type == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY {
            let mut params = std::mem::MaybeUninit::<sys::CUDA_MEMCPY3D>::zeroed();
            // SAFETY: `node` is a `CU_GRAPH_NODE_TYPE_MEMCPY` node.
            unsafe { sys::cuGraphMemcpyNodeGetParams(node, params.as_mut_ptr()) }
                .result()
                .map_err(|e| anyhow::anyhow!("cuGraphMemcpyNodeGetParams failed: {e}"))?;
            // SAFETY: `cuGraphMemcpyNodeGetParams` succeeded and initialized `params`.
            let params = unsafe { params.assume_init() };
            if params.dstMemoryType == sys::CUmemorytype::CU_MEMORYTYPE_HOST {
                anyhow::bail!(
                    "captured CUDA graph contains a host-destination memcpy node; \
                     refusing to replay graph with unowned host destination pointer"
                );
            }
            if params.srcMemoryType == sys::CUmemorytype::CU_MEMORYTYPE_HOST {
                host_memcpy_nodes += 1;
            }
        }
    }
    Ok(host_memcpy_nodes)
}

/// RAII wrapper around `cudarc::driver::CudaGraph` serialized by a mutex.
///
/// `cudarc::driver::CudaGraph` destroys `CUgraphExec` and `CUgraph` on drop,
/// and binds the owning CUDA context to the calling thread before launch.
#[cfg(feature = "cuda")]
struct CapturedCudaGraph {
    graph: cudarc::driver::CudaGraph,
}

// SAFETY: CUDA graph objects (`CUgraph`, `CUgraphExec`) may be launched or
// destroyed from any host thread when concurrent access to the same graph is
// serialized externally. `CapturedCudaGraph` is only stored inside a
// `parking_lot::Mutex` and `cudarc::driver::CudaGraph` binds its context to
// the calling thread before driver calls.
#[cfg(feature = "cuda")]
unsafe impl Send for CapturedCudaGraph {}

/// Represents a captured CUDA graph instance for an exact decode batch size.
///
/// With `--features cuda`, [`Self::capture_on_stream`] (and
/// [`Self::capture_on_candle_device`]) captures work on a non-default
/// `cudarc::driver::CudaStream` and manages the resulting `CUgraph` /
/// `CUgraphExec` lifetime via RAII.
///
/// [`Self::capture`] runs a closure eagerly without stream capture and never
/// marks `is_captured = true`. Executor-level decode replay remains disabled
/// until stable input, metadata, LoRA routing, and KV-cache buffers are wired;
/// see `docs/plans/v1.7.0/PLAN.md`.
pub struct CudaGraphInstance {
    pub batch_size: usize,
    pub is_captured: bool,
    pub capture_duration_ns: u64,
    /// Worker KV cache generation bound to this slot when captured, if any.
    pub captured_kv_generation: Option<u64>,
    /// Fixed block-table capacity (`max_blocks_per_seq`) bound to this slot when captured.
    pub captured_max_blocks_per_seq: Option<usize>,
    #[cfg(feature = "candle-backend")]
    pub input_ids: Option<candle_core::Tensor>,
    #[cfg(feature = "candle-backend")]
    pub logits: Option<candle_core::Tensor>,
    #[cfg(all(has_cuda, feature = "candle-backend"))]
    pub decode_buffers: Option<CudaGraphDecodeBuffers>,
    #[cfg(feature = "cuda")]
    captured_graph: Option<parking_lot::Mutex<CapturedCudaGraph>>,
}

impl std::fmt::Debug for CudaGraphInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("CudaGraphInstance");
        d.field("batch_size", &self.batch_size)
            .field("is_captured", &self.is_captured)
            .field("capture_duration_ns", &self.capture_duration_ns)
            .field("captured_kv_generation", &self.captured_kv_generation)
            .field("captured_max_blocks_per_seq", &self.captured_max_blocks_per_seq);
        #[cfg(feature = "candle-backend")]
        {
            d.field("input_ids", &self.input_ids).field("logits", &self.logits);
        }
        #[cfg(all(has_cuda, feature = "candle-backend"))]
        {
            d.field("decode_buffers", &self.decode_buffers);
        }
        #[cfg(feature = "cuda")]
        {
            d.field("has_graph_handle", &self.captured_graph.is_some());
        }
        d.finish()
    }
}

impl CudaGraphInstance {
    /// Create a new empty graph instance for an exact batch size.
    pub fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            is_captured: false,
            capture_duration_ns: 0,
            captured_kv_generation: None,
            captured_max_blocks_per_seq: None,
            #[cfg(feature = "candle-backend")]
            input_ids: None,
            #[cfg(feature = "candle-backend")]
            logits: None,
            #[cfg(all(has_cuda, feature = "candle-backend"))]
            decode_buffers: None,
            #[cfg(feature = "cuda")]
            captured_graph: None,
        }
    }

    /// Release any captured CUDA graph handle and reset capture state.
    pub fn clear(&mut self) {
        self.is_captured = false;
        self.capture_duration_ns = 0;
        self.captured_kv_generation = None;
        self.captured_max_blocks_per_seq = None;
        #[cfg(feature = "candle-backend")]
        {
            self.input_ids = None;
            self.logits = None;
        }
        #[cfg(all(has_cuda, feature = "candle-backend"))]
        {
            self.decode_buffers = None;
        }
        #[cfg(feature = "cuda")]
        {
            // Dropping `CapturedCudaGraph` invokes `cudarc::driver::CudaGraph::drop`,
            // releasing `CUgraphExec` and `CUgraph`.
            drop(self.captured_graph.take());
        }
    }

    /// Capture GPU work launched on a non-default `CudaStream` into an
    /// RAII-managed CUDA graph and upload it to the device.
    ///
    /// Rejects `batch_size == 0` and the legacy default/null stream (`0`).
    /// Always ends stream capture even if `run_fn` fails, leaving `is_captured`
    /// false on any error.
    #[cfg(feature = "cuda")]
    pub fn capture_on_stream<F>(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        run_fn: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        anyhow::ensure!(self.batch_size > 0, "CUDA graph batch_size must be positive");
        anyhow::ensure!(
            !stream.cu_stream().is_null(),
            "{}",
            CudaGraphFallbackReason::UnsupportedStream
        );

        self.clear();
        let start = std::time::Instant::now();
        let ctx = stream.context();
        let cu_stream = stream.cu_stream();
        let event_tracking_before = ctx.is_event_tracking();
        let managing_sync_before = ctx.is_managing_stream_synchronization();

        ctx.check_err().map_err(|e| {
            anyhow::anyhow!(
                "deferred CUDA context error before capture \
                 (batch_size={}, stream={cu_stream:p}): {e}",
                self.batch_size
            )
        })?;

        // Drain prior async work on this stream so pre-capture uploads and
        // allocations complete before entering capture mode.
        stream.synchronize().map_err(|e| {
            anyhow::anyhow!(
                "cuStreamSynchronize before capture failed \
                 (batch_size={}, stream={cu_stream:p}): {e}",
                self.batch_size
            )
        })?;

        let _event_guard = CaptureEventTrackingGuard::enter(ctx);

        stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "cuStreamBeginCapture failed (batch_size={}, stream={cu_stream:p}, \
                     event_tracking_before={event_tracking_before}, \
                     managing_sync_before={managing_sync_before}): {e}",
                    self.batch_size
                )
            })?;

        let run_res = run_fn();
        // Read deferred context errors before querying capture status, since
        // `stream.capture_status()` calls `bind_to_thread()` -> `check_err()`.
        let deferred_ctx_err = ctx.check_err();
        let capture_status_before_end = stream.capture_status();
        let end_res = stream.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );

        if let Err(err) = run_res {
            let end_diag = match end_res {
                Ok(Some(_)) => "Ok(Some(graph))".to_string(),
                Ok(None) => "Ok(None)".to_string(),
                Err(e) => format!("Err({e})"),
            };
            anyhow::bail!(
                "CUDA graph capture closure failed (batch_size={}, stream={cu_stream:p}, \
                 event_tracking_before={event_tracking_before}, \
                 managing_sync_before={managing_sync_before}, \
                 capture_status={capture_status_before_end:?}, \
                 deferred_ctx_err={deferred_ctx_err:?}, \
                 end_capture={end_diag}): {err}",
                self.batch_size
            );
        }

        if let Err(e) = deferred_ctx_err {
            drop(end_res);
            anyhow::bail!(
                "deferred CUDA context error recorded during capture \
                 (batch_size={}, stream={cu_stream:p}, \
                 event_tracking_before={event_tracking_before}, \
                 managing_sync_before={managing_sync_before}, \
                 capture_status={capture_status_before_end:?}): {e}",
                self.batch_size
            );
        }

        let graph = end_res
            .map_err(|e| {
                anyhow::anyhow!(
                    "cuStreamEndCapture/cuGraphInstantiate failed \
                     (batch_size={}, stream={cu_stream:p}, \
                     event_tracking_before={event_tracking_before}, \
                     managing_sync_before={managing_sync_before}, \
                     capture_status={capture_status_before_end:?}): {e}",
                    self.batch_size
                )
            })?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "CUDA graph capture produced an empty graph \
                     (batch_size={}, stream={cu_stream:p})",
                    self.batch_size
                )
            })?;

        // Reject graphs that captured any unowned host-memory memcpy nodes
        // before uploading or exposing the executable handle. Owned H2D copies
        // captured via `cudarc::driver::CudaStream::memcpy_htod` are backed by
        // address-stable allocations inside `graph`.
        // SAFETY: `graph.cu_graph()` is a valid captured `CUgraph` owned by `graph`
        // on the bound context.
        let host_memcpy_nodes = unsafe { count_host_memcpy_nodes(graph.cu_graph()) }?;
        let owned_host_memcpys = graph.owned_host_memcpy_count();
        validate_captured_graph_host_memcpys(
            host_memcpy_nodes,
            owned_host_memcpys,
            self.batch_size,
        )?;

        graph.upload().map_err(|e| {
            anyhow::anyhow!(
                "cuGraphUpload failed (batch_size={}, stream={cu_stream:p}): {e}",
                self.batch_size
            )
        })?;

        self.captured_graph = Some(parking_lot::Mutex::new(CapturedCudaGraph { graph }));
        self.is_captured = true;
        self.capture_duration_ns = start.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Capture GPU work on a Candle CUDA device's stream.
    ///
    /// Note: Candle's default `Device::cuda_if_available(0)` uses the legacy
    /// default stream (`0`), which CUDA rejects for stream capture; callers
    /// must construct the Candle device with a non-default stream
    /// (`CudaDevice::new_with_stream`).
    #[cfg(all(feature = "cuda", feature = "candle-backend"))]
    pub fn capture_on_candle_device<F>(
        &mut self,
        device: &candle_core::Device,
        run_fn: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        match device {
            candle_core::Device::Cuda(cuda_dev) => {
                let stream = cuda_dev.cuda_stream();
                self.capture_on_stream(&stream, run_fn)
            }
            _ => anyhow::bail!("CUDA graph capture requires a Candle CUDA device"),
        }
    }

    /// Run a warmup closure eagerly without CUDA stream capture.
    ///
    /// This method never sets `is_captured = true` and clears any previously
    /// captured graph so callers never mistake eager warmup for a replayable
    /// CUDA graph.
    pub fn capture<F>(&mut self, run_fn: F) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        self.clear();
        let start = std::time::Instant::now();
        run_fn()?;
        self.capture_duration_ns = start.elapsed().as_nanos() as u64;
        tracing::debug!(
            batch_size = self.batch_size,
            "CUDA graph stream capture not invoked; ran closure eagerly"
        );
        Ok(())
    }

    /// Replay the captured CUDA graph on its capture stream.
    pub fn replay(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            if !self.is_captured {
                anyhow::bail!("CUDA graph is not captured for batch size {}", self.batch_size);
            }
            let guard = self
                .captured_graph
                .as_ref()
                .ok_or_else(|| {
                    anyhow::anyhow!("CUDA graph handle missing for batch size {}", self.batch_size)
                })?
                .lock();
            guard.graph.launch().map_err(|e| {
                anyhow::anyhow!("cuGraphLaunch failed for batch size {}: {e}", self.batch_size)
            })?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            anyhow::bail!(
                "CUDA graph replay is unavailable for batch size {}: {}",
                self.batch_size,
                CudaGraphFallbackReason::CudaFeatureDisabled
            )
        }
    }

    /// Check if this graph holds a captured executable handle ready for replay.
    pub fn is_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.is_captured && self.captured_graph.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

/// Manages a set of CUDA graphs for exact decode batch sizes.
///
/// Configured batch sizes (e.g., 1, 2, 4, 8, 16, 32, 64) are matched strictly
/// by exact batch size; mismatched shapes fall back to eager execution.
#[derive(Debug)]
pub struct CudaGraphCapture {
    /// Captured graphs indexed by exact batch size.
    graphs: Vec<CudaGraphInstance>,
    /// Whether CUDA graph capture/replay is enabled.
    enabled: bool,
    /// Monotonic counter incremented each time [`Self::clear_all`] invalidates
    /// captured graph state.
    invalidation_count: u64,
}

impl CudaGraphCapture {
    /// Create a new CUDA graph capture manager with default batch sizes.
    pub fn new() -> Self {
        let batch_sizes = vec![1, 2, 4, 8, 16, 32, 64];
        Self::with_batch_sizes(batch_sizes)
    }

    /// Create with custom positive batch sizes to manage (zero and duplicate
    /// sizes are ignored while preserving order).
    pub fn with_batch_sizes(batch_sizes: Vec<usize>) -> Self {
        let mut seen = HashSet::new();
        let graphs: Vec<CudaGraphInstance> = batch_sizes
            .into_iter()
            .filter(|&bs| bs > 0 && seen.insert(bs))
            .map(CudaGraphInstance::new)
            .collect();
        Self { graphs, enabled: true, invalidation_count: 0 }
    }

    /// Enable or disable CUDA graph capture and replay.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Whether CUDA graph capture and replay is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of times [`Self::clear_all`] has invalidated graph state.
    pub fn invalidation_count(&self) -> u64 {
        self.invalidation_count
    }

    /// Clear and release all captured CUDA graph handles and reset captured
    /// state (e.g., on KV cache initialization/reallocation, worker sleep/wake,
    /// model reload, or LoRA adapter/slot changes).
    pub fn clear_all(&mut self) {
        for graph in &mut self.graphs {
            graph.clear();
        }
        self.invalidation_count = self.invalidation_count.saturating_add(1);
    }

    /// Run warmup closures eagerly for all configured batch sizes.
    ///
    /// Does not perform CUDA stream capture and does not mark graphs ready;
    /// use [`CudaGraphInstance::capture_on_stream`] on a non-default stream
    /// when stable device buffers are in place.
    #[cfg(feature = "candle-backend")]
    pub fn capture_all<F>(&mut self, mut run_fn: F) -> Result<()>
    where
        F: FnMut(usize) -> Result<(candle_core::Tensor, candle_core::Tensor)>,
    {
        if !self.enabled {
            return Ok(());
        }
        for graph in &mut self.graphs {
            let bs = graph.batch_size;
            let mut input_ids = None;
            let mut logits = None;
            graph.capture(|| {
                let (inp, logi) = run_fn(bs)?;
                input_ids = Some(inp);
                logits = Some(logi);
                Ok(())
            })?;
            graph.input_ids = input_ids;
            graph.logits = logits;
        }
        tracing::debug!(
            configured = self.graphs.len(),
            captured = self.num_captured(),
            "CUDA graph eager warmup finished; no CUDA graphs captured"
        );
        Ok(())
    }

    /// Run warmup closures eagerly for all configured batch sizes.
    ///
    /// Does not perform CUDA stream capture and does not mark graphs ready.
    #[cfg(not(feature = "candle-backend"))]
    pub fn capture_all<F>(&mut self, mut run_fn: F) -> Result<()>
    where
        F: FnMut(usize) -> Result<()>,
    {
        if !self.enabled {
            return Ok(());
        }
        for graph in &mut self.graphs {
            let bs = graph.batch_size;
            graph.capture(|| run_fn(bs))?;
        }
        tracing::debug!(
            configured = self.graphs.len(),
            captured = self.num_captured(),
            "CUDA graph eager warmup finished; no CUDA graphs captured"
        );
        Ok(())
    }

    /// Check whether an `InputBatch` is eligible for exact-shape CUDA graph
    /// replay, returning an explicit fallback reason if not.
    pub fn check_decode_batch_eligibility(
        &self,
        batch: &InputBatch,
    ) -> std::result::Result<(), CudaGraphFallbackReason> {
        self.check_decode_batch_eligibility_with_context(batch, CudaGraphDecodeContext::default())
    }

    /// Check whether an `InputBatch` and its runtime context are eligible for
    /// exact-shape CUDA graph replay, returning an explicit fallback reason if
    /// not.
    pub fn check_decode_batch_eligibility_with_context(
        &self,
        batch: &InputBatch,
        ctx: CudaGraphDecodeContext,
    ) -> std::result::Result<(), CudaGraphFallbackReason> {
        if !self.enabled {
            return Err(CudaGraphFallbackReason::Disabled);
        }
        if batch.num_seqs == 0 {
            return Err(CudaGraphFallbackReason::EmptyBatch);
        }
        if batch.num_prefill_tokens > 0 || batch.is_prefill.iter().any(|&p| p) {
            return Err(CudaGraphFallbackReason::ContainsPrefill);
        }
        if batch.tokens_per_seq.len() != batch.num_seqs
            || batch.tokens_per_seq.iter().any(|&tokens| tokens != 1)
        {
            return Err(CudaGraphFallbackReason::SpeculativeDecode);
        }
        if ctx.has_active_lora {
            return Err(CudaGraphFallbackReason::ActiveLora);
        }
        if ctx.has_preemption {
            return Err(CudaGraphFallbackReason::PreemptionInStep);
        }
        if ctx.has_prefix_cache_transition {
            return Err(CudaGraphFallbackReason::PrefixCacheTransition);
        }
        match self.graphs.iter().find(|g| g.batch_size == batch.num_seqs) {
            None => Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: batch.num_seqs }),
            Some(graph) => match (graph.captured_kv_generation, ctx.kv_cache_generation) {
                (Some(captured_generation), Some(current_generation))
                    if captured_generation != current_generation =>
                {
                    Err(CudaGraphFallbackReason::KvCacheGenerationChanged {
                        captured_generation,
                        current_generation,
                    })
                }
                _ if graph
                    .captured_max_blocks_per_seq
                    .is_some_and(|cap| batch.max_num_blocks_per_seq > cap) =>
                {
                    Err(CudaGraphFallbackReason::BlockTableCapacityExceeded {
                        required: batch.max_num_blocks_per_seq,
                        capacity: graph.captured_max_blocks_per_seq.unwrap_or(0),
                    })
                }
                _ if !graph.is_ready() => {
                    Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: batch.num_seqs })
                }
                _ => Ok(()),
            },
        }
    }

    /// Replay the graph matching `batch_size` exactly, returning `Ok(Ok(()))`
    /// if replayed, `Ok(Err(reason))` if the caller should fall back to eager
    /// execution, or `Err(...)` if the CUDA driver launch itself failed.
    pub fn replay_exact(
        &self,
        batch_size: usize,
    ) -> Result<std::result::Result<(), CudaGraphFallbackReason>> {
        if !self.enabled {
            return Ok(Err(CudaGraphFallbackReason::Disabled));
        }
        if batch_size == 0 {
            return Ok(Err(CudaGraphFallbackReason::EmptyBatch));
        }
        match self.graphs.iter().find(|g| g.batch_size == batch_size) {
            None => Ok(Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size })),
            Some(graph) if !graph.is_ready() => {
                Ok(Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size }))
            }
            Some(graph) => {
                graph.replay()?;
                Ok(Ok(()))
            }
        }
    }

    /// Replay the exact-match graph for `batch_size`.
    ///
    /// Returns `Ok(true)` if an exact-shape captured graph was replayed, or
    /// `Ok(false)` if no exact captured graph is ready (caller should fall back
    /// to eager execution). Never replays a graph captured for a different
    /// batch size.
    pub fn replay_for_batch(&self, batch_size: usize) -> Result<bool> {
        Ok(self.replay_exact(batch_size)?.is_ok())
    }

    /// Get the exact captured graph for a given batch size.
    pub fn get_graph_for_batch(&self, batch_size: usize) -> Option<&CudaGraphInstance> {
        if !self.enabled {
            return None;
        }
        self.graphs.iter().find(|g| g.is_ready() && g.batch_size == batch_size)
    }

    /// Get mutable access to the configured slot for an exact batch size
    /// (whether or not it has been captured yet).
    pub fn get_slot_mut(&mut self, batch_size: usize) -> Option<&mut CudaGraphInstance> {
        self.graphs.iter_mut().find(|g| g.batch_size == batch_size)
    }

    /// Check if a ready captured graph exists for the exact batch size.
    pub fn has_graph_for(&self, batch_size: usize) -> bool {
        self.enabled && self.graphs.iter().any(|g| g.batch_size == batch_size && g.is_ready())
    }

    /// Get all configured graph slots.
    pub fn graphs(&self) -> &[CudaGraphInstance] {
        &self.graphs
    }

    /// Number of ready captured graphs.
    pub fn num_captured(&self) -> usize {
        self.graphs.iter().filter(|g| g.is_ready()).count()
    }
}

impl Default for CudaGraphCapture {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute slot mappings from positions, block table, and block size.
///
/// Each slot = block_id * block_size + offset_within_block,
/// where block_id = block_table[position / block_size]
/// and offset = position % block_size.
///
/// Returns -1 for positions that map to an out-of-range block table entry.
fn compute_slot_mappings(positions: &[u32], block_table: &[u32], block_size: usize) -> Vec<i64> {
    let block_size = match u32::try_from(block_size) {
        Ok(bs) => bs,
        Err(_) => return vec![-1; positions.len()],
    };
    positions
        .iter()
        .map(|&pos| {
            let block_idx = pos / block_size;
            let offset = pos % block_size;
            if (block_idx as usize) < block_table.len() {
                let bt = block_table[block_idx as usize] as i64;
                let bs = block_size as i64;
                let off = offset as i64;
                bt.checked_mul(bs).and_then(|v| v.checked_add(off)).unwrap_or(-1)
            } else {
                -1
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rllm_core::{
        config::ModelConfig,
        dtype::DType,
        ids::{BlockId, RequestId},
    };
    use rllm_scheduler::SchedulerStats;

    use super::*;

    fn test_model_config() -> ModelConfig {
        ModelConfig {
            model_id: "test-model".to_string(),
            architecture: "LlamaForCausalLM".to_string(),
            vocab_size: 32000,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_layers: 32,
            num_attention_heads: 32,
            num_kv_heads: 32,
            head_dim: 128,
            max_model_len: 4096,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: DType::F16,
            quantization: None,
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        }
    }

    fn make_scheduler_output(
        new: Vec<RequestId>,
        running: Vec<RequestId>,
        num_scheduled_tokens: HashMap<RequestId, usize>,
        block_tables: HashMap<RequestId, Vec<BlockId>>,
    ) -> SchedulerOutput {
        SchedulerOutput {
            scheduled_new: new,
            scheduled_cached: Vec::new(),
            num_cached_tokens: HashMap::new(),
            scheduled_running: running,
            continuing_prefill: Vec::new(),
            num_scheduled_tokens,
            block_tables,
            token_budget_used: 0,
            preempted: Vec::new(),
            finished: Vec::new(),
            stats: SchedulerStats::default(),
        }
    }

    // ── Test 1: Model runner builds correct positions ──

    #[cfg(has_cuda)]
    #[test]
    fn cuda_buffers_used_in_a_capture_drop_without_errors() -> anyhow::Result<()> {
        // Event tracking stays on, so both buffers carry events.
        let ctx = cudarc::driver::CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let source = stream.clone_htod(&[1u32, 2, 3])?;
        let mut target = stream.alloc_zeros::<u32>(3)?;
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1]);
        let slot = capture.get_slot_mut(1).unwrap();
        slot.capture_on_stream(&stream, || Ok(stream.memcpy_dtod(&source, &mut target)?))?;
        slot.replay()?;
        assert_eq!(stream.clone_dtoh(&target)?, [1, 2, 3]);
        drop((source, target));
        capture.clear_all();
        // Errors raised while dropping surface here.
        ctx.check_err()?;
        Ok(())
    }

    #[cfg(has_cuda)]
    #[test]
    fn cuda_pageable_host_copies_have_completion_guards() -> anyhow::Result<()> {
        use cudarc::driver::{CudaContext, HostSlice, SyncOnDrop};
        let stream = CudaContext::new(0)?.new_stream()?;
        let mut array = [1u32, 2, 3];
        let mut vector = vec![4u32, 5, 6];
        // These assertions fail deterministically for the old no-op guards;
        // relying on a fast copy completing by chance would mask the bug.
        unsafe {
            assert!(matches!(array.stream_synced_slice(&stream).1, SyncOnDrop::Sync(Some(_))));
            assert!(matches!(array.stream_synced_mut_slice(&stream).1, SyncOnDrop::Sync(Some(_))));
            assert!(matches!(vector.stream_synced_slice(&stream).1, SyncOnDrop::Sync(Some(_))));
            assert!(matches!(vector.stream_synced_mut_slice(&stream).1, SyncOnDrop::Sync(Some(_))));
            assert!(matches!(array[..].stream_synced_slice(&stream).1, SyncOnDrop::Sync(Some(_))));
            assert!(matches!(
                array[..].stream_synced_mut_slice(&stream).1,
                SyncOnDrop::Sync(Some(_))
            ));
        }
        let device = stream.clone_htod(&vector)?;
        vector.fill(99);
        assert_eq!(stream.clone_dtoh(&device)?, [4, 5, 6]);
        Ok(())
    }

    /// Small uploads must neither wait for the stream nor read the caller's
    /// memory later. Every decode step makes several of them.
    #[cfg(has_cuda)]
    #[test]
    fn cuda_small_uploads_do_not_wait_and_keep_their_source() -> anyhow::Result<()> {
        use std::{
            ffi::c_void,
            sync::mpsc::{Receiver, channel},
            time::Duration,
        };

        use cudarc::driver::{CudaContext, result};

        struct Gate {
            release: Receiver<()>,
            timed_out: bool,
        }
        unsafe extern "C" fn hold(arg: *mut c_void) {
            let gate = unsafe { &mut *arg.cast::<Gate>() };
            gate.timed_out = gate.release.recv_timeout(Duration::from_secs(5)).is_err();
        }

        let stream = CudaContext::new(0)?.new_stream()?;
        let (open, release) = channel();
        let mut gate = Box::new(Gate { release, timed_out: false });
        // Hold the stream, so that an upload that waits for it can not return.
        unsafe {
            result::stream::launch_host_function(
                stream.cu_stream(),
                hold,
                (&raw mut *gate).cast::<c_void>(),
            )?;
        }
        let mut uploads = Vec::new();
        for i in 0..100u32 {
            let mut source = vec![i; 1024];
            uploads.push(stream.clone_htod(&source)?);
            source.fill(u32::MAX);
        }
        let _ = open.send(());
        stream.synchronize()?;
        assert!(!gate.timed_out, "an upload waited for the stream");
        for (i, device) in uploads.iter().enumerate() {
            assert!(stream.clone_dtoh(device)?.iter().all(|&v| v == i as u32), "upload {i}");
        }

        // More than the stream keeps alive, mixed with uploads that do wait.
        let mut uploads = Vec::new();
        for i in 0..200u32 {
            let len = if i % 50 == 0 { 600_000 } else { 250_000 };
            let mut source = vec![i; len];
            uploads.push(stream.clone_htod(&source)?);
            source.fill(u32::MAX);
        }
        for (i, device) in uploads.iter().enumerate() {
            assert!(stream.clone_dtoh(device)?.iter().all(|&v| v == i as u32), "upload {i}");
        }

        // Dropping the stream handle with uploads pending must finish them first.
        let other = stream.context().new_stream()?;
        let device = other.clone_htod(&vec![7u32; 250_000])?;
        drop(other);
        assert!(stream.clone_dtoh(&device)?.iter().all(|&v| v == 7));
        stream.context().check_err()?;
        Ok(())
    }

    #[test]
    fn test_build_tensors_correct_positions() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let rid1 = RequestId::new();
        let rid2 = RequestId::new();
        let rid3 = RequestId::new();

        // Add 3 requests with different prompt lengths.
        runner.add_request(rid1, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]); // 10 tokens
        runner.add_request(rid2, (1..=20).collect()); // 20 tokens
        runner.add_request(rid3, vec![100, 200, 300, 400, 500]); // 5 tokens

        let block_tables = HashMap::from([
            (rid1, vec![BlockId(0)]),
            (rid2, vec![BlockId(1), BlockId(2)]),
            (rid3, vec![BlockId(3)]),
        ]);

        let num_scheduled = HashMap::from([(rid1, 10), (rid2, 20), (rid3, 5)]);

        let output =
            make_scheduler_output(vec![rid1, rid2, rid3], vec![], num_scheduled, block_tables);

        let batch = runner.build_tensors(&output).unwrap();

        // Positions for rid1: 0..10
        assert_eq!(&batch.positions[0..10], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        // Positions for rid2: 0..20
        assert_eq!(&batch.positions[10..30], &(0..20).collect::<Vec<_>>());
        // Positions for rid3: 0..5
        assert_eq!(&batch.positions[30..35], &[0, 1, 2, 3, 4]);

        // All are prefill.
        assert!(batch.is_prefill.iter().all(|&p| p));
        assert_eq!(batch.num_prefill_tokens, 35);
        assert_eq!(batch.num_decode_tokens, 0);
        assert_eq!(batch.num_seqs, 3);
    }

    #[test]
    fn preemption_preserves_adapter_request_context_for_recompute() {
        let mut runner = ModelRunner::new(test_model_config(), 16);
        let request_id = RequestId::new();
        runner.add_request(request_id, vec![3, 4]);
        runner.advance_computed(&request_id, 2).unwrap();
        runner.store_generated_token(&request_id, 9).unwrap();

        let mut preempt = SchedulerOutput::empty();
        preempt.preempted.push(request_id);
        assert_eq!(runner.build_tensors(&preempt).unwrap().num_seqs, 0);
        let state = &runner.request_states[&request_id];
        assert_eq!(state.prompt_token_ids, vec![3, 4, 9]);
        assert!(state.generated_token_ids.is_empty());
        assert_eq!(state.num_computed_tokens, 0);

        let resumed = make_scheduler_output(
            vec![request_id],
            Vec::new(),
            HashMap::from([(request_id, 3)]),
            HashMap::new(),
        );
        let batch = runner.build_tensors(&resumed).unwrap();
        assert_eq!(batch.token_ids, vec![3, 4, 9]);
        assert_eq!(batch.request_ids, vec![request_id]);
    }

    // ── Test 1b: Chunked prefill continuation is built as prefill ──

    #[test]
    fn test_build_tensors_continuing_prefill_chunk() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let rid = RequestId::new();
        runner.add_request(rid, (100..120).collect()); // 20 prompt tokens
        // First chunk (8 tokens) already computed, nothing sampled.
        runner.advance_computed(&rid, 8).unwrap();

        let block_tables = HashMap::from([(rid, vec![BlockId(0), BlockId(1)])]);
        let mut output =
            make_scheduler_output(vec![], vec![rid], HashMap::from([(rid, 8)]), block_tables);
        output.continuing_prefill.push(rid);

        let batch = runner.build_tensors(&output).unwrap();

        assert_eq!(batch.is_prefill, vec![true]);
        assert_eq!(batch.token_ids, (108..116).collect::<Vec<_>>());
        assert_eq!(batch.positions, (8..16).collect::<Vec<_>>());
        assert_eq!(batch.seq_lens, vec![16]);
        assert_eq!(batch.num_prefill_tokens, 8);
        assert_eq!(batch.num_decode_tokens, 0);
    }

    #[test]
    fn test_partial_prefix_hit_starts_after_cached_blocks() {
        let mut runner = ModelRunner::new(test_model_config(), 16);
        let rid = RequestId::new();
        runner.add_request(rid, (100..120).collect());

        let block_tables = HashMap::from([(rid, vec![BlockId(3), BlockId(9)])]);
        let mut output =
            make_scheduler_output(vec![rid], vec![], HashMap::from([(rid, 4)]), block_tables);
        output.num_cached_tokens.insert(rid, 16);

        let batch = runner.build_tensors(&output).unwrap();

        assert_eq!(batch.token_ids, vec![116, 117, 118, 119]);
        assert_eq!(batch.positions, vec![16, 17, 18, 19]);
        assert_eq!(batch.seq_lens, vec![20]);
        // New rows go to the fresh block, never the shared cached one.
        assert_eq!(batch.slot_mappings, vec![144, 145, 146, 147]);
    }

    // ── Test 2: Slot mapping matches block table ──

    #[test]
    fn test_slot_mapping_matches_block_table() {
        let config = test_model_config();
        let block_size = 16;
        let mut runner = ModelRunner::new(config, block_size);

        let rid = RequestId::new();
        // 32 tokens: first 16 in block 5, next 16 in block 7.
        runner.add_request(rid, (0..32).collect());

        let block_tables = HashMap::from([(rid, vec![BlockId(5), BlockId(7)])]);
        let num_scheduled = HashMap::from([(rid, 32)]);

        let output = make_scheduler_output(vec![rid], vec![], num_scheduled, block_tables);

        let batch = runner.build_tensors(&output).unwrap();

        assert_eq!(batch.slot_mappings.len(), 32);

        for (index, &slot) in batch.slot_mappings.iter().enumerate() {
            let block = if index < block_size { 5 } else { 7 };
            let offset = index % block_size;
            let expected = block * block_size + offset;
            assert_eq!(
                slot, expected as i64,
                "slot_mappings[{index}] (block {block}, offset {offset})"
            );
        }
    }

    // ── Test 3: Decode after prefill consistency ──

    #[test]
    fn test_decode_after_prefill_consistency() {
        let config = test_model_config();
        let block_size = 4;
        let mut runner = ModelRunner::new(config, block_size);

        let rid = RequestId::new();
        runner.add_request(rid, vec![10, 20, 30, 40, 50, 60, 70, 80]); // 8 tokens

        // Step 1: Prefill all 8 tokens.
        let block_tables = HashMap::from([(rid, vec![BlockId(0), BlockId(1)])]);
        let num_scheduled = HashMap::from([(rid, 8)]);

        let output = make_scheduler_output(vec![rid], vec![], num_scheduled, block_tables.clone());

        let batch = runner.build_tensors(&output).unwrap();

        // Verify prefill batch.
        assert_eq!(batch.token_ids, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(batch.positions, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(batch.seq_lens, vec![8]);
        assert_eq!(batch.num_prefill_tokens, 8);
        assert_eq!(batch.num_decode_tokens, 0);
        assert!(batch.is_prefill[0]);

        // Advance computed tokens after prefill.
        runner.advance_computed(&rid, 8).unwrap();
        assert_eq!(runner.num_computed(&rid), 8);

        // Store a generated token (simulating sampling output).
        runner.store_generated_token(&rid, 99).unwrap();
        runner.advance_computed(&rid, 1).unwrap();
        assert_eq!(runner.num_computed(&rid), 9);

        // Step 2: Decode — schedule running request with 1 token.
        let block_tables2 = HashMap::from([(rid, vec![BlockId(0), BlockId(1), BlockId(2)])]);
        let num_scheduled2 = HashMap::from([(rid, 1)]);

        let output2 = make_scheduler_output(
            vec![],    // no new requests
            vec![rid], // running
            num_scheduled2,
            block_tables2,
        );

        let batch2 = runner.build_tensors(&output2).unwrap();

        // Verify decode batch.
        assert_eq!(batch2.token_ids, vec![99]); // last generated token
        assert_eq!(batch2.positions, vec![9]); // position = num_computed (now 9)
        // seq_len = computed(9) + n_tokens(1) = 10 (total sequence length including new token)
        assert_eq!(batch2.seq_lens, vec![10]);
        assert_eq!(batch2.num_prefill_tokens, 0);
        assert_eq!(batch2.num_decode_tokens, 1);
        assert!(!batch2.is_prefill[0]); // decode

        // Slot mapping: position 9 → block_idx=9/4=2, offset=9%4=1
        // block_table[2] = BlockId(2) → slot = 2*4 + 1 = 9
        assert_eq!(batch2.slot_mappings.len(), 1);
        assert_eq!(batch2.slot_mappings[0], 9);
    }

    // ── Test 4: Async CPU copy returns valid token IDs ──

    #[test]
    fn test_async_output_copy_roundtrip() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let tokens: Vec<u32> = vec![42, 1337, 0, 9999, 32000, 1, 2, 3];
        let copied = runner.async_output_copy(&tokens).unwrap();

        assert_eq!(copied, tokens);
    }

    #[test]
    fn test_async_output_copy_empty() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let copied = runner.async_output_copy(&[]).unwrap();
        assert!(copied.is_empty());
    }

    #[test]
    fn test_async_output_copy_large_batch() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        // More tokens than initial buffer (4096 u32s).
        let tokens: Vec<u32> = (0..8192).collect();
        let copied = runner.async_output_copy(&tokens).unwrap();

        assert_eq!(copied, tokens);
    }

    // ── Additional unit tests ──

    #[test]
    fn test_compute_slot_mappings() {
        let positions = vec![0, 1, 2, 3, 16, 17, 18, 19];
        let block_table = vec![5u32, 7];
        let block_size = 4;

        let slots = compute_slot_mappings(&positions, &block_table, block_size);

        // pos 0-3: block_idx=0, block_table[0]=5 → 5*4+{0,1,2,3}
        assert_eq!(slots[0], 20);
        assert_eq!(slots[1], 21);
        assert_eq!(slots[2], 22);
        assert_eq!(slots[3], 23);
        // pos 16-19: block_idx=4, but block_table only has 2 entries → -1
        assert_eq!(slots[4], -1);
        assert_eq!(slots[5], -1);
    }

    #[test]
    fn test_compute_slot_mappings_with_block_boundary() {
        let positions = vec![3, 4, 7, 8]; // crossing block boundaries at block_size=4
        let block_table = vec![10u32, 20u32, 30u32];
        let block_size = 4;

        let slots = compute_slot_mappings(&positions, &block_table, block_size);

        // pos 3: block_idx=0, offset=3 → 10*4+3=43
        assert_eq!(slots[0], 43);
        // pos 4: block_idx=1, offset=0 → 20*4+0=80
        assert_eq!(slots[1], 80);
        // pos 7: block_idx=1, offset=3 → 20*4+3=83
        assert_eq!(slots[2], 83);
        // pos 8: block_idx=2, offset=0 → 30*4+0=120
        assert_eq!(slots[3], 120);
    }

    #[test]
    fn test_request_state_management() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let rid = RequestId::new();
        assert!(!runner.has_request(&rid));

        runner.add_request(rid, vec![1, 2, 3]);
        assert!(runner.has_request(&rid));
        assert_eq!(runner.num_computed(&rid), 0);

        runner.advance_computed(&rid, 2).unwrap();
        assert_eq!(runner.num_computed(&rid), 2);

        runner.store_generated_token(&rid, 42).unwrap();
        runner.advance_computed(&rid, 1).unwrap();
        assert_eq!(runner.num_computed(&rid), 3);

        runner.remove_request(&rid);
        assert!(!runner.has_request(&rid));
    }

    #[test]
    fn test_build_tensors_empty_output() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let output = SchedulerOutput::empty();
        let batch = runner.build_tensors(&output).unwrap();

        assert_eq!(batch.num_seqs, 0);
        assert_eq!(batch.token_ids.len(), 0);
        assert_eq!(batch.positions.len(), 0);
    }

    #[test]
    fn test_build_tensors_cleans_finished_requests() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);

        let rid1 = RequestId::new();
        let rid2 = RequestId::new();

        runner.add_request(rid1, vec![1, 2, 3]);
        runner.add_request(rid2, vec![4, 5, 6]);

        // Output that finishes rid1.
        let mut output = SchedulerOutput::empty();
        output.finished.push(rid1);
        output.scheduled_new.push(rid2);
        output.num_scheduled_tokens.insert(rid2, 3);
        output.block_tables.insert(rid2, vec![BlockId(0)]);

        let _batch = runner.build_tensors(&output).unwrap();

        assert!(!runner.has_request(&rid1));
        assert!(runner.has_request(&rid2));
    }

    #[test]
    fn test_build_attention_metadata_mixed_batch() {
        let config = test_model_config();
        let runner = ModelRunner::new(config, 16);

        let mut batch = InputBatch::empty();
        batch.num_seqs = 3;
        batch.seq_lens = vec![10, 20, 5];
        batch.tokens_per_seq = vec![10, 20, 1];
        batch.is_prefill = vec![true, true, false];
        batch.block_tables = vec![vec![0u32], vec![1, 2], vec![3]];
        batch.max_num_blocks_per_seq = 2;
        batch.slot_mappings = vec![0; 31]; // 10 + 20 + 1

        let meta = runner.build_attention_metadata(&batch);

        assert_eq!(meta.num_prefill_tokens, 30);
        assert_eq!(meta.num_decode_tokens, 1);
        assert_eq!(meta.seq_lens.len(), 3);
        assert_eq!(meta.query_start_loc, vec![0, 10, 30, 31]);
        assert_eq!(meta.slot_mapping.len(), 31);
    }

    #[test]
    fn test_build_attention_metadata_keeps_batch_order() {
        // A running decode, a decode verifying two drafts, then a later chunk of
        // a long prompt: the order the scheduler's running queue produces.
        let runner = ModelRunner::new(test_model_config(), 16);
        let mut batch = InputBatch::empty();
        batch.num_seqs = 3;
        batch.seq_lens = vec![7, 9, 32];
        batch.tokens_per_seq = vec![1, 3, 16];
        batch.is_prefill = vec![false, false, true];
        batch.block_tables = vec![vec![5u32], vec![6], vec![8, 9]];
        batch.max_num_blocks_per_seq = 2;
        batch.slot_mappings = (0..20).collect();

        let meta = runner.build_attention_metadata(&batch);

        assert_eq!(meta.seq_lens, vec![7, 9, 32]);
        assert_eq!(meta.block_tables, vec![vec![5], vec![6], vec![8, 9]]);
        assert_eq!(meta.query_start_loc, vec![0, 1, 4, 20]);
        assert_eq!((meta.num_prefill_tokens, meta.num_decode_tokens), (16, 4));
    }

    #[test]
    fn test_build_attention_metadata_decode_only_has_slot_mapping() {
        let config = test_model_config();
        let runner = ModelRunner::new(config, 16);

        let mut batch = InputBatch::empty();
        batch.num_seqs = 2;
        batch.seq_lens = vec![7, 9];
        batch.tokens_per_seq = vec![1, 1];
        batch.is_prefill = vec![false, false];
        batch.block_tables = vec![vec![0u32], vec![1]];
        batch.max_num_blocks_per_seq = 1;
        batch.slot_mappings = vec![6, 24]; // one slot per decode token

        let meta = runner.build_attention_metadata(&batch);

        assert_eq!(meta.num_decode_tokens, 2);
        // Regression: decode-only metadata must carry the slot mapping so the
        // cache-write kernel knows where to scatter each new token's K/V.
        assert_eq!(meta.slot_mapping, vec![6, 24]);
    }

    #[test]
    fn test_build_attention_metadata_prefill_only_has_slot_mapping() {
        let config = test_model_config();
        let runner = ModelRunner::new(config, 16);

        let mut batch = InputBatch::empty();
        batch.num_seqs = 1;
        batch.seq_lens = vec![4];
        batch.tokens_per_seq = vec![4];
        batch.is_prefill = vec![true];
        batch.block_tables = vec![vec![0u32]];
        batch.max_num_blocks_per_seq = 1;
        batch.slot_mappings = vec![0, 1, 2, 3];

        let meta = runner.build_attention_metadata(&batch);

        assert_eq!(meta.num_prefill_tokens, 4);
        assert_eq!(meta.slot_mapping, vec![0, 1, 2, 3]);
    }

    #[test]
    #[cfg(feature = "candle-backend")]
    fn test_request_kv_cache_stateful() {
        let config = test_model_config();
        let mut runner = ModelRunner::new(config, 16);
        let rid = RequestId::new();

        runner.add_request(rid, vec![1, 2, 3]);
        let kv = runner.get_kv_cache_mut(&rid);
        assert!(kv.is_some());
        let kv = kv.unwrap();
        assert_eq!(kv.len(), 32);
        assert!(kv[0].is_none());
        assert!(kv[1].is_none());

        runner.remove_request(&rid);
        assert!(runner.get_kv_cache_mut(&rid).is_none());
    }

    #[test]
    fn speculative_rejection_at_first_draft_advances_one_and_overwrites_rejected_slot() {
        let mut runner = ModelRunner::new(test_model_config(), 4);
        let rid = RequestId::new();
        runner.add_request(rid, vec![10, 20, 30, 40]); // 4 prompt tokens
        runner.advance_computed(&rid, 4).unwrap();
        runner.store_generated_token(&rid, 50).unwrap(); // position 4 not yet computed

        // Propose 3 drafts [60, 70, 80] for speculative step (4 scheduled tokens).
        runner.set_speculative_drafts(rid, vec![60, 70, 80]);
        let blocks = vec![BlockId(0), BlockId(1)];
        let spec_out = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 4)]),
            HashMap::from([(rid, blocks.clone())]),
        );
        let spec_batch = runner.build_tensors(&spec_out).unwrap();
        assert_eq!(spec_batch.token_ids, vec![50, 60, 70, 80]);
        assert_eq!(spec_batch.positions, vec![4, 5, 6, 7]);
        assert_eq!(spec_batch.slot_mappings, vec![4, 5, 6, 7]);
        // Drafts must be consumed so they never leak to the next step.
        assert!(!runner.has_speculative_drafts(&rid));

        // Rejection at first draft: replacement token 99 emitted, only position 4 is valid.
        runner.store_generated_token(&rid, 99).unwrap();
        runner.advance_computed(&rid, 1).unwrap();
        assert_eq!(runner.num_computed(&rid), 5);

        // Next batch must start at position 5, consume replacement token 99, and
        // overwrite slot 5 (the first rejected draft's slot).
        let next_out = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 1)]),
            HashMap::from([(rid, blocks)]),
        );
        let next_batch = runner.build_tensors(&next_out).unwrap();
        assert_eq!(next_batch.token_ids, vec![99]);
        assert_eq!(next_batch.positions, vec![5]);
        assert_eq!(next_batch.seq_lens, vec![6]);
        assert_eq!(next_batch.slot_mappings, vec![5]);
    }

    #[test]
    fn speculative_rejection_at_later_draft_and_full_acceptance_next_batch_positions() {
        let mut runner = ModelRunner::new(test_model_config(), 4);
        let rid = RequestId::new();
        runner.add_request(rid, vec![1, 2, 3, 4]);
        runner.advance_computed(&rid, 4).unwrap();
        runner.store_generated_token(&rid, 5).unwrap();

        // Step 1: drafts [6, 7, 8]; accept [6] and reject 7 with replacement 70 (valid_positions = 2).
        runner.set_speculative_drafts(rid, vec![6, 7, 8]);
        let blocks = vec![BlockId(0), BlockId(1), BlockId(2)];
        let out1 = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 4)]),
            HashMap::from([(rid, blocks.clone())]),
        );
        let batch1 = runner.build_tensors(&out1).unwrap();
        assert_eq!(batch1.positions, vec![4, 5, 6, 7]);

        runner.store_generated_token(&rid, 6).unwrap();
        runner.store_generated_token(&rid, 70).unwrap();
        runner.advance_computed(&rid, 2).unwrap();
        assert_eq!(runner.num_computed(&rid), 6);

        // Step 2: full acceptance of drafts [71, 72] plus bonus 73 (valid_positions = 3).
        runner.set_speculative_drafts(rid, vec![71, 72]);
        let out2 = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 3)]),
            HashMap::from([(rid, blocks.clone())]),
        );
        let batch2 = runner.build_tensors(&out2).unwrap();
        // Starts at position 6 with replacement token 70, overwriting rejected slot 6.
        assert_eq!(batch2.token_ids, vec![70, 71, 72]);
        assert_eq!(batch2.positions, vec![6, 7, 8]);
        assert_eq!(batch2.slot_mappings, vec![6, 7, 8]);

        runner.store_generated_token(&rid, 71).unwrap();
        runner.store_generated_token(&rid, 72).unwrap();
        runner.store_generated_token(&rid, 73).unwrap();
        runner.advance_computed(&rid, 3).unwrap();
        assert_eq!(runner.num_computed(&rid), 9);

        // Step 3: normal decode starts at position 9 with bonus token 73.
        let out3 = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 1)]),
            HashMap::from([(rid, blocks)]),
        );
        let batch3 = runner.build_tensors(&out3).unwrap();
        assert_eq!(batch3.token_ids, vec![73]);
        assert_eq!(batch3.positions, vec![9]);
        assert_eq!(batch3.seq_lens, vec![10]);
        assert_eq!(batch3.slot_mappings, vec![9]);
    }

    #[test]
    #[cfg(feature = "candle-backend")]
    fn truncate_kv_cache_drops_rejected_draft_positions_and_preserves_prefix() {
        let mut cfg = test_model_config();
        cfg.num_layers = 2;
        let mut runner = ModelRunner::new(cfg, 4);
        let rid = RequestId::new();
        runner.add_request(rid, vec![1, 2]);

        let device = candle_core::Device::Cpu;
        // Shape [batch=1, heads=1, seq_len=5, head_dim=2] representing 2 valid + 3 rejected slots.
        let k = candle_core::Tensor::arange(0f32, 10f32, &device)
            .unwrap()
            .reshape((1, 1, 5, 2))
            .unwrap();
        let v = candle_core::Tensor::arange(100f32, 110f32, &device)
            .unwrap()
            .reshape((1, 1, 5, 2))
            .unwrap();
        {
            let kv = runner.get_kv_cache_mut(&rid).unwrap();
            kv[0] = Some((k.clone(), v.clone()));
            kv[1] = Some((k, v));
        }

        runner.truncate_kv_cache(&rid, 2).unwrap();

        let kv = runner.get_kv_cache_mut(&rid).unwrap();
        for layer in kv.iter() {
            let (tk, tv) = layer.as_ref().expect("truncated layer must remain present");
            assert_eq!(tk.dims(), &[1, 1, 2, 2]);
            assert_eq!(tv.dims(), &[1, 1, 2, 2]);
            assert_eq!(
                tk.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                vec![0.0, 1.0, 2.0, 3.0]
            );
            assert_eq!(
                tv.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                vec![100.0, 101.0, 102.0, 103.0]
            );
        }

        // Truncating beyond current length must fail explicitly.
        assert!(runner.truncate_kv_cache(&rid, 4).is_err());
    }

    // ── CUDA graph state, eligibility, and exact-shape tests ──

    fn decode_batch(num_seqs: usize, tokens_per_seq: Vec<usize>) -> InputBatch {
        let total_tokens: usize = tokens_per_seq.iter().sum();
        InputBatch {
            request_ids: (0..num_seqs).map(|_| RequestId::new()).collect(),
            token_ids: vec![1; total_tokens],
            positions: vec![0; total_tokens],
            seq_lens: vec![1; num_seqs],
            block_tables: vec![vec![0]; num_seqs],
            slot_mappings: vec![0; total_tokens],
            num_prefill_tokens: 0,
            num_decode_tokens: total_tokens,
            num_seqs,
            max_num_blocks_per_seq: 1,
            tokens_per_seq,
            is_prefill: vec![false; num_seqs],
        }
    }

    #[test]
    fn cuda_graph_eager_capture_never_marks_ready_and_replay_fails() {
        let mut instance = CudaGraphInstance::new(4);
        assert!(!instance.is_captured);
        assert!(!instance.is_ready());

        let mut ran = false;
        instance
            .capture(|| {
                ran = true;
                Ok(())
            })
            .unwrap();
        assert!(ran);
        assert!(!instance.is_captured, "eager closure must never set is_captured");
        assert!(!instance.is_ready());
        assert!(instance.replay().is_err());

        // Propagate closure errors without marking captured.
        let err = instance.capture(|| anyhow::bail!("boom")).unwrap_err();
        assert!(err.to_string().contains("boom"));
        assert!(!instance.is_captured);
        assert!(!instance.is_ready());
    }

    #[test]
    fn cuda_graph_with_batch_sizes_skips_zero_and_deduplicates() {
        let capture = CudaGraphCapture::with_batch_sizes(vec![0, 1, 2, 2, 4, 0, 1]);
        let sizes: Vec<usize> = capture.graphs().iter().map(|g| g.batch_size).collect();
        assert_eq!(sizes, vec![1, 2, 4]);
        assert_eq!(capture.num_captured(), 0);
        assert!(capture.is_enabled());
    }

    #[test]
    fn cuda_graph_capture_all_leaves_zero_captured_and_rejects_replay() {
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1, 2, 4]);
        let mut seen = Vec::new();
        #[cfg(feature = "candle-backend")]
        capture
            .capture_all(|bs| {
                seen.push(bs);
                let inp = candle_core::Tensor::zeros(
                    (1, bs),
                    candle_core::DType::U32,
                    &candle_core::Device::Cpu,
                )?;
                let logi = candle_core::Tensor::zeros(
                    (1, bs, 4),
                    candle_core::DType::F32,
                    &candle_core::Device::Cpu,
                )?;
                Ok((inp, logi))
            })
            .unwrap();
        #[cfg(not(feature = "candle-backend"))]
        capture
            .capture_all(|bs| {
                seen.push(bs);
                Ok(())
            })
            .unwrap();

        assert_eq!(seen, vec![1, 2, 4]);
        assert_eq!(capture.num_captured(), 0);
        assert!(!capture.has_graph_for(1));
        assert!(capture.get_graph_for_batch(1).is_none());
        assert!(!capture.replay_for_batch(1).unwrap());
        assert_eq!(
            capture.replay_exact(2).unwrap(),
            Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: 2 })
        );
        assert_eq!(
            capture.replay_exact(3).unwrap(),
            Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: 3 })
        );
    }

    #[test]
    fn cuda_graph_eligibility_and_exact_shape_fallback_reasons() {
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1, 2, 4]);

        // Empty batch.
        assert_eq!(
            capture.check_decode_batch_eligibility(&InputBatch::empty()),
            Err(CudaGraphFallbackReason::EmptyBatch)
        );
        assert_eq!(capture.replay_exact(0).unwrap(), Err(CudaGraphFallbackReason::EmptyBatch));

        // Prefill / mixed batch.
        let mut mixed = decode_batch(2, vec![1, 1]);
        mixed.is_prefill[0] = true;
        mixed.num_prefill_tokens = 1;
        assert_eq!(
            capture.check_decode_batch_eligibility(&mixed),
            Err(CudaGraphFallbackReason::ContainsPrefill)
        );

        // Speculative multi-token decode batch.
        let spec = decode_batch(2, vec![1, 3]);
        assert_eq!(
            capture.check_decode_batch_eligibility(&spec),
            Err(CudaGraphFallbackReason::SpeculativeDecode)
        );

        // Exact-shape mismatch: 3 is not in [1, 2, 4], must NOT match 2.
        let shape_mismatch = decode_batch(3, vec![1, 1, 1]);
        assert_eq!(
            capture.check_decode_batch_eligibility(&shape_mismatch),
            Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: 3 })
        );
        assert_eq!(
            capture.replay_exact(3).unwrap(),
            Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: 3 })
        );

        // Exact shape configured but not captured.
        let uncaptured = decode_batch(2, vec![1, 1]);
        assert_eq!(
            capture.check_decode_batch_eligibility(&uncaptured),
            Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: 2 })
        );

        // Disabled overrides everything.
        capture.set_enabled(false);
        assert_eq!(
            capture.check_decode_batch_eligibility(&uncaptured),
            Err(CudaGraphFallbackReason::Disabled)
        );
        assert_eq!(capture.replay_exact(2).unwrap(), Err(CudaGraphFallbackReason::Disabled));
    }

    #[test]
    fn cuda_graph_clear_all_resets_state_and_tracks_invalidation() {
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1, 2]);
        assert_eq!(capture.invalidation_count(), 0);

        {
            let slot = capture.get_slot_mut(2).unwrap();
            slot.is_captured = true;
            slot.capture_duration_ns = 1234;
            slot.captured_kv_generation = Some(7);
            #[cfg(feature = "candle-backend")]
            {
                slot.input_ids = Some(
                    candle_core::Tensor::zeros(
                        (1, 2),
                        candle_core::DType::U32,
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
                slot.logits = Some(
                    candle_core::Tensor::zeros(
                        (1, 2, 4),
                        candle_core::DType::F32,
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
            }
        }

        capture.clear_all();
        assert_eq!(capture.invalidation_count(), 1);
        for slot in capture.graphs() {
            assert!(!slot.is_captured);
            assert!(!slot.is_ready());
            assert_eq!(slot.capture_duration_ns, 0);
            assert_eq!(slot.captured_kv_generation, None);
            #[cfg(feature = "candle-backend")]
            {
                assert!(slot.input_ids.is_none());
                assert!(slot.logits.is_none());
            }
        }
    }

    #[test]
    fn cuda_graph_context_eligibility_rejects_lora_preemption_and_kv_generation_change() {
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1, 2]);
        let batch = decode_batch(2, vec![1, 1]);

        assert_eq!(
            capture.check_decode_batch_eligibility_with_context(
                &batch,
                CudaGraphDecodeContext {
                    has_active_lora: true,
                    has_preemption: false,
                    has_prefix_cache_transition: false,
                    kv_cache_generation: Some(1),
                },
            ),
            Err(CudaGraphFallbackReason::ActiveLora)
        );

        assert_eq!(
            capture.check_decode_batch_eligibility_with_context(
                &batch,
                CudaGraphDecodeContext {
                    has_active_lora: false,
                    has_preemption: true,
                    has_prefix_cache_transition: false,
                    kv_cache_generation: Some(1),
                },
            ),
            Err(CudaGraphFallbackReason::PreemptionInStep)
        );

        assert_eq!(
            capture.check_decode_batch_eligibility_with_context(
                &batch,
                CudaGraphDecodeContext {
                    has_active_lora: false,
                    has_preemption: false,
                    has_prefix_cache_transition: true,
                    kv_cache_generation: Some(1),
                },
            ),
            Err(CudaGraphFallbackReason::PrefixCacheTransition)
        );

        capture.get_slot_mut(2).unwrap().captured_kv_generation = Some(1);
        assert_eq!(
            capture.check_decode_batch_eligibility_with_context(
                &batch,
                CudaGraphDecodeContext {
                    has_active_lora: false,
                    has_preemption: false,
                    has_prefix_cache_transition: false,
                    kv_cache_generation: Some(2),
                },
            ),
            Err(CudaGraphFallbackReason::KvCacheGenerationChanged {
                captured_generation: 1,
                current_generation: 2,
            })
        );

        // Matching KV generation still falls back to GraphNotCaptured on CPU.
        assert_eq!(
            capture.check_decode_batch_eligibility_with_context(
                &batch,
                CudaGraphDecodeContext {
                    has_active_lora: false,
                    has_preemption: false,
                    has_prefix_cache_transition: false,
                    kv_cache_generation: Some(1),
                },
            ),
            Err(CudaGraphFallbackReason::GraphNotCaptured { batch_size: 2 })
        );
    }

    #[test]
    fn cuda_graph_model_runner_tracks_last_step_preemption() {
        let mut runner = ModelRunner::new(test_model_config(), 16);
        assert!(!runner.last_step_had_preemption());

        let rid = RequestId::new();
        runner.add_request(rid, vec![1, 2]);

        let mut preempt_output = SchedulerOutput::empty();
        preempt_output.preempted.push(rid);
        runner.build_tensors(&preempt_output).unwrap();
        assert!(runner.last_step_had_preemption());

        // Subsequent step without preemption resets the flag.
        let normal_output = SchedulerOutput::empty();
        runner.build_tensors(&normal_output).unwrap();
        assert!(!runner.last_step_had_preemption());
    }

    #[test]
    fn cuda_graph_prefix_cache_transition_and_completion_tracking() {
        let mut runner = ModelRunner::new(test_model_config(), 16);
        let rid = RequestId::new();
        runner.add_request(rid, vec![10, 20, 30]);

        // Prompt satisfied via prefix cache marks the request for transition.
        let mut cached_out = SchedulerOutput::empty();
        cached_out.scheduled_cached.push(rid);
        runner.build_tensors(&cached_out).unwrap();
        assert!(!runner.last_step_had_prefix_cache_transition());

        // First decode step after prefix-cache hit triggers one-shot transition flag.
        let decode_out = make_scheduler_output(
            vec![],
            vec![rid],
            HashMap::from([(rid, 1)]),
            HashMap::from([(rid, vec![BlockId(0)])]),
        );
        let batch = runner.build_tensors(&decode_out).unwrap();
        assert_eq!(batch.num_seqs, 1);
        assert!(runner.last_step_had_prefix_cache_transition());
        assert!(!runner.last_step_had_finished());

        // Next steady-state decode step clears the transition flag.
        let _ = runner.build_tensors(&decode_out).unwrap();
        assert!(!runner.last_step_had_prefix_cache_transition());

        // Request completion sets last_step_had_finished and cleans up state.
        let mut finished_out = SchedulerOutput::empty();
        finished_out.finished.push(rid);
        runner.build_tensors(&finished_out).unwrap();
        assert!(runner.last_step_had_finished());
        assert!(!runner.has_request(&rid));
    }

    #[test]
    fn cuda_graph_block_table_capacity_exceeded_fallback() {
        let mut capture = CudaGraphCapture::with_batch_sizes(vec![1, 2]);
        capture.get_slot_mut(2).unwrap().captured_max_blocks_per_seq = Some(4);

        let mut batch = decode_batch(2, vec![1, 1]);
        batch.max_num_blocks_per_seq = 5;
        assert_eq!(
            capture.check_decode_batch_eligibility(&batch),
            Err(CudaGraphFallbackReason::BlockTableCapacityExceeded { required: 5, capacity: 4 })
        );

        capture.clear_all();
        assert_eq!(capture.get_slot_mut(2).unwrap().captured_max_blocks_per_seq, None);
    }

    #[test]
    fn cuda_graph_rejects_unowned_captured_host_memcpy_nodes() {
        assert!(validate_captured_graph_host_memcpys(0, 0, 2).is_ok());
        assert!(validate_captured_graph_host_memcpys(3, 3, 2).is_ok());

        let err = validate_captured_graph_host_memcpys(3, 0, 2).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("3 unowned host-memory memcpy node(s)"), "unexpected error: {msg}");
        assert!(msg.contains("batch_size=2"), "unexpected error: {msg}");

        let err = validate_captured_graph_host_memcpys(4, 2, 2).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("2 unowned host-memory memcpy node(s)"), "unexpected error: {msg}");
        assert!(msg.contains("total=4, owned=2"), "unexpected error: {msg}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn cuda_graph_capture_replays_transient_host_memcpy_on_non_default_stream() {
        let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device 0 required");
        // SAFETY: Single non-default stream with explicit synchronization.
        unsafe {
            ctx.disable_event_tracking();
        }

        let stream = ctx.new_stream().expect("create non-default CUDA stream");
        let mut dst = stream.alloc_zeros::<u32>(4).expect("alloc dst");
        stream.synchronize().expect("sync pre-capture allocation");

        let mut slot = CudaGraphInstance::new(2);
        slot.capture_on_stream(&stream, || {
            let transient = vec![11u32, 22, 33, 44];
            stream
                .memcpy_htod(transient.as_slice(), &mut dst)
                .map_err(|e| anyhow::anyhow!("memcpy_htod during capture failed: {e}"))?;
            drop(transient);
            Ok(())
        })
        .expect("capture with owned transient host memcpy should succeed");
        assert!(slot.is_captured);
        assert!(slot.is_ready());

        // Churn host heap allocations and clobber device destination between
        // repeated replays to verify the graph reads its own stable host copy.
        for round in 0..3u32 {
            let _churn: Vec<Vec<u32>> = (0..64).map(|i| vec![round + i; 16]).collect();
            stream.memcpy_htod(&[0u32; 4][..], &mut dst).expect("zero dst before replay");
            stream.synchronize().expect("sync zero before replay");

            slot.replay().expect("replay captured transient host memcpy");
            stream.synchronize().expect("sync after replay");
            let out = stream.clone_dtoh(&dst).expect("read dst after replay");
            assert_eq!(out, vec![11, 22, 33, 44], "mismatch on replay round {round}");
        }

        slot.clear();
        assert!(!slot.is_captured);
        assert!(!slot.is_ready());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA GPU"]
    fn cuda_graph_capture_and_replay_on_non_default_stream() {
        let ctx = cudarc::driver::CudaContext::new(0).expect("CUDA device 0 required");

        // Legacy default stream (0) must be rejected before capture.
        let default_stream = ctx.default_stream();
        let mut rejected = CudaGraphInstance::new(2);
        let err = rejected.capture_on_stream(&default_stream, || Ok(())).unwrap_err();
        assert!(err.to_string().contains("non-default"));
        assert!(!rejected.is_captured);
        assert!(!rejected.is_ready());

        // Disable cudarc per-slice event tracking before allocating `src` and
        // `dst` on this single-stream context so `CudaSlice` does not attach
        // `CudaEvent`s that record on `SyncOnDrop` during capture or wait on
        // pre-capture events in `memcpy_dtod`.
        // SAFETY: All operations in this test run sequentially on one
        // non-default stream with explicit synchronization.
        unsafe {
            ctx.disable_event_tracking();
        }

        // Non-default stream supports real capture and replay.
        let stream = ctx.new_stream().expect("create non-default CUDA stream");
        let mut src = stream.clone_htod(&[1u32, 2, 3, 4][..]).expect("upload src");
        let mut dst = stream.alloc_zeros::<u32>(4).expect("alloc dst");
        stream.synchronize().expect("sync pre-capture allocations");

        let mut capture = CudaGraphCapture::with_batch_sizes(vec![2, 4]);
        {
            let slot = capture.get_slot_mut(2).expect("slot for batch size 2");
            slot.capture_on_stream(&stream, || {
                stream
                    .memcpy_dtod(&src, &mut dst)
                    .map_err(|e| anyhow::anyhow!("memcpy_dtod during capture failed: {e}"))?;
                Ok(())
            })
            .expect("capture on non-default stream");
            assert!(slot.is_captured);
            assert!(slot.is_ready());
        }

        assert_eq!(capture.num_captured(), 1);
        assert!(capture.has_graph_for(2));
        assert!(!capture.has_graph_for(3));
        assert!(!capture.has_graph_for(4));

        // Exact-shape rejection: batch size 3 must not replay batch size 2.
        assert_eq!(
            capture.replay_exact(3).unwrap(),
            Err(CudaGraphFallbackReason::ShapeNotCaptured { batch_size: 3 })
        );
        assert!(!capture.replay_for_batch(3).unwrap());

        // Update stable input buffer in place, replay exact shape, verify output.
        stream.memcpy_htod(&[10u32, 20, 30, 40][..], &mut src).expect("update src in place");
        assert!(capture.replay_for_batch(2).expect("replay batch size 2"));
        stream.synchronize().expect("sync after replay");
        let out = stream.clone_dtoh(&dst).expect("read dst");
        assert_eq!(out, vec![10, 20, 30, 40]);

        // Clearing drops the RAII graph handle and marks the slot uncaptured.
        capture.clear_all();
        assert_eq!(capture.num_captured(), 0);
        assert_eq!(capture.invalidation_count(), 1);
        assert!(!capture.has_graph_for(2));
        assert!(capture.graphs().iter().all(|g| g.captured_kv_generation.is_none()));
    }
}
