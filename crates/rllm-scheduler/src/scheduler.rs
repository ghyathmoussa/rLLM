use std::collections::{HashMap, HashSet};

use rllm_cache::{manager::KVCacheManager, spec::KVCacheConfig};
use rllm_core::{
    config::{CacheConfig, SchedulerConfig},
    ids::{BlockId, RequestId},
    request::{InferenceRequest, RequestStatus},
};

use crate::{
    output::{SchedulerOutput, SchedulerStats},
    policy::RequestQueue,
};

/// Internal scheduling state for a single request.
#[derive(Debug)]
struct SchedulerRequest {
    request: InferenceRequest,
    prompt_token_ids: Vec<u32>,
    num_computed_tokens: usize,
    cached_block_ids: Vec<BlockId>,
    status: RequestStatus,
}

impl SchedulerRequest {
    #[allow(dead_code)]
    fn num_tokens(&self) -> usize {
        self.prompt_token_ids.len()
    }

    fn num_remaining_tokens(&self) -> usize {
        self.num_tokens().saturating_sub(self.num_computed_tokens)
    }

    fn needs_prefill(&self) -> bool {
        self.num_computed_tokens < self.prompt_token_ids.len()
    }
}

/// Continuous batching scheduler.
///
/// Manages waiting and running request queues, allocates KV cache blocks,
/// and produces `SchedulerOutput` each step for the executor.
pub struct Scheduler {
    config: SchedulerConfig,
    block_size: usize,
    max_model_len: usize,
    enable_prefix_caching: bool,
    requests: HashMap<RequestId, SchedulerRequest>,
    waiting: RequestQueue,
    running: Vec<RequestId>,
    max_loras: usize,
    finished: HashSet<RequestId>,
    kv_cache_manager: KVCacheManager,
    total_preemptions: usize,
    prefix_cache_lookups: usize,
    prefix_cache_hits: usize,
    paused: bool,
    prefix_cache_admission: PrefixCacheAdmission,
}

#[derive(Debug, Clone, Copy, Default)]
struct PrefixCacheAdmission {
    request_id: Option<RequestId>,
    cached_tokens: usize,
}

impl Scheduler {
    /// Create a new scheduler.
    ///
    /// `max_model_len` is the maximum sequence length the model supports.
    pub fn new(
        scheduler_config: SchedulerConfig,
        cache_config: &CacheConfig,
        num_cache_blocks: usize,
        max_model_len: usize,
    ) -> Self {
        let kv_cache_config = KVCacheConfig {
            num_blocks: num_cache_blocks,
            spec: rllm_cache::spec::KVCacheSpec {
                block_size: cache_config.block_size,
                num_layers: 1,   // placeholder — set properly from model config
                num_kv_heads: 1, // placeholder
                head_dim: 1,     // placeholder
                dtype: rllm_core::dtype::DType::F16,
                sliding_window: cache_config.sliding_window,
            },
        };

        let enable_prefix_caching = cache_config.enable_prefix_caching;
        let hash_algorithm = cache_config.prefix_hash_algorithm;

        let policy = scheduler_config.scheduling_policy;

        Self {
            config: scheduler_config,
            block_size: cache_config.block_size,
            max_model_len,
            enable_prefix_caching,
            requests: HashMap::new(),
            waiting: RequestQueue::new(policy),
            running: Vec::new(),
            max_loras: usize::MAX,
            finished: HashSet::new(),
            kv_cache_manager: KVCacheManager::new(
                kv_cache_config,
                enable_prefix_caching,
                hash_algorithm,
            ),
            total_preemptions: 0,
            prefix_cache_lookups: 0,
            prefix_cache_hits: 0,
            paused: false,
            prefix_cache_admission: PrefixCacheAdmission::default(),
        }
    }

    /// Create a scheduler with an externally constructed KV cache manager.
    pub fn with_kv_cache_manager(
        scheduler_config: SchedulerConfig,
        block_size: usize,
        max_model_len: usize,
        enable_prefix_caching: bool,
        kv_cache_manager: KVCacheManager,
    ) -> Self {
        let policy = scheduler_config.scheduling_policy;
        Self {
            config: scheduler_config,
            block_size,
            max_model_len,
            enable_prefix_caching,
            requests: HashMap::new(),
            waiting: RequestQueue::new(policy),
            running: Vec::new(),
            max_loras: usize::MAX,
            finished: HashSet::new(),
            kv_cache_manager,
            total_preemptions: 0,
            prefix_cache_lookups: 0,
            prefix_cache_hits: 0,
            paused: false,
            prefix_cache_admission: PrefixCacheAdmission::default(),
        }
    }

    /// Add a new request to the waiting queue.
    pub fn add_request(&mut self, request: InferenceRequest) {
        let request_id = request.request_id;
        let token_ids = request.token_ids.clone().unwrap_or_default();
        let priority = request.priority;
        let arrival_time = request.arrival_time;

        let sched_req = SchedulerRequest {
            request,
            prompt_token_ids: token_ids,
            num_computed_tokens: 0,
            cached_block_ids: Vec::new(),
            status: RequestStatus::Waiting,
        };

        self.requests.insert(request_id, sched_req);
        self.waiting.push(request_id, priority, arrival_time);
    }

    /// Abort a request. Cleans up KV cache blocks and removes all tracking.
    pub fn abort_request(&mut self, request_id: RequestId) {
        self.waiting.remove(request_id);
        self.running.retain(|id| *id != request_id);
        self.finished.remove(&request_id);
        self.requests.remove(&request_id);
        self.kv_cache_manager.free(request_id);
    }

    /// Run one scheduling step and return the output.
    #[tracing::instrument(skip_all, name = "schedule")]
    pub fn step(&mut self) -> SchedulerOutput {
        let start = std::time::Instant::now();

        if self.paused {
            return self.build_output(0, 0);
        }

        let mut output = SchedulerOutput::empty();
        let mut budget_used = 0usize;
        let max_budget = self.config.max_num_scheduled_tokens;

        // 1. Process finished/aborted requests
        self.process_finished(&mut output);

        // 2. Schedule running requests (decode: 1 token each)
        let decode_tokens = self.schedule_running(&mut output, &mut budget_used, max_budget);

        // 3. Schedule waiting requests (prefill)
        let prefill_tokens = self.schedule_waiting(&mut output, &mut budget_used, max_budget);

        output.token_budget_used = budget_used;
        output.stats = SchedulerStats {
            num_waiting: self.waiting.len(),
            num_running: self.running.len(),
            num_finished: output.finished.len(),
            total_preemptions: self.total_preemptions,
            prefill_tokens,
            decode_tokens,
        };

        // Record scheduler metrics.
        rllm_metrics::histogram!("rllm_scheduler_step_duration_seconds")
            .record(start.elapsed().as_secs_f64());
        rllm_metrics::record_scheduler_snapshot(
            output.stats.num_running,
            output.stats.num_waiting,
            budget_used,
            max_budget,
        );

        let cache_usage = self.kv_cache_manager.usage();
        rllm_metrics::record_kv_cache_usage(
            cache_usage.num_total_blocks,
            cache_usage.num_active_blocks,
            cache_usage.num_cached_hashes,
        );

        tracing::debug!(
            new = output.scheduled_new.len(),
            cached = output.scheduled_cached.len(),
            running = output.scheduled_running.len(),
            budget_used,
            preempted = output.preempted.len(),
            finished = output.finished.len(),
            "schedule step complete"
        );

        output
    }

    /// Pause scheduling. Steps will return empty output until resumed.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Resume scheduling.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Check if the scheduler is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Get the number of waiting requests.
    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Get the number of running requests.
    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    /// Get the number of active requests (waiting + running).
    pub fn num_active(&self) -> usize {
        self.requests.len()
    }

    /// Check if the scheduler has any pending work.
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Maximum sequence length (prompt + generated tokens) supported by the model.
    pub fn max_model_len(&self) -> usize {
        self.max_model_len
    }

    /// Reset the prefix cache. Fails if active requests exist.
    pub fn reset_prefix_cache(&mut self) -> Result<(), String> {
        self.kv_cache_manager.reset_prefix_cache()
    }

    /// Human-readable request state summary for debug logs.
    pub fn debug_request_state_summary(&self, last_finished: usize) -> String {
        rllm_metrics::debug_request_state_summary(
            self.waiting.len(),
            self.running.len(),
            last_finished,
            self.requests.len(),
        )
    }

    /// Human-readable KV cache block table summary for debug logs.
    pub fn debug_kv_cache_summary(&self) -> String {
        let usage = self.kv_cache_manager.usage();
        rllm_metrics::debug_kv_cache_summary(
            usage.num_total_blocks,
            usage.num_active_blocks,
            usage.num_free_blocks,
            usage.num_cached_hashes,
            usage.num_tracked_requests,
        )
    }

    /// Last prefix-cache-aware admission decision.
    ///
    /// Returns the request selected from the waiting queue and the amount of
    /// prefix work reused. This is mostly useful for tests and debug dumps.
    pub fn last_prefix_cache_admission(&self) -> Option<(RequestId, usize)> {
        self.prefix_cache_admission
            .request_id
            .map(|id| (id, self.prefix_cache_admission.cached_tokens))
    }

    // ── Internal scheduling methods ──────────────────────────────────────────

    /// Process finished and aborted requests.
    fn process_finished(&mut self, output: &mut SchedulerOutput) {
        // Collect finished request IDs
        let to_finish: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|(_, req)| req.status.is_finished())
            .map(|(id, _)| *id)
            .collect();

        for id in to_finish {
            self.finish_request_internal(id);
            output.finished.push(id);
        }
    }

    /// Schedule running requests (decode phase: 1 token per request).
    ///
    /// Returns the number of decode tokens scheduled.
    fn schedule_running(
        &mut self,
        output: &mut SchedulerOutput,
        budget_used: &mut usize,
        max_budget: usize,
    ) -> usize {
        let mut total_decode = 0usize;
        let running_ids: Vec<RequestId> = self.running.clone();

        for request_id in &running_ids {
            if *budget_used >= max_budget {
                break;
            }
            // Preempted below to make room for an earlier request.
            if output.preempted.contains(request_id) {
                break;
            }

            let sched_req = match self.requests.get_mut(request_id) {
                Some(r) => r,
                None => continue,
            };

            // Check if request has reached max model length
            let current_len = sched_req.num_computed_tokens;
            if current_len >= self.max_model_len {
                sched_req.status = RequestStatus::FinishedLength;
                continue;
            }

            // A running request whose prompt is not fully computed (chunked
            // prefill) continues with its next prompt chunk instead of decoding.
            let is_prefill_chunk = sched_req.needs_prefill();
            let tokens_to_schedule = if is_prefill_chunk {
                let mut chunk =
                    sched_req.num_remaining_tokens().min(max_budget.saturating_sub(*budget_used));
                if self.config.enable_chunked_prefill {
                    chunk = chunk.min(self.config.long_prefill_token_threshold);
                }
                if chunk == 0 {
                    continue;
                }
                chunk
            } else {
                // Determine how many tokens to schedule for this decode step.
                // With supported greedy N-gram speculative decoding, schedule
                // up to 1 + num_speculative_tokens (bounded by max_model_len
                // and remaining step budget). Unsupported sampling modes fall
                // back safely to standard 1-token decode.
                let spec_k = sched_req
                    .request
                    .sampling_params
                    .speculative_ngram_config()
                    .map(|c| c.num_speculative_tokens)
                    .unwrap_or(0);
                let remaining_model_len = self.max_model_len.saturating_sub(current_len);
                let remaining_budget = max_budget.saturating_sub(*budget_used);
                let tokens = (1 + spec_k).min(remaining_model_len).min(remaining_budget);
                if tokens == 0 {
                    continue;
                }
                tokens
            };

            // Check if we need new blocks beyond those already assigned to the
            // request (a previous speculative rejection may have rolled back
            // `num_computed_tokens` while leaving trailing blocks allocated).
            let allocated_blocks =
                self.kv_cache_manager.get_block_ids(*request_id).map(|b| b.len()).unwrap_or(0);
            let total_tokens = sched_req.num_computed_tokens + tokens_to_schedule;
            let needed_blocks = total_tokens.div_ceil(self.block_size);

            if needed_blocks > allocated_blocks {
                let allocated_capacity = allocated_blocks * self.block_size;
                // Out of blocks: preempt the most recently admitted request, as
                // vLLM does. It comes after this one, so it has no work in this
                // step yet, and the oldest requests always make progress.
                let mut allocated = false;
                while !allocated {
                    allocated = self
                        .kv_cache_manager
                        .allocate_slots(*request_id, total_tokens, allocated_capacity)
                        .is_some();
                    if !allocated {
                        let Some(&victim) = self.running.last() else { break };
                        self.preempt_request(victim);
                        output.preempted.push(victim);
                        if victim == *request_id {
                            break;
                        }
                    }
                }
                if !allocated {
                    break;
                }
            }

            let Some(sched_req) = self.requests.get_mut(request_id) else { continue };
            sched_req.num_computed_tokens += tokens_to_schedule;
            *budget_used += tokens_to_schedule;
            total_decode += tokens_to_schedule;

            output.scheduled_running.push(*request_id);
            if is_prefill_chunk {
                output.continuing_prefill.push(*request_id);
            }
            output.num_scheduled_tokens.insert(*request_id, tokens_to_schedule);

            // Copy block table to output
            if let Some(blocks) = self.kv_cache_manager.get_block_ids(*request_id) {
                output.block_tables.insert(*request_id, blocks.to_vec());
            }
        }

        total_decode
    }

    pub fn set_max_loras(&mut self, n: usize) {
        self.max_loras = n.max(1);
    }

    /// Append tokens that must be recomputed after a request was preempted.
    /// This keeps generated history in scheduler/prefix-cache state while
    /// the worker reconstructs its per-request KV state from the full prefix.
    pub fn append_recompute_tokens(&mut self, request_id: RequestId, tokens: &[u32]) {
        if let Some(request) = self.requests.get_mut(&request_id) {
            request.prompt_token_ids.extend_from_slice(tokens);
            request.cached_block_ids.clear();
            request.num_computed_tokens = 0;
        }
    }

    /// Reconcile a decode request's computed token count when speculative
    /// verification accepted fewer tokens than were optimistically scheduled.
    pub fn rollback_unaccepted_tokens(
        &mut self,
        request_id: RequestId,
        scheduled_tokens: usize,
        accepted_tokens: usize,
    ) {
        let unaccepted = scheduled_tokens.saturating_sub(accepted_tokens);
        if unaccepted == 0 {
            return;
        }
        if let Some(request) = self.requests.get_mut(&request_id) {
            request.num_computed_tokens = request.num_computed_tokens.saturating_sub(unaccepted);
        }
    }

    /// Return the scheduler's current computed token count for a tracked request.
    pub fn num_computed_tokens(&self, request_id: &RequestId) -> Option<usize> {
        self.requests.get(request_id).map(|r| r.num_computed_tokens)
    }
    /// Schedule waiting requests (prefill phase).
    ///
    /// Returns the number of prefill tokens scheduled.
    fn schedule_waiting(
        &mut self,
        output: &mut SchedulerOutput,
        budget_used: &mut usize,
        max_budget: usize,
    ) -> usize {
        let mut total_prefill = 0usize;
        let max_running = self.config.max_num_seqs;

        while !self.waiting.is_empty() && *budget_used < max_budget {
            // A request preempted in `schedule_running` must have its
            // generated history folded into the replay prompt by EngineCore
            // before it can be admitted again. Re-admit it on the next step.
            if !output.preempted.is_empty() {
                break;
            }
            // Check max running limit
            if self.running.len() >= max_running {
                break;
            }

            let request_id = match self.select_waiting_request() {
                Some(id) => id,
                None => break,
            };

            if let Some(id) = self.requests[&request_id].request.lora_adapter_id.as_ref() {
                let active: std::collections::HashSet<_> = self
                    .running
                    .iter()
                    .filter_map(|r| self.requests.get(r)?.request.lora_adapter_id.as_ref())
                    .collect();
                if active.len() >= self.max_loras && !active.contains(id) {
                    break;
                }
            }
            // Check prefix cache first (requires mutable borrow of kv_cache_manager)
            let num_cached = if self.enable_prefix_caching
                && self
                    .requests
                    .get(&request_id)
                    .map(|r| r.cached_block_ids.is_empty())
                    .unwrap_or(true)
            {
                let prompt_tokens = self
                    .requests
                    .get(&request_id)
                    .map(|r| r.prompt_token_ids.clone())
                    .unwrap_or_default();
                let skip_cache = self
                    .requests
                    .get(&request_id)
                    .map(|r| {
                        r.request.sampling_params.skip_reading_prefix_cache
                            || r.request.sampling_params.beam_search.is_some()
                    })
                    .unwrap_or(false);
                let result = self.kv_cache_manager.get_scoped_blocks(
                    request_id,
                    &prompt_tokens,
                    skip_cache,
                    self.requests[&request_id].request.cache_salt.as_deref(),
                    self.requests[&request_id].request.lora_adapter_id.as_deref(),
                );
                let cached = result.num_computed_tokens;
                self.prefix_cache_lookups += 1;
                if cached > 0 {
                    self.prefix_cache_hits += 1;
                }
                rllm_metrics::record_prefix_cache_lookup(
                    cached,
                    self.prefix_cache_lookups,
                    self.prefix_cache_hits,
                );
                // Update request state
                if let Some(sched_req) = self.requests.get_mut(&request_id) {
                    sched_req.cached_block_ids = result.cached_block_ids;
                    sched_req.num_computed_tokens = cached;
                }
                cached
            } else {
                self.requests.get(&request_id).map(|r| r.num_computed_tokens).unwrap_or(0)
            };

            let prompt_len =
                self.requests.get(&request_id).map(|r| r.prompt_token_ids.len()).unwrap_or(0);
            let remaining = prompt_len.saturating_sub(num_cached);
            if remaining == 0 {
                // Already fully cached — move to running
                self.waiting.pop_request(request_id);
                if let Some(sched_req) = self.requests.get_mut(&request_id) {
                    sched_req.status = RequestStatus::Running;
                }
                self.running.push(request_id);
                output.scheduled_cached.push(request_id);
                continue;
            }

            // Calculate tokens to schedule this step
            let available_budget = max_budget.saturating_sub(*budget_used);
            let mut tokens_to_schedule = remaining.min(available_budget);

            // Chunked prefill cap
            if self.config.enable_chunked_prefill {
                tokens_to_schedule =
                    tokens_to_schedule.min(self.config.long_prefill_token_threshold);
            }

            // Cap by max model length
            let remaining_model_len = self.max_model_len.saturating_sub(num_cached);
            tokens_to_schedule = tokens_to_schedule.min(remaining_model_len);

            if tokens_to_schedule == 0 {
                break;
            }

            // Admit a prompt only if all of it fits next to the prompts still being
            // computed. Otherwise long prompts take each other's blocks chunk by
            // chunk and keep preempting one another.
            let missing_blocks = self.missing_prompt_blocks(&request_id);
            if self.running.is_empty() {
                if self.kv_cache_manager.usage().num_free_blocks < missing_blocks {
                    self.release_waiting_prefixes(request_id);
                }
            } else {
                let promised: usize =
                    self.running.iter().map(|id| self.missing_prompt_blocks(id)).sum();
                if self.kv_cache_manager.usage().num_free_blocks < promised + missing_blocks {
                    break;
                }
            }

            // Allocate KV blocks
            let total_after = num_cached + tokens_to_schedule;
            match self.kv_cache_manager.allocate_slots(request_id, total_after, num_cached) {
                Some(_) => {}
                None => {
                    // Allocation failed — stop scheduling waiting requests
                    break;
                }
            }

            // Move from waiting to running
            self.waiting.pop_request(request_id);
            if let Some(sched_req) = self.requests.get_mut(&request_id) {
                sched_req.status = RequestStatus::Running;
                sched_req.num_computed_tokens = total_after;
            }
            self.running.push(request_id);

            output.scheduled_new.push(request_id);
            output.num_scheduled_tokens.insert(request_id, tokens_to_schedule);
            output.num_cached_tokens.insert(request_id, num_cached);
            *budget_used += tokens_to_schedule;
            total_prefill += tokens_to_schedule;

            // Copy block table
            if let Some(blocks) = self.kv_cache_manager.get_block_ids(request_id) {
                output.block_tables.insert(request_id, blocks.to_vec());
            }

            // Cache blocks for prefix reuse (beam search runs independent
            // full-context hypothesis passes and does not populate shared paged
            // KV blocks, so never publish its blocks to the prefix cache).
            let is_beam_search = self
                .requests
                .get(&request_id)
                .is_some_and(|r| r.request.sampling_params.beam_search.is_some());
            if self.enable_prefix_caching && !is_beam_search {
                self.kv_cache_manager.cache_blocks(request_id, total_after);
            }
        }

        total_prefill
    }

    /// Blocks a request still has to allocate before its whole prompt is stored.
    fn missing_prompt_blocks(&self, request_id: &RequestId) -> usize {
        let prompt_len = self.requests.get(request_id).map_or(0, |r| r.prompt_token_ids.len());
        let allocated = self.kv_cache_manager.get_block_ids(*request_id).map_or(0, <[_]>::len);
        prompt_len.div_ceil(self.block_size).saturating_sub(allocated)
    }

    /// Drop the cached prefixes held by waiting requests other than `keep`.
    ///
    /// With nothing running, those are the only blocks in use, so `keep` could
    /// otherwise wait forever. The requests look their prefixes up again later.
    fn release_waiting_prefixes(&mut self, keep: RequestId) {
        let waiting: Vec<RequestId> = self.waiting.iter().filter(|id| *id != keep).collect();
        for id in waiting {
            self.kv_cache_manager.free(id);
            if let Some(request) = self.requests.get_mut(&id) {
                request.cached_block_ids.clear();
                request.num_computed_tokens = 0;
            }
        }
    }

    /// Pick the waiting request with the largest reusable prefix.
    ///
    /// This keeps FCFS/priority behavior for cache misses, but when multiple
    /// waiting requests are ready it admits the request that can reuse the most
    /// full blocks first. That reduces prefill GPU work without changing the
    /// scheduler's fairness for uncached requests.
    fn select_waiting_request(&mut self) -> Option<RequestId> {
        let first = self.waiting.peek()?;
        self.prefix_cache_admission =
            PrefixCacheAdmission { request_id: Some(first), cached_tokens: 0 };

        if !self.enable_prefix_caching {
            return Some(first);
        }

        let mut best = first;
        let mut best_cached = self.requests.get(&first).map(|r| r.num_computed_tokens).unwrap_or(0);

        let queued: Vec<RequestId> = self.waiting.iter().collect();
        for request_id in queued {
            let should_probe = self
                .requests
                .get(&request_id)
                .map(|r| r.cached_block_ids.is_empty())
                .unwrap_or(false);
            if !should_probe {
                let cached =
                    self.requests.get(&request_id).map(|r| r.num_computed_tokens).unwrap_or(0);
                if cached > best_cached {
                    best = request_id;
                    best_cached = cached;
                }
                continue;
            }

            let (prompt_tokens, skip_cache) = match self.requests.get(&request_id) {
                Some(req) => (
                    req.prompt_token_ids.clone(),
                    req.request.sampling_params.skip_reading_prefix_cache
                        || req.request.sampling_params.beam_search.is_some(),
                ),
                None => continue,
            };

            let result = self.kv_cache_manager.get_scoped_blocks(
                request_id,
                &prompt_tokens,
                skip_cache,
                self.requests[&request_id].request.cache_salt.as_deref(),
                self.requests[&request_id].request.lora_adapter_id.as_deref(),
            );
            self.prefix_cache_lookups += 1;
            if result.num_computed_tokens > 0 {
                self.prefix_cache_hits += 1;
            }
            rllm_metrics::record_prefix_cache_lookup(
                result.num_computed_tokens,
                self.prefix_cache_lookups,
                self.prefix_cache_hits,
            );

            if let Some(req) = self.requests.get_mut(&request_id) {
                req.cached_block_ids = result.cached_block_ids;
                req.num_computed_tokens = result.num_computed_tokens;
            }

            if result.num_computed_tokens > best_cached {
                best = request_id;
                best_cached = result.num_computed_tokens;
            }
        }

        self.prefix_cache_admission =
            PrefixCacheAdmission { request_id: Some(best), cached_tokens: best_cached };
        Some(best)
    }

    /// Preempt a running request: free its blocks and move it back to waiting.
    fn preempt_request(&mut self, request_id: RequestId) {
        self.running.retain(|id| *id != request_id);
        self.kv_cache_manager.free(request_id);

        if let Some(sched_req) = self.requests.get_mut(&request_id) {
            sched_req.status = RequestStatus::Preempted;
            // Reset computed tokens — will need to recompute
            sched_req.num_computed_tokens = 0;
            sched_req.cached_block_ids.clear();

            // Move back to waiting
            sched_req.status = RequestStatus::Waiting;
            let priority = sched_req.request.priority;
            let arrival = sched_req.request.arrival_time;
            self.waiting.push(request_id, priority, arrival);
        }

        self.total_preemptions += 1;
        rllm_metrics::counter!("rllm_preemptions_total").increment(1);
    }

    /// Internal: finish a request and clean up.
    fn finish_request_internal(&mut self, request_id: RequestId) {
        self.running.retain(|id| *id != request_id);
        self.waiting.remove(request_id);
        self.kv_cache_manager.free(request_id);
        self.finished.insert(request_id);
    }

    /// Build an empty output with current stats.
    fn build_output(&self, prefill_tokens: usize, decode_tokens: usize) -> SchedulerOutput {
        let mut output = SchedulerOutput::empty();
        output.stats = SchedulerStats {
            num_waiting: self.waiting.len(),
            num_running: self.running.len(),
            num_finished: 0,
            total_preemptions: self.total_preemptions,
            prefill_tokens,
            decode_tokens,
        };
        output
    }
}

#[cfg(test)]
mod tests {
    use rllm_cache::spec::{KVCacheConfig, KVCacheSpec};
    use rllm_core::{
        config::{PrefixHashAlgorithm, SchedulingPolicy},
        dtype::DType,
        request::SamplingParams,
    };

    use super::*;

    fn make_scheduler(block_size: usize, num_blocks: usize, max_seqs: usize) -> Scheduler {
        let kv_config = KVCacheConfig {
            num_blocks,
            spec: KVCacheSpec {
                block_size,
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 64,
                dtype: DType::F16,
                sliding_window: None,
            },
        };
        let kv_mgr = KVCacheManager::new(kv_config, false, PrefixHashAlgorithm::Sha256Cbor);

        let sched_config = SchedulerConfig {
            max_num_seqs: max_seqs,
            max_num_batched_tokens: 4096,
            max_num_scheduled_tokens: 4096,
            long_prefill_token_threshold: 512,
            enable_chunked_prefill: false,
            scheduling_policy: SchedulingPolicy::FCFS,
            stream_interval: 1,
            async_scheduling: false,
        };

        Scheduler::with_kv_cache_manager(sched_config, block_size, 1024, false, kv_mgr)
    }

    fn make_request(token_count: u32, priority: i32) -> InferenceRequest {
        InferenceRequest {
            request_id: RequestId::new(),
            prompt: None,
            token_ids: Some((0..token_count).collect()),
            messages: None,
            sampling_params: SamplingParams::default(),
            arrival_time: std::time::Instant::now(),
            priority,
            stream: false,
            cache_salt: None,
            lora_adapter_id: None,
        }
    }

    #[test]
    fn fcfs_scheduling_order() {
        let mut sched = make_scheduler(4, 100, 10);

        let r1 = make_request(4, 0);
        let r2 = make_request(4, 0);
        let r3 = make_request(4, 0);
        let id1 = r1.request_id;
        let id2 = r2.request_id;
        let id3 = r3.request_id;

        sched.add_request(r1);
        sched.add_request(r2);
        sched.add_request(r3);

        let out = sched.step();
        assert_eq!(out.scheduled_new.len(), 3);
        assert_eq!(out.scheduled_new[0], id1);
        assert_eq!(out.scheduled_new[1], id2);
        assert_eq!(out.scheduled_new[2], id3);
    }

    #[test]
    fn continuous_batching_staggered_arrivals() {
        let mut sched = make_scheduler(4, 100, 10);

        // Add first request and step
        let r1 = make_request(8, 0);
        let id1 = r1.request_id;
        sched.add_request(r1);
        let out1 = sched.step();
        assert!(out1.scheduled_new.contains(&id1));

        // Add second request while first is still running
        let r2 = make_request(4, 0);
        let id2 = r2.request_id;
        sched.add_request(r2);
        let out2 = sched.step();
        assert!(out2.scheduled_running.contains(&id1)); // r1 decode
        assert!(out2.scheduled_new.contains(&id2)); // r2 prefill
    }

    #[test]
    fn max_num_seqs_limit() {
        let mut sched = make_scheduler(4, 100, 2); // max 2 running

        let r1 = make_request(4, 0);
        let r2 = make_request(4, 0);
        let r3 = make_request(4, 0);
        sched.add_request(r1);
        sched.add_request(r2);
        sched.add_request(r3);

        let out = sched.step();
        // Only 2 should be scheduled (max_num_seqs = 2)
        assert_eq!(out.scheduled_new.len(), 2);
        assert_eq!(sched.num_waiting(), 1);
    }

    #[test]
    fn memory_pressure_preemption() {
        // Very limited blocks: block_size=4, only 3 usable blocks (4 total - 1 null)
        let mut sched = make_scheduler(4, 4, 10);

        // First request uses 1 block
        let r1 = make_request(4, 0);
        let id1 = r1.request_id;
        sched.add_request(r1);
        let out1 = sched.step();
        assert!(out1.scheduled_new.contains(&id1));

        // Second request tries to decode — may preempt if no blocks
        // After first step, r1 is running and using 1 block.
        // Decode of r1 needs block for token 5 (1 new block)
        let out2 = sched.step();
        // r1 should still be running (it has blocks)
        assert!(out2.scheduled_running.contains(&id1) || out2.preempted.contains(&id1));
    }

    #[test]
    fn newest_request_is_preempted_and_the_oldest_keeps_running() {
        // Four usable blocks of 4 tokens; both prompts fill two.
        let mut sched = make_scheduler(4, 5, 10);
        let (first, second) = (make_request(8, 0), make_request(8, 0));
        let (id1, id2) = (first.request_id, second.request_id);
        sched.add_request(first);
        sched.add_request(second);
        assert_eq!(sched.step().scheduled_new, [id1, id2]);

        // Decoding needs a third block for the first request.
        let out = sched.step();
        assert_eq!(out.scheduled_running, [id1]);
        assert_eq!(out.preempted, [id2]);
        assert_eq!(out.block_tables[&id1].len(), 3);
        assert!(!out.num_scheduled_tokens.contains_key(&id2));
    }

    #[test]
    fn long_prompts_that_do_not_fit_together_run_one_after_another() {
        // Ten usable blocks; each prompt needs six and arrives in chunks of one.
        let mut sched = make_scheduler(4, 11, 10);
        sched.config.enable_chunked_prefill = true;
        sched.config.long_prefill_token_threshold = 4;
        let (first, second) = (make_request(24, 0), make_request(24, 0));
        let (id1, id2) = (first.request_id, second.request_id);
        sched.add_request(first);
        sched.add_request(second);

        assert_eq!(sched.step().scheduled_new, [id1]);
        for _ in 0..5 {
            let out = sched.step();
            assert_eq!(out.scheduled_running, [id1]);
            assert!(out.scheduled_new.is_empty() && out.preempted.is_empty());
        }
        sched.abort_request(id1);
        assert_eq!(sched.step().scheduled_new, [id2]);
        assert_eq!(sched.total_preemptions, 0);
    }

    #[test]
    fn cached_prefixes_of_waiting_requests_do_not_block_admission() {
        let spec = KVCacheSpec {
            block_size: 4,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            dtype: DType::F16,
            sliding_window: None,
        };
        let cache = KVCacheManager::new(
            KVCacheConfig { num_blocks: 9, spec },
            true,
            PrefixHashAlgorithm::Sha256Cbor,
        );
        let config = make_scheduler(4, 2, 10).config;
        let mut sched = Scheduler::with_kv_cache_manager(config, 4, 1024, true, cache);
        let request = |tokens: std::ops::Range<u32>| {
            let mut request = make_request(0, 0);
            request.token_ids = Some(tokens.collect());
            request
        };
        // Leave two unrelated prefixes of four blocks in the cache.
        for tokens in [0..16, 100..116] {
            let seed = request(tokens);
            let id = seed.request_id;
            sched.add_request(seed);
            sched.step();
            sched.abort_request(id);
        }
        // Both hold their cached blocks while waiting, which fills the pool.
        let (first, second) = (request(0..28), request(100..128));
        sched.add_request(first);
        sched.add_request(second);
        assert_eq!(sched.step().scheduled_new.len(), 1);
    }

    #[test]
    fn pause_resume() {
        let mut sched = make_scheduler(4, 100, 10);
        sched.add_request(make_request(4, 0));

        sched.pause();
        let out = sched.step();
        assert_eq!(out.num_scheduled(), 0);
        assert!(sched.is_paused());

        sched.resume();
        let out = sched.step();
        assert_eq!(out.scheduled_new.len(), 1);
        assert!(!sched.is_paused());
    }

    #[test]
    fn abort_request_cleans_up() {
        let mut sched = make_scheduler(4, 100, 10);
        let r = make_request(4, 0);
        let id = r.request_id;
        sched.add_request(r);

        let out = sched.step();
        assert!(out.scheduled_new.contains(&id));

        sched.abort_request(id);
        assert_eq!(sched.num_active(), 0);
        assert!(!sched.has_work() || sched.num_running() == 0);
    }

    #[test]
    fn token_budget_respected() {
        let mut sched = make_scheduler(4, 100, 10);
        // Override max_scheduled_tokens to be small
        sched.config.max_num_scheduled_tokens = 8;

        // 3 requests with 4 tokens each = 12 total, but budget is 8
        sched.add_request(make_request(4, 0));
        sched.add_request(make_request(4, 0));
        sched.add_request(make_request(4, 0));

        let out = sched.step();
        assert!(out.token_budget_used <= 8);
    }

    #[test]
    fn block_allocation_count() {
        let mut sched = make_scheduler(4, 100, 10);
        let r = make_request(8, 0); // 8 tokens, block_size=4 → 2 blocks
        let id = r.request_id;
        sched.add_request(r);

        let out = sched.step();
        let blocks = out.block_tables.get(&id).unwrap();
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn chunked_prefill_splits_long_prompt() {
        let mut sched = make_scheduler(4, 100, 10);
        sched.config.enable_chunked_prefill = true;
        sched.config.long_prefill_token_threshold = 4;
        sched.config.max_num_scheduled_tokens = 4096;

        let r = make_request(12, 0); // 12 tokens, threshold 4
        let id = r.request_id;
        sched.add_request(r);

        // First step: only 4 tokens scheduled
        let out1 = sched.step();
        assert_eq!(out1.num_scheduled_tokens.get(&id), Some(&4));
        assert!(out1.scheduled_new.contains(&id));

        // Next steps: request is running but still prefilling, so it gets the
        // remaining prompt chunks (not a 1-token decode).
        let out2 = sched.step();
        assert_eq!(out2.num_scheduled_tokens.get(&id), Some(&4));
        assert!(out2.scheduled_running.contains(&id));
        assert!(out2.continuing_prefill.contains(&id));

        let out3 = sched.step();
        assert_eq!(out3.num_scheduled_tokens.get(&id), Some(&4));
        assert!(out3.continuing_prefill.contains(&id));

        // Prompt fully computed: decode with 1 token.
        let out4 = sched.step();
        assert_eq!(out4.num_scheduled_tokens.get(&id), Some(&1));
        assert!(out4.scheduled_running.contains(&id));
        assert!(!out4.continuing_prefill.contains(&id));
    }

    #[test]
    fn empty_step_when_no_requests() {
        let sched = make_scheduler(4, 100, 10);
        // No requests added
        // Can't call step() on immutable, but we can test with a fresh mutable
        let mut sched = sched;
        let out = sched.step();
        assert_eq!(out.num_scheduled(), 0);
        assert_eq!(out.token_budget_used, 0);
    }

    #[test]
    fn has_work_reflects_queue_state() {
        let mut sched = make_scheduler(4, 100, 10);
        assert!(!sched.has_work());

        sched.add_request(make_request(4, 0));
        assert!(sched.has_work());
    }

    #[test]
    fn speculative_scheduling_only_activates_for_supported_greedy_ngram() {
        use rllm_core::request::SpeculativeDecodingConfig;

        let mut sched = make_scheduler(4, 100, 10);

        let mut greedy_req = make_request(4, 0);
        greedy_req.sampling_params.temperature = 0.0;
        greedy_req.sampling_params.speculative_decoding = Some(SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 3,
            min_ngram: 2,
            max_ngram: 4,
        });
        let greedy_id = greedy_req.request_id;

        let mut stochastic_req = make_request(4, 0);
        stochastic_req.sampling_params.temperature = 0.8;
        stochastic_req.sampling_params.speculative_decoding = Some(SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 3,
            min_ngram: 2,
            max_ngram: 4,
        });
        let stochastic_id = stochastic_req.request_id;

        sched.add_request(greedy_req);
        sched.add_request(stochastic_req);

        // Step 1: prefill both prompts.
        let out1 = sched.step();
        assert_eq!(out1.num_scheduled_tokens.get(&greedy_id), Some(&4));
        assert_eq!(out1.num_scheduled_tokens.get(&stochastic_id), Some(&4));

        // Step 2: decode — greedy gets 1 + 3 = 4 tokens, stochastic falls back to 1.
        let out2 = sched.step();
        assert_eq!(out2.num_scheduled_tokens.get(&greedy_id), Some(&4));
        assert_eq!(out2.num_scheduled_tokens.get(&stochastic_id), Some(&1));
    }

    #[test]
    fn rollback_unaccepted_tokens_reconciles_position_and_reuses_allocated_blocks() {
        use rllm_core::request::SpeculativeDecodingConfig;

        let mut sched = make_scheduler(4, 100, 10);
        let mut req = make_request(4, 0);
        req.sampling_params.temperature = 0.0;
        req.sampling_params.speculative_decoding = Some(SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 5,
            min_ngram: 2,
            max_ngram: 4,
        });
        let rid = req.request_id;
        sched.add_request(req);

        // Step 1: prefill 4 tokens (1 block).
        let out1 = sched.step();
        assert_eq!(out1.block_tables[&rid].len(), 1);
        assert_eq!(sched.num_computed_tokens(&rid), Some(4));

        // Step 2: decode schedules 1 + 5 = 6 tokens -> total 10 -> 3 blocks allocated.
        let out2 = sched.step();
        assert_eq!(out2.num_scheduled_tokens.get(&rid), Some(&6));
        assert_eq!(out2.block_tables[&rid].len(), 3);
        assert_eq!(sched.num_computed_tokens(&rid), Some(10));

        // First draft rejected: only 1 token valid -> roll back 5 unaccepted tokens to 5.
        sched.rollback_unaccepted_tokens(rid, 6, 1);
        assert_eq!(sched.num_computed_tokens(&rid), Some(5));

        // Step 3: next decode schedules 6 tokens -> total 5 + 6 = 11 -> still fits in 3 blocks.
        let out3 = sched.step();
        assert_eq!(out3.num_scheduled_tokens.get(&rid), Some(&6));
        assert_eq!(out3.block_tables[&rid].len(), 3);
        assert_eq!(sched.num_computed_tokens(&rid), Some(11));
    }
}
