use std::collections::{HashMap, HashSet};

use anyhow::Result;
use rllm_core::{
    ids::RequestId,
    output::{CompletionOutput, FinishReason, RequestOutput, Usage},
    request::{InferenceRequest, SamplingParams},
};
use rllm_executor::Executor;
use rllm_scheduler::Scheduler;

/// Per-request state tracked by the engine core across steps.
struct EngineRequest {
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    sampling_params: SamplingParams,
    #[expect(dead_code)]
    prompt_text: Option<String>,
    max_tokens: u32,
    /// Arrival time (from the original InferenceRequest) for TTFT/e2e latency.
    arrival_time: std::time::Instant,
    /// Whether the first token has been generated (for TTFT).
    first_token_generated: bool,
}

impl EngineRequest {
    #[expect(dead_code)]
    fn num_tokens(&self) -> usize {
        self.prompt_token_ids.len() + self.generated_token_ids.len()
    }
}

/// Core engine that owns the executor and scheduler, orchestrating inference steps.
///
/// Each call to `step()` runs one iteration:
/// 1. Scheduler decides which requests to schedule
/// 2. Executor runs the model forward pass and sampling
/// 3. Engine processes outputs (check stopping conditions, build responses)
pub struct EngineCore {
    executor: Box<dyn Executor>,
    scheduler: Scheduler,
    requests: HashMap<RequestId, EngineRequest>,
    eos_token_id: u32,
    stop_token_ids: HashSet<u32>,
}

impl EngineCore {
    pub fn new(executor: Box<dyn Executor>, scheduler: Scheduler, eos_token_id: u32) -> Self {
        Self {
            executor,
            scheduler,
            requests: HashMap::new(),
            eos_token_id,
            stop_token_ids: HashSet::from([eos_token_id]),
        }
    }

    pub fn with_stop_token_ids(mut self, stop_token_ids: Vec<u32>) -> Self {
        self.stop_token_ids.extend(stop_token_ids);
        self.stop_token_ids.insert(self.eos_token_id);
        self
    }

    /// Add a new inference request.
    ///
    /// Tokenizes the prompt if token IDs are not already provided,
    /// registers with the scheduler and executor.
    pub fn add_request(&mut self, mut request: InferenceRequest) -> Result<()> {
        if let Some(adapter_id) = request.lora_adapter_id.as_deref()
            && let Some(namespace) = self.executor.lora_cache_namespace(adapter_id)
        {
            let user_salt = request.cache_salt.take().unwrap_or_default();
            request.cache_salt = Some(format!(
                "rllm-lora-cache-v1:{}:{}:{}:{}",
                namespace.len(),
                namespace,
                user_salt.len(),
                user_salt
            ));
        }
        let request_id = request.request_id;
        request.sampling_params.validate()?;
        let token_ids = request.token_ids.clone().unwrap_or_default();
        let max_tokens = request.sampling_params.max_tokens.unwrap_or(16);
        let sampling_params = request.sampling_params.clone();
        let prompt_text = request.prompt.clone();

        self.executor.add_request(
            request_id,
            token_ids.clone(),
            sampling_params.clone(),
            request.lora_adapter_id.clone(),
        )?;

        let engine_req = EngineRequest {
            prompt_token_ids: token_ids,
            generated_token_ids: Vec::new(),
            sampling_params,
            prompt_text,
            max_tokens,
            arrival_time: request.arrival_time,
            first_token_generated: false,
        };

        self.requests.insert(request_id, engine_req);
        self.scheduler.add_request(request);

        rllm_metrics::counter!("rllm_requests_total").increment(1);

        Ok(())
    }

    /// Abort a request.
    pub fn abort_request(&mut self, request_id: RequestId) {
        self.scheduler.abort_request(request_id);
        self.executor.abort_request(&request_id);
        self.requests.remove(&request_id);
    }

    /// Run one engine step. Returns outputs for requests that produced tokens
    /// this step, including any that have finished.
    #[tracing::instrument(skip_all, name = "engine_step")]
    pub fn step(&mut self) -> Vec<RequestOutput> {
        // 1. Schedule.
        let scheduler_output = self.scheduler.step();

        // A preempted sequence has lost its KV blocks. Fold already-generated
        // tokens into the prompt being replayed so its next prefill rebuilds
        // the exact continuation context before decoding resumes.
        for request_id in &scheduler_output.preempted {
            if let Some(request) = self.requests.get(request_id) {
                self.scheduler.append_recompute_tokens(*request_id, &request.generated_token_ids);
            }
        }

        if scheduler_output.num_scheduled() == 0 {
            return vec![];
        }

        // 2. Execute model.
        let exec_result = match self.executor.execute_model(&scheduler_output) {
            Ok(output) => output,
            Err(e) => {
                // `Display` only prints the outer anyhow context (for example
                // "Qwen layer 0"), which hides the Candle operation that
                // actually failed. Keep the complete error chain in normal
                // error-level logs so CPU backend failures are diagnosable.
                tracing::error!(error = ?e, "Executor error");
                tracing::debug!(
                    "{}",
                    rllm_metrics::debug_scheduler_output_dump(
                        scheduler_output.scheduled_new.len(),
                        scheduler_output.scheduled_cached.len(),
                        scheduler_output.scheduled_running.len(),
                        scheduler_output.token_budget_used,
                        scheduler_output.preempted.len(),
                        scheduler_output.finished.len(),
                    )
                );
                tracing::debug!(
                    "{}",
                    self.scheduler.debug_request_state_summary(scheduler_output.finished.len())
                );
                tracing::debug!("{}", self.scheduler.debug_kv_cache_summary());
                let affected_ids: HashSet<RequestId> = scheduler_output
                    .scheduled_new
                    .iter()
                    .chain(scheduler_output.scheduled_cached.iter())
                    .chain(scheduler_output.scheduled_running.iter())
                    .copied()
                    .collect();
                let mut error_outputs = Vec::with_capacity(affected_ids.len());
                for request_id in affected_ids {
                    self.scheduler.abort_request(request_id);
                    self.executor.abort_request(&request_id);
                    if let Some(req) = self.requests.remove(&request_id) {
                        let prompt_tokens =
                            u32::try_from(req.prompt_token_ids.len()).unwrap_or(u32::MAX);
                        let completion_tokens =
                            u32::try_from(req.generated_token_ids.len()).unwrap_or(u32::MAX);
                        error_outputs.push(RequestOutput {
                            request_id,
                            outputs: vec![CompletionOutput {
                                index: 0,
                                text: String::new(),
                                token_ids: Vec::new(),
                                finish_reason: Some(FinishReason::Error),
                                logprobs: None,
                            }],
                            finished: true,
                            usage: Usage {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens.saturating_add(completion_tokens),
                            },
                        });
                    }
                }
                return error_outputs;
            }
        };

        // Record token throughput metrics.
        let n_sampled = exec_result.num_tokens() as u64;
        rllm_metrics::counter!("rllm_generated_tokens_total").increment(n_sampled);

        // 3. Process outputs.
        let mut outputs = Vec::new();

        for per_req in &exec_result.per_request_outputs {
            let request_id = per_req.request_id;
            // Partial prefill chunk: KV filled, nothing sampled, nothing to emit.
            if per_req.token_ids.is_empty() {
                continue;
            }
            let mut finished = None;

            for &token_id in &per_req.token_ids {
                if let Some(req) = self.requests.get_mut(&request_id) {
                    req.generated_token_ids.push(token_id);

                    // TTFT: record time from arrival to first generated token.
                    if !req.first_token_generated {
                        req.first_token_generated = true;
                        let ttft = req.arrival_time.elapsed().as_secs_f64();
                        rllm_metrics::histogram!("rllm_ttft_seconds").record(ttft);
                    }

                    // Check stopping conditions.
                    let reached_eos =
                        self.stop_token_ids.contains(&token_id) && !req.sampling_params.ignore_eos;
                    let reached_length = req.generated_token_ids.len() >= req.max_tokens as usize;
                    let hit_stop_token = req.sampling_params.stop_token_ids.contains(&token_id);

                    if reached_eos || hit_stop_token {
                        finished = Some(FinishReason::Stop);
                        break;
                    } else if reached_length {
                        finished = Some(FinishReason::Length);
                        break;
                    }
                }
            }

            // Build output for this request.
            if let Some(req) = self.requests.get(&request_id) {
                let prompt_tokens = u32::try_from(req.prompt_token_ids.len()).unwrap_or(u32::MAX);
                let completion_tokens =
                    u32::try_from(req.generated_token_ids.len()).unwrap_or(u32::MAX);

                // Record prompt tokens on first output.
                if !req.first_token_generated {
                    rllm_metrics::counter!("rllm_prompt_tokens_total")
                        .increment(prompt_tokens as u64);
                }

                outputs.push(RequestOutput {
                    request_id,
                    outputs: vec![CompletionOutput {
                        index: 0,
                        text: String::new(),
                        token_ids: per_req.token_ids.clone(),
                        finish_reason: finished,
                        logprobs: None,
                    }],
                    finished: finished.is_some(),
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens.saturating_add(completion_tokens),
                    },
                });
            }
        }

        // 4. Clean up finished requests.
        let finished_ids: Vec<RequestId> =
            outputs.iter().filter(|o| o.finished).map(|o| o.request_id).collect();

        for id in &finished_ids {
            // Tell the scheduler to stop tracking this request so has_work()
            // and future step() calls no longer include it.
            self.scheduler.abort_request(*id);
            self.executor.abort_request(id);

            if let Some(req) = self.requests.remove(id) {
                // Record e2e latency and finished count.
                let elapsed = req.arrival_time.elapsed().as_secs_f64();
                rllm_metrics::histogram!("rllm_e2e_latency_seconds").record(elapsed);
                rllm_metrics::counter!("rllm_requests_finished_total").increment(1);
                rllm_metrics::record_tokens_per_second(
                    req.generated_token_ids.len() as u32,
                    elapsed,
                );
                // TPOT approximation: e2e / num_generated_tokens.
                if req.generated_token_ids.len() > 1 {
                    let tpot = elapsed / req.generated_token_ids.len() as f64;
                    rllm_metrics::histogram!("rllm_tpot_seconds").record(tpot);
                }
            }
        }

        outputs
    }

    /// Check if there is any pending work.
    pub fn has_work(&self) -> bool {
        self.scheduler.has_work()
    }

    /// Get the number of active requests.
    pub fn num_active_requests(&self) -> usize {
        self.requests.len()
    }

    /// Reset the prefix cache.
    pub fn reset_prefix_cache(&mut self) -> Result<(), String> {
        self.scheduler.reset_prefix_cache()
    }

    /// Load a LoRA adapter from `dir` and register it under `adapter_id` for
    /// later requests to select via `InferenceRequest.lora_adapter_id`.
    pub fn load_lora_adapter(&mut self, adapter_id: &str, dir: &std::path::Path) -> Result<()> {
        self.executor.load_lora_adapter(adapter_id, dir)
    }

    /// Unregister a loaded LoRA adapter. Returns `false` if no adapter was
    /// registered under that id.
    pub fn unload_lora_adapter(&mut self, adapter_id: &str) -> bool {
        self.executor.unload_lora_adapter(adapter_id)
    }

    /// Ids of all currently loaded LoRA adapters.
    pub fn loaded_lora_adapter_ids(&self) -> Vec<String> {
        self.executor.loaded_lora_adapter_ids()
    }
}
