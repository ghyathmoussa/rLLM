use std::collections::{HashMap, HashSet};

use anyhow::Result;
use rllm_cache::spec::KVCacheConfig;
use rllm_core::{ids::RequestId, request::SamplingParams};
#[cfg(feature = "structured")]
use rllm_sampling::StructuredOutputManager;
#[cfg(feature = "candle-backend")]
use rllm_sampling::{BeamSearch, BeamSearchConfig, verify_speculative_drafts};
use rllm_sampling::{NGramProposer, Sampler, SamplingInput, SpeculativeProposer};
use rllm_scheduler::SchedulerOutput;
use rllm_worker::Worker;

use crate::executor::{Executor, ExecutorOutput, PerRequestOutput};

enum PendingStateUpdate {
    PartialPrefill {
        request_id: RequestId,
        advance_by: usize,
    },
    PrefillSampled {
        request_id: RequestId,
        advance_by: usize,
        token_id: u32,
    },
    DecodeSampled {
        request_id: RequestId,
        token_id: u32,
    },
    #[cfg(feature = "candle-backend")]
    SpeculativeVerified {
        request_id: RequestId,
        accepted_tokens: Vec<u32>,
        valid_positions: usize,
        eager_kv_valid_len: Option<usize>,
    },
    #[cfg(feature = "candle-backend")]
    BeamCompleted {
        request_id: RequestId,
        advance_by: usize,
        token_ids: Vec<u32>,
    },
}

/// Single-process executor that owns one worker in the same process.
///
/// Delegates all calls directly to the worker. In the future, a
/// `MultiProcExecutor` will use IPC to coordinate multiple workers.
pub struct UniProcExecutor {
    worker: Worker,
    sampler: Sampler,
    eos_token_id: u32,
    #[cfg(feature = "structured")]
    structured_outputs: Option<StructuredOutputManager>,
}

impl UniProcExecutor {
    pub fn new(mut worker: Worker) -> Self {
        let eos_token_id = worker.model_config().vocab_size as u32; // placeholder
        let sampler = worker.take_sampler().unwrap_or_default();
        Self {
            worker,
            sampler,
            eos_token_id,
            #[cfg(feature = "structured")]
            structured_outputs: None,
        }
    }

    /// Get a reference to the underlying worker.
    pub fn worker(&self) -> &Worker {
        &self.worker
    }

    /// Get a mutable reference to the underlying worker.
    pub fn worker_mut(&mut self) -> &mut Worker {
        &mut self.worker
    }

    /// Set the EOS token ID (should be called after model loading).
    pub fn set_eos_token_id(&mut self, eos_token_id: u32) {
        self.eos_token_id = eos_token_id;
    }

    #[cfg(feature = "structured")]
    pub fn configure_structured_outputs(
        &mut self,
        backend: rllm_core::request::StructuredOutputBackend,
        tokenizer_backend: &str,
        vocab_size: usize,
        stop_token_ids: &[u32],
    ) -> Result<()> {
        let manager = StructuredOutputManager::with_backend(
            backend,
            tokenizer_backend,
            vocab_size,
            stop_token_ids,
        )?;
        tracing::info!(backend = manager.backend_name(), "structured outputs enabled");
        self.structured_outputs = Some(manager);
        Ok(())
    }
}

impl Executor for UniProcExecutor {
    fn initialize(
        &mut self,
        kv_cache_configs: &[KVCacheConfig],
        gpu_memory_utilization: f32,
    ) -> Result<usize> {
        self.worker.initialize_cuda_device()?;
        // Weights must be resident before profiling free memory.
        self.worker.load_model_weights()?;
        let num_blocks = if let Some(config) = kv_cache_configs.first() {
            // Calibrate INT8 KV cache scales from a forward pass with
            // representative tokens.  No-op when the cache dtype is not INT8.
            self.worker.calibrate_kv_cache(&config.spec)?;

            // CPU inference uses Candle's per-request KV cache.  The block
            // count remains a logical scheduler limit, so do not try to size
            // it from GPU memory (which is zero on a CPU worker).
            let fitted = if self.worker.device().is_cpu() {
                config.num_blocks
            } else {
                // Profile GPU memory and shrink the requested (worst-case)
                // block count to what actually fits.
                self.worker.fit_kv_blocks(
                    &config.spec,
                    gpu_memory_utilization,
                    config.num_blocks,
                )?
            };
            let fitted_config = KVCacheConfig { num_blocks: fitted, spec: config.spec.clone() };
            self.worker.initialize_kv_cache(&fitted_config)?;

            // Opt-in CUDA decode graph warmup/capture (no-op unless
            // `cuda_graph_replay_enabled` is set via `RLLM_CUDA_GRAPHS=1`
            // or `Worker::set_cuda_graph_replay_enabled(true)`).
            self.worker.warm_up()?;

            fitted
        } else {
            0
        };
        Ok(num_blocks)
    }

    fn determine_available_memory(&self) -> Result<usize> {
        self.worker.determine_available_memory()
    }

    #[tracing::instrument(skip_all, name = "model_forward")]
    fn execute_model(&mut self, scheduler_output: &SchedulerOutput) -> Result<ExecutorOutput> {
        let start = std::time::Instant::now();

        #[cfg(feature = "structured")]
        if let Some(manager) = &mut self.structured_outputs {
            for request_id in &scheduler_output.finished {
                manager.remove(request_id);
            }
        }

        // 0. Propose speculative draft tokens for eligible greedy decode requests.
        let continuing_prefill: HashSet<RequestId> =
            scheduler_output.continuing_prefill.iter().copied().collect();
        let mut speculative_draft_map: HashMap<RequestId, Vec<u32>> = HashMap::new();
        for rid in &scheduler_output.scheduled_running {
            // Clear any leftover drafts before deciding for this step.
            self.worker.model_runner_mut().take_speculative_drafts(rid);

            if continuing_prefill.contains(rid) {
                continue;
            }

            let max_scheduled_drafts = scheduler_output
                .num_scheduled_tokens
                .get(rid)
                .copied()
                .unwrap_or(0)
                .saturating_sub(1);
            if max_scheduled_drafts == 0 {
                continue;
            }

            let spec_cfg = self
                .worker
                .model_runner()
                .get_sampling_params(rid)
                .and_then(|p| p.speculative_ngram_config().cloned());

            if let Some(cfg) = spec_cfg {
                let (prompt, generated) =
                    self.worker.model_runner().get_context_token_ids(rid).unwrap_or_default();
                let mut context = prompt;
                context.extend_from_slice(&generated);

                let max_drafts = cfg.num_speculative_tokens.min(max_scheduled_drafts);
                let proposer = NGramProposer::new(cfg.min_ngram, cfg.max_ngram);
                let proposal = proposer.propose(&context, max_drafts);

                if !proposal.token_ids.is_empty() {
                    speculative_draft_map.insert(*rid, proposal.token_ids.clone());
                    self.worker.model_runner_mut().set_speculative_drafts(*rid, proposal.token_ids);
                }
            }
        }

        // 1. Build input tensors from scheduler output.
        let batch = self.worker.model_runner_mut().build_tensors(scheduler_output)?;

        if batch.num_seqs == 0 {
            return Ok(ExecutorOutput::empty());
        }

        // 2. Build attention metadata.
        #[cfg_attr(not(feature = "candle-backend"), allow(unused_mut))]
        let mut attn_meta = self.worker.model_runner().build_attention_metadata(&batch);

        // 3. Model forward pass.
        let vocab_size = self.worker.model_runner().vocab_size();

        // Row of each request's first logits in the batched output. Speculative
        // requests need every position; others need the last one, and prompt
        // chunks that do not finish the prompt need none.
        #[cfg(feature = "candle-backend")]
        let logit_rows = {
            let mut positions = Vec::with_capacity(batch.num_seqs);
            let mut rows = Vec::with_capacity(batch.num_seqs);
            let mut start = 0usize;
            for i in 0..batch.num_seqs {
                let (id, tokens) = (&batch.request_ids[i], batch.tokens_per_seq[i]);
                let runner = self.worker.model_runner();
                rows.push(positions.len());
                if !batch.is_prefill[i] && speculative_draft_map.contains_key(id) {
                    positions.extend(start..start + tokens);
                } else if !batch.is_prefill[i]
                    || runner.num_computed(id) + tokens >= runner.prompt_len(id)
                {
                    positions.push(start + tokens - 1);
                }
                start += tokens;
            }
            // The model needs at least one row.
            if positions.is_empty() {
                positions.push(0);
            }
            attn_meta.logit_positions = Some(positions);
            rows
        };

        // Opt-in CUDA decode graph replay: only attempted when explicitly
        // enabled on the worker (`RLLM_CUDA_GRAPHS=1` or
        // `Worker::set_cuda_graph_replay_enabled(true)`). Any ineligible batch
        // (prefill, speculative, LoRA, preemption, prefix-cache transition,
        // unsupported model/dtype/quantization, uncaptured shape) or launch
        // failure logs the exact reason and falls back cleanly to eager paged
        // forward below.
        #[cfg(feature = "candle-backend")]
        let has_beam_search_in_batch = batch.request_ids.iter().any(|rid| {
            self.worker
                .model_runner()
                .get_sampling_params(rid)
                .is_some_and(|p| p.beam_search.is_some())
        });
        #[cfg(feature = "candle-backend")]
        let all_beam_search_in_batch = !batch.request_ids.is_empty()
            && batch.request_ids.iter().all(|rid| {
                self.worker
                    .model_runner()
                    .get_sampling_params(rid)
                    .is_some_and(|p| p.beam_search.is_some())
            });

        #[cfg(feature = "candle-backend")]
        let mut batched_logits = None;

        #[cfg(feature = "candle-backend")]
        if self.worker.cuda_graph_replay_enabled() && !has_beam_search_in_batch {
            match self.worker.try_replay_cuda_graph_decode(&batch) {
                Ok(logits) => {
                    tracing::trace!(
                        batch_size = batch.num_seqs,
                        "replayed captured CUDA decode graph"
                    );
                    batched_logits = Some(logits);
                }
                Err(reason) => {
                    tracing::debug!(
                        batch_size = batch.num_seqs,
                        reason = %reason,
                        "CUDA decode graph ineligible; falling back to eager paged forward"
                    );
                }
            }
        }

        // Batched paged forward. Errors must propagate: the per-request forward
        // cannot take over because its KV tensors are empty in paged mode.
        #[cfg(feature = "candle-backend")]
        if batched_logits.is_none()
            && !all_beam_search_in_batch
            && self.worker.has_loaded_model()
            && self.worker.uses_paged_attention()
            && self.worker.gpu_kv_cache().is_some()
        {
            let device = self.worker.worker_model_device();
            if let Some(device) = device {
                let input_ids = candle_core::Tensor::new(&batch.token_ids[..], device)?
                    .to_dtype(candle_core::DType::U32)?
                    .reshape((1, batch.token_ids.len()))?;
                let positions: Vec<usize> = batch.positions.iter().map(|&p| p as usize).collect();

                let lora_meta = self
                    .worker
                    .lora_batch_meta_for_batch(&batch.request_ids, &batch.tokens_per_seq)?;
                use anyhow::Context as _;
                let logits = self
                    .worker
                    .forward_paged_batch(&input_ids, &positions, &attn_meta, Some(&lora_meta))
                    .context("paged forward failed")?;
                batched_logits = Some(logits);
            }
        }

        #[cfg(not(feature = "candle-backend"))]
        let _ = &attn_meta;

        // 4. For each request, extract logits and sample/verify.
        // Defer request state mutations until every request in the batch has
        // extracted and verified its logits so an extraction/verification error
        // never partially mutates request state.
        #[cfg(feature = "candle-backend")]
        let mut token_offset = 0usize;
        let mut per_request_outputs = Vec::with_capacity(batch.num_seqs);
        let mut pending_updates = Vec::with_capacity(batch.num_seqs);
        #[cfg(feature = "candle-backend")]
        let mut eager_kv_rollbacks: Vec<(RequestId, usize)> = Vec::new();

        let step_result: Result<()> = (|| {
            for i in 0..batch.num_seqs {
                let request_id = batch.request_ids[i];
                let n_tokens = batch.tokens_per_seq[i];
                let is_prefill = batch.is_prefill[i];
                let has_speculative =
                    !is_prefill && speculative_draft_map.contains_key(&request_id);

                // Get sampling params for this request.
                let sampling_params = self
                    .worker
                    .model_runner()
                    .get_sampling_params(&request_id)
                    .cloned()
                    .unwrap_or_default();

                // Build context token IDs for penalty application.
                let (prompt_ids, generated_ids) = self
                    .worker
                    .model_runner()
                    .get_context_token_ids(&request_id)
                    .unwrap_or_default();

                let mut context_token_ids = prompt_ids.clone();
                context_token_ids.extend_from_slice(&generated_ids);

                let num_generated = generated_ids.len() as u32;

                if let Some(beam_params) = sampling_params.beam_search.clone() {
                    // ── Deterministic beam search path ──
                    // Run full-context recompute per active hypothesis using
                    // real target-model logits, cleaning eager per-request KV
                    // between every hypothesis evaluation.
                    let is_partial_prefill = is_prefill
                        && self.worker.model_runner().num_computed(&request_id) + n_tokens
                            < self.worker.model_runner().prompt_len(&request_id);
                    if is_partial_prefill {
                        pending_updates.push(PendingStateUpdate::PartialPrefill {
                            request_id,
                            advance_by: n_tokens,
                        });
                        per_request_outputs.push(PerRequestOutput {
                            request_id,
                            token_ids: Vec::new(),
                            logprobs: Vec::new(),
                        });
                    } else {
                        #[cfg(not(feature = "candle-backend"))]
                        {
                            let _ = (
                                vocab_size,
                                &beam_params,
                                &prompt_ids,
                                &context_token_ids,
                                num_generated,
                            );
                            anyhow::bail!(
                                "beam search for request {:?} requires real model logits (candle-backend feature is disabled)",
                                request_id
                            );
                        }

                        #[cfg(feature = "candle-backend")]
                        {
                            anyhow::ensure!(
                                self.worker.has_loaded_model(),
                                "beam search for request {:?} requires real model logits, but no model is loaded",
                                request_id
                            );
                            anyhow::ensure!(
                                !prompt_ids.is_empty(),
                                "beam search for request {:?} requires a non-empty prompt",
                                request_id
                            );
                            let max_model_len = self.worker.model_config().max_model_len;
                            let available_tokens = max_model_len.saturating_sub(prompt_ids.len());
                            anyhow::ensure!(
                                available_tokens > 0,
                                "prompt length ({}) leaves no room within max_model_len ({}) for beam search request {:?}",
                                prompt_ids.len(),
                                max_model_len,
                                request_id
                            );
                            let requested_max_tokens =
                                sampling_params.max_tokens.unwrap_or(16) as usize;
                            let effective_max_tokens = requested_max_tokens.min(available_tokens);
                            anyhow::ensure!(
                                effective_max_tokens > 0,
                                "beam search requires max_tokens >= 1 for request {:?}",
                                request_id
                            );

                            let beam_config = BeamSearchConfig {
                                beam_width: beam_params.beam_width,
                                max_tokens: effective_max_tokens,
                                length_penalty: beam_params.length_penalty,
                                early_stopping: beam_params.early_stopping,
                                ignore_eos: sampling_params.ignore_eos,
                            };
                            let mut beam_search = BeamSearch::new(beam_config, prompt_ids.clone())?;
                            // Guarantee eager KV cleanup if any hypothesis or later
                            // request in this batch fails.
                            eager_kv_rollbacks.push((request_id, 0));

                            while !beam_search.is_finished() {
                                let active_beams = beam_search.active_beams().to_vec();
                                let mut logits_batch = Vec::with_capacity(active_beams.len());
                                for beam in &active_beams {
                                    // Reset eager per-request KV before each independent
                                    // hypothesis recompute so beams never leak KV state.
                                    self.worker
                                        .model_runner_mut()
                                        .truncate_kv_cache(&request_id, 0)?;

                                    let mut context =
                                        Vec::with_capacity(prompt_ids.len() + beam.token_ids.len());
                                    context.extend_from_slice(&prompt_ids);
                                    context.extend_from_slice(&beam.token_ids);
                                    anyhow::ensure!(
                                        context.len() < max_model_len,
                                        "beam hypothesis length {} reached max_model_len {} for request {:?}",
                                        context.len(),
                                        max_model_len,
                                        request_id
                                    );
                                    let positions: Vec<usize> = (0..context.len()).collect();
                                    let logits_tensor = self
                                        .worker
                                        .execute_model_step(&request_id, &context, &positions)?
                                        .ok_or_else(|| {
                                            anyhow::anyhow!(
                                                "beam search forward returned no logits for request {:?}",
                                                request_id
                                            )
                                        })?;
                                    let seq_len = logits_tensor.dim(1)?;
                                    let vocab_dim = logits_tensor.dim(2)?;
                                    anyhow::ensure!(
                                        seq_len >= context.len() && vocab_dim > 0,
                                        "beam search forward returned logits with shape [_, {seq_len}, {vocab_dim}], expected at least {} positions for request {:?}",
                                        context.len(),
                                        request_id
                                    );
                                    let last_logits = logits_tensor
                                        .narrow(1, seq_len - 1, 1)
                                        .and_then(|t| t.reshape((vocab_dim,)))
                                        .and_then(|t| t.to_dtype(candle_core::DType::F32))
                                        .and_then(|t| t.to_vec1::<f32>())
                                        .map_err(|e| {
                                            anyhow::anyhow!(
                                                "failed to extract beam search logits for request {:?}: {e}",
                                                request_id
                                            )
                                        })?;
                                    self.worker
                                        .model_runner_mut()
                                        .truncate_kv_cache(&request_id, 0)?;
                                    logits_batch.push(last_logits);
                                }
                                beam_search.advance(
                                    &logits_batch,
                                    &sampling_params,
                                    self.eos_token_id,
                                    &[],
                                )?;
                            }

                            let best =
                                beam_search.best_beams().into_iter().next().ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "beam search produced no hypotheses for request {:?}",
                                        request_id
                                    )
                                })?;
                            anyhow::ensure!(
                                !best.token_ids.is_empty(),
                                "beam search produced an empty winning hypothesis for request {:?}",
                                request_id
                            );
                            self.worker.model_runner_mut().truncate_kv_cache(&request_id, 0)?;

                            let token_ids = best.token_ids;
                            let logprobs = vec![None; token_ids.len()];
                            pending_updates.push(PendingStateUpdate::BeamCompleted {
                                request_id,
                                advance_by: n_tokens,
                                token_ids: token_ids.clone(),
                            });
                            per_request_outputs.push(PerRequestOutput {
                                request_id,
                                token_ids,
                                logprobs,
                            });
                        }
                    }
                } else if has_speculative {
                    // ── Speculative decode path ──
                    // Never synthesize zero logits for verification or sampling:
                    // if required per-position model logits cannot be extracted,
                    // return an explicit error and leave request state untouched.
                    #[cfg(not(feature = "candle-backend"))]
                    {
                        let _ = (
                            vocab_size,
                            n_tokens,
                            &sampling_params,
                            &context_token_ids,
                            num_generated,
                        );
                        anyhow::bail!(
                            "speculative decoding for request {:?} requires real model logits (candle-backend feature is disabled)",
                            request_id
                        );
                    }

                    #[cfg(feature = "candle-backend")]
                    {
                        let drafts = speculative_draft_map.get(&request_id).ok_or_else(|| {
                            anyhow::anyhow!(
                                "missing speculative drafts for request {:?}",
                                request_id
                            )
                        })?;
                        anyhow::ensure!(
                            n_tokens == drafts.len() + 1,
                            "speculative batch token count mismatch for request {:?}: batch has {}, expected {}",
                            request_id,
                            n_tokens,
                            drafts.len() + 1
                        );

                        let start_computed = self.worker.model_runner().num_computed(&request_id);
                        let mut per_pos_logits: Vec<Vec<f32>> = Vec::with_capacity(n_tokens);
                        let mut eager_kv_base: Option<usize> = None;

                        if let Some(ref all_logits) = batched_logits {
                            let first_row = logit_rows[i];
                            let total_logit_positions = all_logits.dim(1)?;
                            anyhow::ensure!(
                                first_row + n_tokens <= total_logit_positions,
                                "batched logits have {} positions, cannot extract {}..{} for speculative request {:?}",
                                total_logit_positions,
                                first_row,
                                first_row + n_tokens,
                                request_id
                            );
                            let vocab_dim = all_logits.dim(2)?;
                            anyhow::ensure!(
                                vocab_dim > 0,
                                "batched logits have empty vocab dimension for speculative request {:?}",
                                request_id
                            );
                            for j in 0..n_tokens {
                                let pos_idx = first_row + j;
                                let l = all_logits
                                    .narrow(1, pos_idx, 1)
                                    .and_then(|t| t.reshape((vocab_dim,)))
                                    .and_then(|t| t.to_dtype(candle_core::DType::F32))
                                    .and_then(|t| t.to_vec1::<f32>())
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "failed to extract speculative logits at batch offset {pos_idx} for request {:?}: {e}",
                                            request_id
                                        )
                                    })?;
                                per_pos_logits.push(l);
                            }
                        } else if self.worker.has_loaded_model() {
                            let tokens_to_run = batch
                                .token_ids
                                .get(token_offset..token_offset + n_tokens)
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "speculative token slice {}..{} out of bounds for request {:?}",
                                        token_offset,
                                        token_offset + n_tokens,
                                        request_id
                                    )
                                })?
                                .to_vec();
                            let pos_usize: Vec<usize> =
                                (0..tokens_to_run.len()).map(|j| start_computed + j).collect();

                            let logits_tensor = self
                                .worker
                                .execute_model_step(&request_id, &tokens_to_run, &pos_usize)?
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                        "speculative forward returned no logits for request {:?}",
                                        request_id
                                    )
                                })?;
                            eager_kv_rollbacks.push((request_id, start_computed));
                            eager_kv_base = Some(start_computed);

                            let seq_len = logits_tensor.dim(1)?;
                            let vocab_dim = logits_tensor.dim(2)?;
                            anyhow::ensure!(
                                seq_len >= n_tokens && vocab_dim > 0,
                                "speculative forward returned logits with shape [_, {seq_len}, {vocab_dim}], expected at least {n_tokens} positions for request {:?}",
                                request_id
                            );
                            for j in 0..n_tokens {
                                let l = logits_tensor
                                    .narrow(1, j, 1)
                                    .and_then(|t| t.reshape((vocab_dim,)))
                                    .and_then(|t| t.to_dtype(candle_core::DType::F32))
                                    .and_then(|t| t.to_vec1::<f32>())
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "failed to extract speculative logits at position {j} for request {:?}: {e}",
                                            request_id
                                        )
                                    })?;
                                per_pos_logits.push(l);
                            }
                        } else {
                            anyhow::bail!(
                                "speculative decoding for request {:?} requires real model logits, but no model is loaded",
                                request_id
                            );
                        }

                        let verification = verify_speculative_drafts(
                            &mut self.sampler,
                            &per_pos_logits,
                            drafts,
                            &sampling_params,
                            &context_token_ids,
                            num_generated,
                            self.eos_token_id,
                        )?;

                        let eager_kv_valid_len =
                            eager_kv_base.map(|base| base + verification.valid_positions);

                        pending_updates.push(PendingStateUpdate::SpeculativeVerified {
                            request_id,
                            accepted_tokens: verification.accepted_tokens.clone(),
                            valid_positions: verification.valid_positions,
                            eager_kv_valid_len,
                        });
                        per_request_outputs.push(PerRequestOutput {
                            request_id,
                            token_ids: verification.accepted_tokens,
                            logprobs: verification.accepted_logprobs,
                        });
                    }
                } else {
                    // ── Normal (non-speculative) path ──
                    // A prefill chunk that does not complete the prompt (chunked
                    // prefill) only fills the KV cache; no token is sampled, so the
                    // grammar and generated history must not advance.
                    let is_partial_prefill = is_prefill
                        && self.worker.model_runner().num_computed(&request_id) + n_tokens
                            < self.worker.model_runner().prompt_len(&request_id);
                    let sampled = {
                        #[cfg(feature = "candle-backend")]
                        let mut logits_vec = None;
                        #[cfg(not(feature = "candle-backend"))]
                        let logits_vec = None;

                        #[cfg(feature = "candle-backend")]
                        {
                            if let Some(ref all_logits) = batched_logits {
                                if !is_partial_prefill {
                                    let row = all_logits
                                        .narrow(1, logit_rows[i], 1)?
                                        .reshape((all_logits.dim(2)?,))?
                                        .to_dtype(candle_core::DType::F32)?
                                        .to_vec1::<f32>()?;
                                    logits_vec = Some(row);
                                }
                            } else if self.worker.has_loaded_model() {
                                let start = self.worker.model_runner().num_computed(&request_id);
                                let tokens_to_run = if is_prefill {
                                    let end = start + n_tokens;
                                    let prompt_ids = self
                                        .worker
                                        .model_runner()
                                        .get_context_token_ids(&request_id)
                                        .map(|(p, _)| p)
                                        .unwrap_or_default();
                                    prompt_ids[start..end].to_vec()
                                } else {
                                    let last_token = self
                                        .worker
                                        .model_runner()
                                        .get_context_token_ids(&request_id)
                                        .and_then(|(_, g)| g.last().copied())
                                        .unwrap_or_else(|| {
                                            self.worker
                                                .model_runner()
                                                .get_context_token_ids(&request_id)
                                                .and_then(|(p, _)| p.last().copied())
                                                .unwrap_or(0)
                                        });
                                    vec![last_token]
                                };

                                let pos_usize: Vec<usize> =
                                    (0..tokens_to_run.len()).map(|j| start + j).collect();

                                let logits = self.worker.execute_model_step(
                                    &request_id,
                                    &tokens_to_run,
                                    &pos_usize,
                                )?;
                                if let Some(logits) = logits {
                                    eager_kv_rollbacks.push((request_id, start));
                                    let seq_len = logits.dim(1)?;
                                    let vocab_dim = logits.dim(2)?;
                                    let last_logits = logits
                                        .narrow(1, seq_len - 1, 1)?
                                        .reshape((vocab_dim,))?
                                        .to_dtype(candle_core::DType::F32)?
                                        .to_vec1::<f32>()?;
                                    logits_vec = Some(last_logits);
                                }
                            }
                        }

                        if is_partial_prefill {
                            None
                        } else {
                            let logits = match logits_vec {
                                Some(l) => l,
                                None => vec![0.0f32; vocab_size],
                            };

                            #[cfg(feature = "structured")]
                            let mut logits = logits;
                            #[cfg(feature = "structured")]
                            if let Some(manager) = &mut self.structured_outputs {
                                manager.mask_logits(&request_id, &mut logits)?;
                            }

                            let sampling_input = SamplingInput {
                                logits,
                                params: sampling_params.clone(),
                                context_token_ids,
                                num_generated,
                                eos_token_id: self.eos_token_id,
                                bad_word_token_ids: vec![],
                            };
                            let output = self.sampler.sample(&sampling_input);
                            Some((output.token_id, output.logprob))
                        }
                    };

                    match sampled {
                        None => {
                            pending_updates.push(PendingStateUpdate::PartialPrefill {
                                request_id,
                                advance_by: n_tokens,
                            });
                            per_request_outputs.push(PerRequestOutput {
                                request_id,
                                token_ids: Vec::new(),
                                logprobs: Vec::new(),
                            });
                        }
                        Some((token_id, logprob)) => {
                            if is_prefill {
                                pending_updates.push(PendingStateUpdate::PrefillSampled {
                                    request_id,
                                    advance_by: n_tokens,
                                    token_id,
                                });
                            } else {
                                pending_updates.push(PendingStateUpdate::DecodeSampled {
                                    request_id,
                                    token_id,
                                });
                            }
                            per_request_outputs.push(PerRequestOutput {
                                request_id,
                                token_ids: vec![token_id],
                                logprobs: vec![logprob],
                            });
                        }
                    }
                }

                #[cfg(feature = "candle-backend")]
                {
                    token_offset += n_tokens;
                }
            }
            Ok(())
        })();

        #[cfg(feature = "candle-backend")]
        if step_result.is_err() {
            for (rid, orig_len) in eager_kv_rollbacks {
                let _ = self.worker.model_runner_mut().truncate_kv_cache(&rid, orig_len);
            }
        }
        step_result?;

        // Commit all request state updates atomically after the batch succeeds.
        for update in pending_updates {
            match update {
                PendingStateUpdate::PartialPrefill { request_id, advance_by } => {
                    self.worker.model_runner_mut().advance_computed(&request_id, advance_by)?;
                }
                PendingStateUpdate::PrefillSampled { request_id, advance_by, token_id } => {
                    let runner = self.worker.model_runner_mut();
                    runner.advance_computed(&request_id, advance_by)?;
                    runner.store_generated_token(&request_id, token_id)?;
                    #[cfg(feature = "structured")]
                    if let Some(manager) = &mut self.structured_outputs {
                        manager.accept_token(&request_id, token_id)?;
                    }
                }
                PendingStateUpdate::DecodeSampled { request_id, token_id } => {
                    let runner = self.worker.model_runner_mut();
                    runner.store_generated_token(&request_id, token_id)?;
                    runner.advance_computed(&request_id, 1)?;
                    #[cfg(feature = "structured")]
                    if let Some(manager) = &mut self.structured_outputs {
                        manager.accept_token(&request_id, token_id)?;
                    }
                }
                #[cfg(feature = "candle-backend")]
                PendingStateUpdate::SpeculativeVerified {
                    request_id,
                    accepted_tokens,
                    valid_positions,
                    eager_kv_valid_len,
                } => {
                    if let Some(valid_len) = eager_kv_valid_len {
                        self.worker.model_runner_mut().truncate_kv_cache(&request_id, valid_len)?;
                    }
                    let runner = self.worker.model_runner_mut();
                    for &token in &accepted_tokens {
                        runner.store_generated_token(&request_id, token)?;
                    }
                    runner.advance_computed(&request_id, valid_positions)?;
                }
                #[cfg(feature = "candle-backend")]
                PendingStateUpdate::BeamCompleted { request_id, advance_by, token_ids } => {
                    self.worker.model_runner_mut().truncate_kv_cache(&request_id, 0)?;
                    let runner = self.worker.model_runner_mut();
                    runner.advance_computed(&request_id, advance_by)?;
                    for &token in &token_ids {
                        runner.store_generated_token(&request_id, token)?;
                    }
                }
            }
        }

        // 5. Async output copy.
        let all_token_ids: Vec<u32> =
            per_request_outputs.iter().flat_map(|o| o.token_ids.iter().copied()).collect();
        let copied_ids = self.worker.model_runner_mut().async_output_copy(&all_token_ids)?;
        self.worker.model_runner_mut().cache_execute_model_state(copied_ids);

        rllm_metrics::histogram!("rllm_model_forward_duration_seconds")
            .record(start.elapsed().as_secs_f64());

        Ok(ExecutorOutput { per_request_outputs })
    }

    fn add_request(
        &mut self,
        request_id: RequestId,
        prompt_token_ids: Vec<u32>,
        sampling_params: SamplingParams,
        lora_adapter_id: Option<String>,
    ) -> Result<()> {
        sampling_params.validate()?;
        if sampling_params.beam_search.is_some() {
            anyhow::ensure!(
                !prompt_token_ids.is_empty(),
                "beam search requires a non-empty prompt"
            );
            let max_model_len = self.worker.model_config().max_model_len;
            anyhow::ensure!(
                prompt_token_ids.len() < max_model_len,
                "prompt length ({}) leaves no room within max_model_len ({}) for beam search",
                prompt_token_ids.len(),
                max_model_len
            );
        }
        #[cfg(feature = "structured")]
        if let Some(params) = sampling_params.structured_outputs.as_ref() {
            let manager = self.structured_outputs.as_mut().ok_or_else(|| {
                anyhow::anyhow!("structured outputs are not configured for this executor")
            })?;
            manager.register(request_id, params)?;
        }
        #[cfg(not(feature = "structured"))]
        if sampling_params.structured_outputs.is_some() {
            anyhow::bail!("structured output support requires the structured-outputs feature");
        }
        if let Some(adapter_id) = lora_adapter_id {
            self.worker.set_request_lora_adapter(request_id, adapter_id)?;
        }
        self.worker.model_runner_mut().add_request(request_id, prompt_token_ids.clone());
        self.worker.model_runner_mut().set_sampling_params(request_id, sampling_params);
        Ok(())
    }

    fn abort_request(&mut self, request_id: &RequestId) {
        #[cfg(feature = "structured")]
        if let Some(manager) = &mut self.structured_outputs {
            manager.remove(request_id);
        }
        self.worker.clear_request_lora_adapter(request_id);
        self.worker.model_runner_mut().remove_request(request_id);
    }

    fn shutdown(&mut self) {
        tracing::info!(worker_id = self.worker.id, "Executor shutting down");
    }

    fn load_lora_adapter(&mut self, adapter_id: &str, dir: &std::path::Path) -> Result<()> {
        self.worker.load_lora_adapter(adapter_id, dir)
    }

    fn unload_lora_adapter(&mut self, adapter_id: &str) -> bool {
        self.worker.unload_lora_adapter(adapter_id)
    }

    fn loaded_lora_adapter_ids(&self) -> Vec<String> {
        self.worker.loaded_lora_adapter_ids()
    }

    fn lora_cache_namespace(&self, adapter_id: &str) -> Option<String> {
        self.worker.lora_cache_namespace(adapter_id)
    }
}

#[cfg(test)]
mod tests {
    use rllm_core::{
        config::ModelConfig, dtype::DType, ids::BlockId, request::SpeculativeDecodingConfig,
    };
    use rllm_tensor::Device;

    use super::*;

    fn test_model_config() -> ModelConfig {
        ModelConfig {
            model_id: "test-model".to_string(),
            architecture: "LlamaForCausalLM".to_string(),
            vocab_size: 32,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_attention_heads: 2,
            num_kv_heads: 2,
            head_dim: 32,
            max_model_len: 128,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: DType::F32,
            quantization: None,
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        }
    }

    #[cfg(feature = "candle-backend")]
    #[test]
    fn greedy_context_is_independent_of_chunking_batching_and_eviction() -> Result<()> {
        use candle_core::{Device as CandleDevice, Tensor};
        use rllm_core::{
            config::{CacheConfig, SchedulerConfig},
            request::InferenceRequest,
        };
        use rllm_model::{ModelRunner, llama::LlamaForCausalLM, loader::WeightMap};
        use rllm_scheduler::Scheduler;

        // CPU uses real per-request Candle KV tensors, not shared GPU attention.
        // This catches scheduling/bookkeeping bugs only, not GPU numeric drift.
        let cfg = test_model_config();
        let device = CandleDevice::Cpu;
        let mut weights = HashMap::new();
        let mut seed = 0x12345678u32;
        let mut matrix = |rows: usize, cols: usize| -> Result<Tensor> {
            let values: Vec<f32> = (0..rows * cols)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed as f32 / u32::MAX as f32 - 0.5) * 0.3
                })
                .collect();
            Ok(Tensor::from_vec(values, (rows, cols), &device)?)
        };
        weights.insert("model.embed_tokens.weight".into(), matrix(32, 64)?);
        weights.insert("lm_head.weight".into(), matrix(32, 64)?);
        weights.insert(
            "model.norm.weight".into(),
            Tensor::ones(64, candle_core::DType::F32, &device)?,
        );
        for layer in 0..2 {
            let prefix = format!("model.layers.{layer}");
            for (name, rows, cols) in [
                ("self_attn.q_proj", 64, 64),
                ("self_attn.k_proj", 64, 64),
                ("self_attn.v_proj", 64, 64),
                ("self_attn.o_proj", 64, 64),
                ("mlp.gate_proj", 128, 64),
                ("mlp.up_proj", 128, 64),
                ("mlp.down_proj", 64, 128),
            ] {
                weights.insert(format!("{prefix}.{name}.weight"), matrix(rows, cols)?);
            }
            for name in ["input_layernorm", "post_attention_layernorm"] {
                weights.insert(
                    format!("{prefix}.{name}.weight"),
                    Tensor::ones(64, candle_core::DType::F32, &device)?,
                );
            }
        }
        let weights = WeightMap {
            weights,
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: device.clone(),
        };
        // Verify the fixture really uses context and populates attention KV.
        {
            use rllm_model::Model;
            let model = LlamaForCausalLM::from_weights(cfg.clone(), weights.clone())?;
            let mut kv = vec![None; 2];
            let a = model.forward(
                &Tensor::new(&[[1u32, 2, 3]], &device)?,
                &[0, 1, 2],
                &mut kv,
                None,
            )?;
            assert!(kv.iter().all(Option::is_some));
            let mut other_kv = vec![None; 2];
            let b = model.forward(
                &Tensor::new(&[[4u32, 2, 3]], &device)?,
                &[0, 1, 2],
                &mut other_kv,
                None,
            )?;
            assert_ne!(
                a.narrow(1, 2, 1)?.flatten_all()?.to_vec1::<f32>()?,
                b.narrow(1, 2, 1)?.flatten_all()?.to_vec1::<f32>()?
            );
        }
        let prompts: Vec<Vec<u32>> = [3, 11, 19, 7]
            .into_iter()
            .enumerate()
            .map(|(i, n)| (0..n).map(|p| 1 + ((p * 7 + i * 3) % 30) as u32).collect())
            .collect();
        let run =
            |prompts: &[Vec<u32>], budget, blocks| -> Result<(Vec<Vec<u32>>, bool, bool, usize)> {
                let model = LlamaForCausalLM::from_weights(cfg.clone(), weights.clone())?;
                let mut worker = Worker::new(0, cfg.clone(), Device::Cpu, 4);
                worker.set_candle_model(ModelRunner::from_model(Box::new(model), device.clone()));
                let mut executor = UniProcExecutor::new(worker);
                executor.set_eos_token_id(32);
                let mut scheduler = Scheduler::new(
                    SchedulerConfig {
                        max_num_seqs: 4,
                        max_num_batched_tokens: budget,
                        max_num_scheduled_tokens: budget,
                        long_prefill_token_threshold: budget,
                        enable_chunked_prefill: true,
                        scheduling_policy: rllm_core::config::SchedulingPolicy::FCFS,
                        stream_interval: 1,
                        async_scheduling: false,
                    },
                    &CacheConfig {
                        block_size: 4,
                        enable_prefix_caching: false,
                        hash_block_size: 4,
                        gpu_memory_utilization: 0.9,
                        cpu_swap_bytes: 0,
                        cache_dtype: DType::F16,
                        num_gpu_blocks: blocks,
                        prefix_hash_algorithm: rllm_core::config::PrefixHashAlgorithm::Sha256Cbor,
                        sliding_window: None,
                    },
                    blocks,
                    128,
                );
                let ids: Vec<_> = prompts.iter().map(|_| RequestId::new()).collect();
                let mut generated = vec![Vec::new(); prompts.len()];
                for (&id, prompt) in ids.iter().zip(prompts) {
                    let params = SamplingParams {
                        temperature: 0.0,
                        max_tokens: Some(12),
                        ..SamplingParams::default()
                    };
                    executor.add_request(id, prompt.clone(), params.clone(), None)?;
                    scheduler.add_request(InferenceRequest {
                        request_id: id,
                        prompt: None,
                        token_ids: Some(prompt.clone()),
                        messages: None,
                        sampling_params: params,
                        arrival_time: std::time::Instant::now(),
                        priority: 0,
                        stream: false,
                        cache_salt: None,
                        lora_adapter_id: None,
                    });
                }
                let (mut split, mut mixed, mut evictions) = (false, false, 0);
                for _ in 0..1000 {
                    if !scheduler.has_work() {
                        break;
                    }
                    let scheduled = scheduler.step();
                    split |= !scheduled.continuing_prefill.is_empty();
                    mixed |=
                        scheduled.stats.prefill_tokens > 0 && scheduled.stats.decode_tokens > 0;
                    for id in &scheduled.preempted {
                        let index = ids.iter().position(|i| i == id).unwrap();
                        // Count only evictions that must recompute generated tokens.
                        evictions += usize::from(!generated[index].is_empty());
                        scheduler.append_recompute_tokens(*id, &generated[index]);
                    }
                    let output = executor.execute_model(&scheduled)?;
                    for row in output.per_request_outputs {
                        let index = ids.iter().position(|i| *i == row.request_id).unwrap();
                        generated[index].extend(row.token_ids);
                        if generated[index].len() >= 12 {
                            scheduler.abort_request(row.request_id);
                            executor.abort_request(&row.request_id);
                        }
                    }
                }
                assert!(
                    generated.iter().all(|v| v.len() == 12),
                    "requests did not complete: {generated:?}"
                );
                Ok((generated, split, mixed, evictions))
            };
        let expected = prompts
            .iter()
            .map(|p| run(std::slice::from_ref(p), 128, 64).map(|mut v| v.0.remove(0)))
            .collect::<Result<Vec<_>>>()?;
        for (index, tokens) in expected.iter().enumerate() {
            assert!(!expected[..index].contains(tokens), "prompts must give distinct outputs");
        }
        let mut total_evictions = 0;
        for blocks in [9, 10, 12, 14] {
            for budget in [5, 16] {
                let (actual, split, mixed, evictions) = run(&prompts, budget, blocks)?;
                println!("blocks={blocks} budget={budget} evictions={evictions}");
                assert!(split, "no split prefill exercised");
                assert!(mixed, "no mixed prefill/decode step exercised");
                assert_eq!(actual, expected, "blocks={blocks} budget={budget}");
                total_evictions += evictions;
            }
        }
        assert!(total_evictions > 0, "no partly generated request was evicted");
        Ok(())
    }

    #[test]
    fn speculative_path_errors_without_mutating_state_when_logits_unavailable() {
        let worker = Worker::new(0, test_model_config(), Device::Cpu, 4);
        let mut executor = UniProcExecutor::new(worker);
        let rid = RequestId::new();

        // Bias token 0 so dummy prefill deterministically emits token 0, making
        // context end with [1, 2, 0] and triggering an N-gram proposal of [5, 6].
        let params = SamplingParams {
            temperature: 0.0,
            logit_bias: HashMap::from([(0, 10.0)]),
            speculative_decoding: Some(SpeculativeDecodingConfig {
                enabled: true,
                proposer: "ngram".to_string(),
                num_speculative_tokens: 2,
                min_ngram: 2,
                max_ngram: 3,
            }),
            ..SamplingParams::default()
        };
        executor.add_request(rid, vec![1, 2, 0, 5, 6, 1, 2], params, None).unwrap();

        // Step 1: prefill (non-speculative) generates token 0 -> context ends with [1, 2, 0].
        let mut prefill = SchedulerOutput::empty();
        prefill.scheduled_new.push(rid);
        prefill.num_scheduled_tokens.insert(rid, 7);
        prefill.block_tables.insert(rid, vec![BlockId(0), BlockId(1)]);
        let prefill_out = executor.execute_model(&prefill).unwrap();
        assert_eq!(prefill_out.per_request_outputs.len(), 1);
        assert_eq!(prefill_out.per_request_outputs[0].token_ids, vec![0]);

        let computed_before = executor.worker().model_runner().num_computed(&rid);
        let (_, generated_before) =
            executor.worker().model_runner().get_context_token_ids(&rid).unwrap();
        assert_eq!(computed_before, 7);
        assert_eq!(generated_before, vec![0]);

        // Step 2: decode proposes N-gram drafts [5, 6], enters speculative path,
        // and must fail explicitly because no model is loaded to produce real logits.
        let mut decode = SchedulerOutput::empty();
        decode.scheduled_running.push(rid);
        decode.num_scheduled_tokens.insert(rid, 3);
        decode.block_tables.insert(rid, vec![BlockId(0), BlockId(1), BlockId(2)]);
        let err = executor.execute_model(&decode).unwrap_err();
        assert!(
            err.to_string().contains("real model logits"),
            "unexpected speculative error: {err}"
        );

        // Request state must remain completely unmutated on error.
        assert_eq!(executor.worker().model_runner().num_computed(&rid), computed_before);
        let (_, generated_after) =
            executor.worker().model_runner().get_context_token_ids(&rid).unwrap();
        assert_eq!(generated_after, generated_before);
        assert!(!executor.worker().model_runner().has_speculative_drafts(&rid));
    }

    #[test]
    fn unsupported_stochastic_sampling_falls_back_to_non_speculative_decode() {
        let worker = Worker::new(0, test_model_config(), Device::Cpu, 4);
        let mut executor = UniProcExecutor::new(worker);
        let rid = RequestId::new();

        // Stochastic sampling (temperature > 0, top_k = -1) is unsupported by
        // greedy speculative verification and must fall back cleanly to 1-token decode.
        let params = SamplingParams {
            temperature: 0.8,
            top_k: -1,
            speculative_decoding: Some(SpeculativeDecodingConfig {
                enabled: true,
                proposer: "ngram".to_string(),
                num_speculative_tokens: 2,
                min_ngram: 2,
                max_ngram: 3,
            }),
            ..SamplingParams::default()
        };
        executor.add_request(rid, vec![1, 2, 3, 1, 2], params, None).unwrap();

        let mut prefill = SchedulerOutput::empty();
        prefill.scheduled_new.push(rid);
        prefill.num_scheduled_tokens.insert(rid, 5);
        prefill.block_tables.insert(rid, vec![BlockId(0), BlockId(1)]);
        executor.execute_model(&prefill).unwrap();

        let mut decode = SchedulerOutput::empty();
        decode.scheduled_running.push(rid);
        decode.num_scheduled_tokens.insert(rid, 1);
        decode.block_tables.insert(rid, vec![BlockId(0), BlockId(1)]);
        let decode_out = executor.execute_model(&decode).unwrap();

        assert_eq!(decode_out.per_request_outputs.len(), 1);
        assert_eq!(decode_out.per_request_outputs[0].token_ids.len(), 1);
        assert_eq!(executor.worker().model_runner().num_computed(&rid), 6);
        assert!(!executor.worker().model_runner().has_speculative_drafts(&rid));
    }

    #[test]
    fn beam_search_errors_without_mutating_state_when_no_model_loaded() {
        let worker = Worker::new(0, test_model_config(), Device::Cpu, 4);
        let mut executor = UniProcExecutor::new(worker);
        let rid = RequestId::new();

        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: Some(3),
            beam_search: Some(rllm_core::request::BeamSearchParams {
                beam_width: 2,
                length_penalty: 1.0,
                early_stopping: false,
            }),
            ..SamplingParams::default()
        };
        executor.add_request(rid, vec![1, 2], params, None).unwrap();

        let mut prefill = SchedulerOutput::empty();
        prefill.scheduled_new.push(rid);
        prefill.num_scheduled_tokens.insert(rid, 2);
        prefill.block_tables.insert(rid, vec![BlockId(0)]);

        let err = executor.execute_model(&prefill).unwrap_err();
        assert!(
            err.to_string().contains("real model logits"),
            "unexpected beam search error: {err}"
        );
        assert_eq!(executor.worker().model_runner().num_computed(&rid), 0);
        let (_, generated) = executor.worker().model_runner().get_context_token_ids(&rid).unwrap();
        assert!(generated.is_empty());
    }

    #[cfg(feature = "candle-backend")]
    mod beam_runtime_tests {
        use std::sync::{Arc, Mutex};

        use candle_core::{Device as CandleDevice, Tensor};
        use rllm_core::request::BeamSearchParams;
        use rllm_model::{CausalLM, Model, ModelRunner as CandleModelRunner};

        use super::*;

        type LogitFn = Arc<dyn Fn(&[u32]) -> Result<Vec<f32>> + Send + Sync>;

        struct ControlledLogitsModel {
            config: ModelConfig,
            logit_fn: LogitFn,
            require_clean_kv: bool,
            observed_sequences: Arc<Mutex<Vec<Vec<u32>>>>,
        }

        impl Model for ControlledLogitsModel {
            fn config(&self) -> &ModelConfig {
                &self.config
            }

            fn forward(
                &self,
                input_ids: &Tensor,
                positions: &[usize],
                kv_cache: &mut [Option<(Tensor, Tensor)>],
                _lora: Option<&rllm_model::lora::LoraBatchMeta>,
            ) -> Result<Tensor> {
                let seq_len = input_ids.dim(1)?;
                anyhow::ensure!(positions.len() == seq_len, "positions length mismatch");
                let tokens = input_ids.reshape((seq_len,))?.to_vec1::<u32>()?;
                if self.require_clean_kv {
                    anyhow::ensure!(
                        kv_cache.iter().all(Option::is_none),
                        "expected clean eager KV cache before beam hypothesis evaluation"
                    );
                }
                self.observed_sequences.lock().unwrap().push(tokens.clone());

                // Populate eager KV cache so tests prove cleanup happens between hypotheses and after completion/error.
                for layer_kv in kv_cache.iter_mut() {
                    let k = Tensor::zeros(
                        (1, 1, seq_len, 1),
                        candle_core::DType::F32,
                        &CandleDevice::Cpu,
                    )?;
                    let v = Tensor::zeros(
                        (1, 1, seq_len, 1),
                        candle_core::DType::F32,
                        &CandleDevice::Cpu,
                    )?;
                    *layer_kv = Some((k, v));
                }

                let last_logits = (self.logit_fn)(&tokens)?;
                let vocab = self.config.vocab_size;
                anyhow::ensure!(last_logits.len() == vocab, "logit length mismatch");
                let mut flat = vec![0.0f32; seq_len * vocab];
                flat[(seq_len - 1) * vocab..seq_len * vocab].copy_from_slice(&last_logits);
                Ok(Tensor::from_vec(flat, (1, seq_len, vocab), &CandleDevice::Cpu)?)
            }
        }

        impl CausalLM for ControlledLogitsModel {
            fn generate(&self, prompt: &[u32], _max_tokens: usize) -> Result<Vec<u32>> {
                Ok(prompt.to_vec())
            }
        }

        fn executor_with_controlled_model(
            max_model_len: usize,
            eos_token_id: u32,
            require_clean_kv: bool,
            logit_fn: impl Fn(&[u32]) -> Result<Vec<f32>> + Send + Sync + 'static,
        ) -> (UniProcExecutor, Arc<Mutex<Vec<Vec<u32>>>>) {
            let mut config = test_model_config();
            config.max_model_len = max_model_len;
            let observed = Arc::new(Mutex::new(Vec::new()));
            let model = ControlledLogitsModel {
                config: config.clone(),
                logit_fn: Arc::new(logit_fn),
                require_clean_kv,
                observed_sequences: observed.clone(),
            };
            let runner = CandleModelRunner::from_model(Box::new(model), CandleDevice::Cpu);
            let mut worker = Worker::new(0, config, Device::Cpu, 4);
            worker.set_candle_model(runner);
            let mut executor = UniProcExecutor::new(worker);
            executor.set_eos_token_id(eos_token_id);
            (executor, observed)
        }

        #[test]
        fn beam_search_selects_higher_scoring_branch_and_cleans_kv_between_hypotheses() {
            // From [1, 2]: token 3 (2.2) beats token 4 (2.0), so greedy picks 3.
            // From [1, 2, 3]: token 5 has weak score (0.1).
            // From [1, 2, 4]: token 6 has strong score (10.0), so beam search (width=2)
            // must select branch [4, 6] instead of greedy [3, 5].
            let (mut executor, observed) = executor_with_controlled_model(16, 0, true, |seq| {
                let mut logits = vec![-10.0f32; 32];
                match seq {
                    [1, 2] => {
                        logits[3] = 2.2;
                        logits[4] = 2.0;
                    }
                    [1, 2, 3] => {
                        logits[5] = 0.1;
                        logits[7] = 0.0;
                    }
                    [1, 2, 4] => {
                        logits[6] = 10.0;
                        logits[8] = -5.0;
                    }
                    _ => {
                        logits[0] = 5.0;
                    }
                }
                Ok(logits)
            });

            let rid = RequestId::new();
            let params = SamplingParams {
                temperature: 0.0,
                max_tokens: Some(2),
                beam_search: Some(BeamSearchParams {
                    beam_width: 2,
                    length_penalty: 1.0,
                    early_stopping: false,
                }),
                ..SamplingParams::default()
            };
            executor.add_request(rid, vec![1, 2], params, None).unwrap();

            let mut sched = SchedulerOutput::empty();
            sched.scheduled_new.push(rid);
            sched.num_scheduled_tokens.insert(rid, 2);
            sched.block_tables.insert(rid, vec![BlockId(0)]);

            let out = executor.execute_model(&sched).unwrap();
            assert_eq!(out.per_request_outputs.len(), 1);
            assert_eq!(out.per_request_outputs[0].request_id, rid);
            assert_eq!(out.per_request_outputs[0].token_ids, vec![4, 6]);

            // Both hypotheses [1, 2, 3] and [1, 2, 4] were evaluated independently.
            let seen = observed.lock().unwrap().clone();
            assert!(seen.contains(&vec![1, 2]));
            assert!(seen.contains(&vec![1, 2, 3]));
            assert!(seen.contains(&vec![1, 2, 4]));

            // No stale eager KV cache may remain after completion.
            let kv = executor.worker_mut().model_runner_mut().get_kv_cache_mut(&rid).unwrap();
            assert!(kv.iter().all(Option::is_none));
        }

        #[test]
        fn beam_search_honors_eos_context_limit_and_next_request_safety() {
            let (mut executor, _) = executor_with_controlled_model(5, 0, false, |seq| {
                let mut logits = vec![-10.0f32; 32];
                match seq {
                    // Request 1 (beam EOS): [1, 2] -> 3 -> 0 (EOS)
                    [1, 2] => {
                        logits[3] = 5.0;
                        logits[4] = 1.0;
                    }
                    [1, 2, 3] => {
                        logits[0] = 8.0;
                        logits[5] = 0.0;
                    }
                    [1, 2, 4] => {
                        logits[0] = 7.0;
                        logits[5] = 0.0;
                    }
                    // Request 2 (beam context cap: max_model_len=5, prompt len=3 -> max 2 tokens)
                    [9, 10, 11] => {
                        logits[12] = 6.0;
                        logits[13] = 2.0;
                    }
                    [9, 10, 11, 12] => {
                        logits[14] = 6.0;
                        logits[15] = 1.0;
                    }
                    [9, 10, 11, 13] => {
                        logits[15] = 2.0;
                    }
                    // Request 3 (normal request in same/next step): [7, 8] -> 20
                    [7, 8] => {
                        logits[20] = 9.0;
                    }
                    _ => {
                        logits[0] = 1.0;
                    }
                }
                Ok(logits)
            });

            // 1. Beam search finishing on EOS.
            let rid_eos = RequestId::new();
            let eos_params = SamplingParams {
                temperature: 0.0,
                max_tokens: Some(4),
                beam_search: Some(BeamSearchParams {
                    beam_width: 2,
                    length_penalty: 1.0,
                    early_stopping: true,
                }),
                ..SamplingParams::default()
            };
            executor.add_request(rid_eos, vec![1, 2], eos_params, None).unwrap();
            let mut s1 = SchedulerOutput::empty();
            s1.scheduled_new.push(rid_eos);
            s1.num_scheduled_tokens.insert(rid_eos, 2);
            s1.block_tables.insert(rid_eos, vec![BlockId(0)]);
            let out1 = executor.execute_model(&s1).unwrap();
            assert_eq!(out1.per_request_outputs[0].token_ids, vec![3, 0]);
            executor.abort_request(&rid_eos);

            // 2. Mixed batch: beam search capped by max_model_len=5 + normal request.
            let rid_cap = RequestId::new();
            let cap_params = SamplingParams {
                temperature: 0.0,
                max_tokens: Some(10),
                beam_search: Some(BeamSearchParams {
                    beam_width: 2,
                    length_penalty: 1.0,
                    early_stopping: false,
                }),
                ..SamplingParams::default()
            };
            let rid_norm = RequestId::new();
            let norm_params = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
            executor.add_request(rid_cap, vec![9, 10, 11], cap_params, None).unwrap();
            executor.add_request(rid_norm, vec![7, 8], norm_params, None).unwrap();

            let mut s2 = SchedulerOutput::empty();
            s2.scheduled_new.push(rid_cap);
            s2.scheduled_new.push(rid_norm);
            s2.num_scheduled_tokens.insert(rid_cap, 3);
            s2.num_scheduled_tokens.insert(rid_norm, 2);
            s2.block_tables.insert(rid_cap, vec![BlockId(0)]);
            s2.block_tables.insert(rid_norm, vec![BlockId(1)]);

            let out2 = executor.execute_model(&s2).unwrap();
            assert_eq!(out2.per_request_outputs.len(), 2);
            assert_eq!(out2.per_request_outputs[0].request_id, rid_cap);
            assert_eq!(out2.per_request_outputs[0].token_ids, vec![12, 14]);
            assert_eq!(out2.per_request_outputs[1].request_id, rid_norm);
            assert_eq!(out2.per_request_outputs[1].token_ids, vec![20]);

            // Beam request has clean KV cache; normal request kept its own KV state.
            let cap_kv =
                executor.worker_mut().model_runner_mut().get_kv_cache_mut(&rid_cap).unwrap();
            assert!(cap_kv.iter().all(Option::is_none));
            let norm_kv =
                executor.worker_mut().model_runner_mut().get_kv_cache_mut(&rid_norm).unwrap();
            assert!(norm_kv.iter().all(Option::is_some));
        }

        #[test]
        fn beam_search_propagates_forward_error_and_cleans_kv_cache() {
            let (mut executor, _) = executor_with_controlled_model(16, 0, true, |seq| {
                if seq.len() >= 3 {
                    anyhow::bail!("simulated model forward failure");
                }
                let mut logits = vec![-10.0f32; 32];
                logits[3] = 2.0;
                logits[4] = 1.0;
                Ok(logits)
            });

            let rid = RequestId::new();
            let params = SamplingParams {
                temperature: 0.0,
                max_tokens: Some(3),
                beam_search: Some(BeamSearchParams::default()),
                ..SamplingParams::default()
            };
            executor.add_request(rid, vec![1, 2], params, None).unwrap();

            let mut sched = SchedulerOutput::empty();
            sched.scheduled_new.push(rid);
            sched.num_scheduled_tokens.insert(rid, 2);
            sched.block_tables.insert(rid, vec![BlockId(0)]);

            let err = executor.execute_model(&sched).unwrap_err();
            assert!(err.to_string().contains("simulated model forward failure"));
            assert_eq!(executor.worker().model_runner().num_computed(&rid), 0);
            let kv = executor.worker_mut().model_runner_mut().get_kv_cache_mut(&rid).unwrap();
            assert!(kv.iter().all(Option::is_none));
        }
    }
}
