use std::collections::HashMap;

use anyhow::Result;
use rllm_core::request::SamplingParams;

use crate::sampler::{Sampler, SamplingInput};

/// Draft tokens proposed ahead of the target model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftProposal {
    pub token_ids: Vec<u32>,
}

impl DraftProposal {
    pub fn empty() -> Self {
        Self { token_ids: Vec::new() }
    }
}

/// Common interface for speculative decoding proposers.
pub trait SpeculativeProposer {
    fn propose(&self, context_token_ids: &[u32], max_tokens: usize) -> DraftProposal;
}

/// N-gram proposer that repeats the continuation after the longest suffix match.
#[derive(Debug, Clone)]
pub struct NGramProposer {
    min_ngram: usize,
    max_ngram: usize,
}

impl NGramProposer {
    pub fn new(min_ngram: usize, max_ngram: usize) -> Self {
        assert!(min_ngram > 0);
        assert!(max_ngram >= min_ngram);
        Self { min_ngram, max_ngram }
    }
}

impl Default for NGramProposer {
    fn default() -> Self {
        Self::new(2, 4)
    }
}

impl SpeculativeProposer for NGramProposer {
    fn propose(&self, context_token_ids: &[u32], max_tokens: usize) -> DraftProposal {
        if max_tokens == 0 || context_token_ids.len() <= self.min_ngram {
            return DraftProposal::empty();
        }

        let max_n = self.max_ngram.min(context_token_ids.len() - 1);
        for n in (self.min_ngram..=max_n).rev() {
            let suffix = &context_token_ids[context_token_ids.len() - n..];
            for start in (0..context_token_ids.len() - n).rev() {
                if &context_token_ids[start..start + n] == suffix {
                    let continuation_start = start + n;
                    let continuation_end =
                        (continuation_start + max_tokens).min(context_token_ids.len());
                    if continuation_start < continuation_end {
                        return DraftProposal {
                            token_ids: context_token_ids[continuation_start..continuation_end]
                                .to_vec(),
                        };
                    }
                }
            }
        }
        DraftProposal::empty()
    }
}

/// Placeholder for a small draft model proposer.
#[derive(Debug, Clone)]
pub struct DraftModelProposer {
    pub model_id: String,
    pub max_draft_tokens: usize,
}

impl SpeculativeProposer for DraftModelProposer {
    fn propose(&self, _context_token_ids: &[u32], _max_tokens: usize) -> DraftProposal {
        DraftProposal::empty()
    }
}

/// Placeholder for future EAGLE-style feature extrapolation.
#[derive(Debug, Clone, Default)]
pub struct EagleProposer;

impl SpeculativeProposer for EagleProposer {
    fn propose(&self, _context_token_ids: &[u32], _max_tokens: usize) -> DraftProposal {
        DraftProposal::empty()
    }
}

/// Verify draft tokens against target-model accepted tokens.
pub fn accept_matching_prefix(draft: &[u32], target: &[u32]) -> Vec<u32> {
    draft.iter().zip(target).take_while(|(a, b)| a == b).map(|(token, _)| *token).collect()
}

/// Result of verifying speculative draft tokens against target model logits.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeVerification {
    /// Emitted tokens in order: all accepted draft tokens followed by either
    /// the replacement token at the first mismatch or the bonus token when all
    /// drafts are accepted.
    pub accepted_tokens: Vec<u32>,
    /// Optional logprob for each token in `accepted_tokens`.
    pub accepted_logprobs: Vec<Option<f32>>,
    /// Number of draft tokens accepted before the first rejection (`0..=drafts.len()`).
    pub num_accepted_drafts: usize,
    /// Number of model KV positions from this step that remain valid after
    /// verification (`1 + num_accepted_drafts`, which equals `accepted_tokens.len()`).
    pub valid_positions: usize,
}

/// Verify speculative draft tokens against target-model per-position logits
/// under exact greedy sampling.
///
/// Expects `per_pos_logits.len() == drafts.len() + 1`:
/// - `per_pos_logits[j]` (for `0 <= j < drafts.len()`) verifies `drafts[j]`
///   and supplies the replacement token on first mismatch.
/// - `per_pos_logits[drafts.len()]` supplies the bonus token when all drafts
///   are accepted.
///
/// Returns an explicit error if the sampling parameters are not supported by
/// greedy verification or if required logit vectors are missing/empty. Never
/// synthesizes placeholder logits.
pub fn verify_speculative_drafts(
    sampler: &mut Sampler,
    per_pos_logits: &[Vec<f32>],
    drafts: &[u32],
    params: &SamplingParams,
    context_token_ids: &[u32],
    num_generated: u32,
    eos_token_id: u32,
) -> Result<SpeculativeVerification> {
    anyhow::ensure!(
        params.supports_greedy_speculative_verification(),
        "speculative greedy verification requires greedy single-sequence sampling (temperature <= 0 or top_k == 1, n == 1, no structured outputs or bad words)"
    );
    anyhow::ensure!(
        !drafts.is_empty(),
        "speculative verification requires at least one draft token"
    );

    let expected_positions = drafts.len() + 1;
    anyhow::ensure!(
        per_pos_logits.len() == expected_positions,
        "speculative verification expected {} logit positions for {} drafts, got {}",
        expected_positions,
        drafts.len(),
        per_pos_logits.len()
    );

    let vocab_size = per_pos_logits[0].len();
    anyhow::ensure!(vocab_size > 0, "speculative verification received empty logits at position 0");
    for (idx, logits) in per_pos_logits.iter().enumerate() {
        anyhow::ensure!(
            logits.len() == vocab_size,
            "speculative verification logit length mismatch at position {}: expected {}, got {}",
            idx,
            vocab_size,
            logits.len()
        );
    }

    let mut accepted_tokens = Vec::with_capacity(expected_positions);
    let mut accepted_logprobs = Vec::with_capacity(expected_positions);
    let mut cur_context = context_token_ids.to_vec();
    let mut num_accepted_drafts = 0usize;

    for (j, &draft) in drafts.iter().enumerate() {
        let input = SamplingInput {
            logits: per_pos_logits[j].clone(),
            params: params.clone(),
            context_token_ids: cur_context.clone(),
            num_generated: num_generated.saturating_add(j as u32),
            eos_token_id,
            bad_word_token_ids: vec![],
        };
        let output = sampler.sample(&input);

        if output.token_id == draft {
            accepted_tokens.push(draft);
            accepted_logprobs.push(output.logprob);
            cur_context.push(draft);
            num_accepted_drafts += 1;
        } else {
            // First rejection: emit the target model's greedy replacement token.
            accepted_tokens.push(output.token_id);
            accepted_logprobs.push(output.logprob);
            break;
        }
    }

    // All k drafts were accepted: sample the bonus token from position k.
    if num_accepted_drafts == drafts.len() {
        let bonus_input = SamplingInput {
            logits: per_pos_logits[drafts.len()].clone(),
            params: params.clone(),
            context_token_ids: cur_context,
            num_generated: num_generated.saturating_add(num_accepted_drafts as u32),
            eos_token_id,
            bad_word_token_ids: vec![],
        };
        let bonus_output = sampler.sample(&bonus_input);
        accepted_tokens.push(bonus_output.token_id);
        accepted_logprobs.push(bonus_output.logprob);
    }

    let valid_positions = 1 + num_accepted_drafts;
    debug_assert_eq!(accepted_tokens.len(), valid_positions);

    Ok(SpeculativeVerification {
        accepted_tokens,
        accepted_logprobs,
        num_accepted_drafts,
        valid_positions,
    })
}

/// Per-request speculative state.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeState {
    drafts: HashMap<u64, Vec<u32>>,
}

impl SpeculativeState {
    pub fn set_draft(&mut self, request_key: u64, token_ids: Vec<u32>) {
        self.drafts.insert(request_key, token_ids);
    }

    pub fn take_draft(&mut self, request_key: u64) -> Option<Vec<u32>> {
        self.drafts.remove(&request_key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_proposer_reuses_prior_continuation() {
        let proposer = NGramProposer::new(2, 3);
        let proposal = proposer.propose(&[1, 2, 3, 4, 2, 3], 2);
        assert_eq!(proposal.token_ids, vec![4, 2]);
    }

    #[test]
    fn accepts_only_matching_prefix() {
        assert_eq!(accept_matching_prefix(&[1, 2, 3], &[1, 2, 9]), vec![1, 2]);
    }

    fn one_hot_logits(vocab_size: usize, winner: usize) -> Vec<f32> {
        let mut logits = vec![-10.0f32; vocab_size];
        logits[winner] = 10.0;
        logits
    }

    #[test]
    fn verify_rejects_at_first_draft_position() {
        let mut sampler = Sampler::new();
        let params = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
        // Drafts [1, 2, 3], but model predicts 4 at position 0.
        let logits = vec![
            one_hot_logits(8, 4),
            one_hot_logits(8, 2),
            one_hot_logits(8, 3),
            one_hot_logits(8, 5),
        ];

        let result =
            verify_speculative_drafts(&mut sampler, &logits, &[1, 2, 3], &params, &[], 0, 7)
                .expect("greedy verification should succeed");

        assert_eq!(result.accepted_tokens, vec![4]);
        assert_eq!(result.num_accepted_drafts, 0);
        // Only the input token at position 0 remains valid in KV cache.
        assert_eq!(result.valid_positions, 1);
    }

    #[test]
    fn verify_rejects_at_later_draft_position() {
        let mut sampler = Sampler::new();
        let params = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
        // Drafts [1, 2, 3]; positions 0 and 1 match (1, 2), position 2 predicts 6 != 3.
        let logits = vec![
            one_hot_logits(8, 1),
            one_hot_logits(8, 2),
            one_hot_logits(8, 6),
            one_hot_logits(8, 5),
        ];

        let result =
            verify_speculative_drafts(&mut sampler, &logits, &[1, 2, 3], &params, &[], 0, 7)
                .expect("greedy verification should succeed");

        assert_eq!(result.accepted_tokens, vec![1, 2, 6]);
        assert_eq!(result.num_accepted_drafts, 2);
        // Input token + 2 accepted drafts = 3 valid KV positions.
        assert_eq!(result.valid_positions, 3);
    }

    #[test]
    fn verify_full_acceptance_emits_bonus_token_and_updates_context_for_penalties() {
        let mut sampler = Sampler::new();
        // With repetition_penalty > 1.0, accepting draft token 2 into context
        // penalizes token 2 on the bonus position so token 5 wins instead.
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 5.0,
            logprobs: Some(1),
            ..SamplingParams::default()
        };
        let mut bonus_logits = vec![-10.0f32; 8];
        bonus_logits[2] = 6.0; // penalized to 6.0 / 5.0 = 1.2 after draft 2 is accepted
        bonus_logits[5] = 3.0; // wins bonus position

        let logits = vec![one_hot_logits(8, 1), one_hot_logits(8, 2), bonus_logits];

        let result = verify_speculative_drafts(&mut sampler, &logits, &[1, 2], &params, &[0], 0, 7)
            .expect("full acceptance should succeed");

        assert_eq!(result.accepted_tokens, vec![1, 2, 5]);
        assert_eq!(result.num_accepted_drafts, 2);
        assert_eq!(result.valid_positions, 3);
        assert_eq!(result.accepted_logprobs.len(), 3);
        assert!(result.accepted_logprobs.iter().all(Option::is_some));
    }

    #[test]
    fn verify_errors_on_missing_or_empty_logits() {
        let mut sampler = Sampler::new();
        let params = SamplingParams { temperature: 0.0, ..SamplingParams::default() };

        // Too few logit positions (2 instead of drafts.len() + 1 = 3).
        let short = vec![one_hot_logits(8, 1), one_hot_logits(8, 2)];
        let err = verify_speculative_drafts(&mut sampler, &short, &[1, 2], &params, &[], 0, 7)
            .unwrap_err();
        assert!(err.to_string().contains("expected 3 logit positions"));

        // Empty logit slice.
        let empty = vec![vec![], one_hot_logits(8, 1)];
        let err =
            verify_speculative_drafts(&mut sampler, &empty, &[1], &params, &[], 0, 7).unwrap_err();
        assert!(err.to_string().contains("empty logits"));
    }

    #[test]
    fn verify_rejects_unsupported_stochastic_sampling_mode() {
        let mut sampler = Sampler::new();
        let params = SamplingParams { temperature: 0.7, top_k: -1, ..SamplingParams::default() };
        let logits = vec![one_hot_logits(8, 1), one_hot_logits(8, 2)];

        let err =
            verify_speculative_drafts(&mut sampler, &logits, &[1], &params, &[], 0, 7).unwrap_err();
        assert!(err.to_string().contains("greedy"));
    }
}
