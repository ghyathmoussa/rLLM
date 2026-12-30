use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Result, bail};
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::{metrics::LatencyStats, serve_client::ServeEndpoint, workload::synthetic_prompt};

/// Operator-facing caveat surfaced in CLI help, text summaries, and JSON output.
pub const COMPARE_DECODE_NOTE: &str = "Requires two already running rLLM servers (ordinary decode and N-gram speculative decode). Cannot validate GPU performance in CI.";

/// Configuration for comparing ordinary decode against N-gram speculative decode.
#[derive(Debug, Clone)]
pub struct CompareDecodeConfig {
    pub ordinary_url: String,
    pub speculative_url: String,
    pub model: String,
    pub endpoint: ServeEndpoint,
    pub num_requests: usize,
    pub warmup_requests: usize,
    pub concurrency: usize,
    pub input_tokens: usize,
    pub max_tokens: u32,
    pub timeout: Duration,
    pub prompts: Option<Vec<String>>,
}

/// Parsed fields from a single non-streaming OpenAI-compatible response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ParsedDecodeResponse {
    pub text: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
}

/// Outcome of a single measured request sent to one server.
#[derive(Debug, Clone, Serialize)]
pub struct DecodeRequestOutcome {
    pub prompt_index: usize,
    pub latency_seconds: f64,
    pub response: Option<ParsedDecodeResponse>,
    pub error: Option<String>,
}

/// Category of correctness failure on a paired prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MismatchKind {
    OrdinaryError,
    SpeculativeError,
    BothErrors,
    TextMismatch,
    FinishReasonMismatch,
    CompletionTokensMismatch,
}

/// Detailed failure record for a single paired prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PairFailure {
    pub prompt_index: usize,
    pub kinds: Vec<MismatchKind>,
    pub ordinary_error: Option<String>,
    pub speculative_error: Option<String>,
    pub ordinary_text: Option<String>,
    pub speculative_text: Option<String>,
    pub ordinary_finish_reason: Option<String>,
    pub speculative_finish_reason: Option<String>,
    pub ordinary_completion_tokens: Option<u32>,
    pub speculative_completion_tokens: Option<u32>,
}

/// Aggregated correctness comparison across all paired prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CorrectnessSummary {
    pub total_pairs: usize,
    pub matched_pairs: usize,
    pub failed_pairs: usize,
    pub ordinary_error_count: usize,
    pub speculative_error_count: usize,
    pub text_mismatch_count: usize,
    pub finish_reason_mismatch_count: usize,
    pub completion_tokens_mismatch_count: usize,
    pub failures: Vec<PairFailure>,
}

impl CorrectnessSummary {
    pub fn is_correct(&self) -> bool {
        self.failed_pairs == 0
    }
}

/// Measured performance metrics for a single server side.
#[derive(Debug, Clone, Serialize)]
pub struct SideMetrics {
    pub base_url: String,
    pub total_requests: usize,
    pub successful_requests: usize,
    pub failed_requests: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub elapsed_seconds: f64,
    pub throughput_rps: f64,
    pub generated_token_throughput_tps: f64,
    pub e2e_latency: LatencyStats,
}

/// Relative ratios of speculative decode metrics divided by ordinary decode metrics.
/// Values are `None` when the ordinary baseline denominator is zero or non-finite.
#[derive(Debug, Clone, Serialize)]
pub struct RelativeRatios {
    pub elapsed_seconds_ratio: Option<f64>,
    pub mean_e2e_latency_ratio: Option<f64>,
    pub median_e2e_latency_ratio: Option<f64>,
    pub p95_e2e_latency_ratio: Option<f64>,
    pub throughput_rps_ratio: Option<f64>,
    pub generated_token_throughput_ratio: Option<f64>,
}

/// Full comparison report produced by `compare-decode`.
#[derive(Debug, Clone, Serialize)]
pub struct CompareDecodeReport {
    pub note: String,
    pub model: String,
    pub endpoint: String,
    pub num_requests: usize,
    pub warmup_requests: usize,
    pub concurrency: usize,
    pub max_tokens: u32,
    pub ordinary: SideMetrics,
    pub speculative: SideMetrics,
    pub relative_ratios: RelativeRatios,
    pub correctness: CorrectnessSummary,
}

impl CompareDecodeReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    pub fn print_summary(&self, max_mismatch_details: usize) {
        println!("=== Compare Decode Results (Ordinary vs N-gram Speculative) ===");
        println!("Note: {}", self.note);
        println!(
            "Config: model={}, endpoint={}, measured_requests={}, warmup_requests={}, concurrency={}, max_tokens={}, temperature=0, n=1, stream=false",
            self.model,
            self.endpoint,
            self.num_requests,
            self.warmup_requests,
            self.concurrency,
            self.max_tokens
        );
        println!();

        print_side_metrics("Ordinary Decode", &self.ordinary);
        println!();
        print_side_metrics("Speculative N-gram Decode", &self.speculative);
        println!();

        println!("--- Relative Ratios (speculative / ordinary) ---");
        println!(
            "Elapsed time ratio:             {}",
            format_ratio(self.relative_ratios.elapsed_seconds_ratio)
        );
        println!(
            "Mean E2E latency ratio:         {}",
            format_ratio(self.relative_ratios.mean_e2e_latency_ratio)
        );
        println!(
            "Median E2E latency ratio:       {}",
            format_ratio(self.relative_ratios.median_e2e_latency_ratio)
        );
        println!(
            "P95 E2E latency ratio:          {}",
            format_ratio(self.relative_ratios.p95_e2e_latency_ratio)
        );
        println!(
            "Elapsed throughput ratio (rps): {}",
            format_ratio(self.relative_ratios.throughput_rps_ratio)
        );
        println!(
            "Generated token TPS ratio:      {}",
            format_ratio(self.relative_ratios.generated_token_throughput_ratio)
        );
        println!();

        println!("--- Correctness Comparison ---");
        println!(
            "Status:                         {}",
            if self.correctness.is_correct() { "PASS" } else { "FAIL" }
        );
        println!("Paired prompts:                 {}", self.correctness.total_pairs);
        println!("Matched pairs:                  {}", self.correctness.matched_pairs);
        println!("Failed pairs:                   {}", self.correctness.failed_pairs);
        println!("Ordinary errors:                {}", self.correctness.ordinary_error_count);
        println!("Speculative errors:             {}", self.correctness.speculative_error_count);
        println!("Text mismatches:                {}", self.correctness.text_mismatch_count);
        println!(
            "Finish reason mismatches:       {}",
            self.correctness.finish_reason_mismatch_count
        );
        println!(
            "Completion token mismatches:    {}",
            self.correctness.completion_tokens_mismatch_count
        );

        if !self.correctness.failures.is_empty() && max_mismatch_details > 0 {
            println!();
            println!(
                "Failure details (showing up to {} of {}):",
                max_mismatch_details.min(self.correctness.failures.len()),
                self.correctness.failures.len()
            );
            for failure in self.correctness.failures.iter().take(max_mismatch_details) {
                println!("  [prompt {}] kinds={:?}", failure.prompt_index, failure.kinds);
                if let Some(err) = &failure.ordinary_error {
                    println!("    ordinary_error:    {}", err);
                }
                if let Some(err) = &failure.speculative_error {
                    println!("    speculative_error: {}", err);
                }
                if failure.kinds.contains(&MismatchKind::FinishReasonMismatch) {
                    println!(
                        "    finish_reason:     ordinary={:?} speculative={:?}",
                        failure.ordinary_finish_reason, failure.speculative_finish_reason
                    );
                }
                if failure.kinds.contains(&MismatchKind::CompletionTokensMismatch) {
                    println!(
                        "    completion_tokens: ordinary={:?} speculative={:?}",
                        failure.ordinary_completion_tokens, failure.speculative_completion_tokens
                    );
                }
                if failure.kinds.contains(&MismatchKind::TextMismatch) {
                    println!("    ordinary_text:     {:?}", failure.ordinary_text);
                    println!("    speculative_text:  {:?}", failure.speculative_text);
                }
            }
            if self.correctness.failures.len() > max_mismatch_details {
                println!(
                    "  ... and {} more failed pairs",
                    self.correctness.failures.len() - max_mismatch_details
                );
            }
        }
    }
}

fn print_side_metrics(label: &str, side: &SideMetrics) {
    println!("--- {} ({}) ---", label, side.base_url);
    println!(
        "Requests:               {} attempted, {} ok, {} failed",
        side.total_requests, side.successful_requests, side.failed_requests
    );
    println!("Total prompt tokens:    {}", side.total_prompt_tokens);
    println!("Total generated tokens: {}", side.total_completion_tokens);
    println!("Elapsed:                {:.3}s", side.elapsed_seconds);
    println!("Elapsed throughput:     {:.2} req/s", side.throughput_rps);
    println!("Generated token TPS:    {:.2} tokens/s", side.generated_token_throughput_tps);
    println!(
        "E2E Latency:            mean={:.3}s median={:.3}s p90={:.3}s p95={:.3}s p99={:.3}s min={:.3}s max={:.3}s",
        side.e2e_latency.mean,
        side.e2e_latency.median,
        side.e2e_latency.p90,
        side.e2e_latency.p95,
        side.e2e_latency.p99,
        side.e2e_latency.min,
        side.e2e_latency.max
    );
}

fn format_ratio(ratio: Option<f64>) -> String {
    match ratio {
        Some(v) => format!("{:.3}x", v),
        None => "N/A".to_string(),
    }
}

/// Build the deterministic list of prompts used identically on both servers.
pub fn build_prompts(
    num_requests: usize,
    input_tokens: usize,
    custom_prompts: Option<&[String]>,
) -> Result<Vec<String>> {
    if let Some(prompts) = custom_prompts {
        if prompts.is_empty() {
            bail!("compare-decode prompts cannot be empty");
        }
        Ok((0..num_requests).map(|i| prompts[i % prompts.len()].clone()).collect())
    } else {
        Ok((0..num_requests).map(|i| synthetic_prompt(input_tokens, i)).collect())
    }
}

/// Build the exact non-streaming, greedy (`temperature: 0`, `n: 1`) request JSON payload.
pub fn build_greedy_request_body(
    endpoint: ServeEndpoint,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> serde_json::Value {
    match endpoint {
        ServeEndpoint::ChatCompletions => serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "n": 1,
            "stream": false,
        }),
        ServeEndpoint::Completions => serde_json::json!({
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "n": 1,
            "stream": false,
        }),
    }
}

#[derive(serde::Deserialize)]
struct UsagePayload {
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens: Option<u32>,
}

#[derive(serde::Deserialize)]
struct ChatChoicePayload {
    message: Option<ChatMessagePayload>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(serde::Deserialize)]
struct ChatMessagePayload {
    #[serde(default)]
    content: Option<String>,
}

#[derive(serde::Deserialize)]
struct ChatResponsePayload {
    #[serde(default)]
    choices: Vec<ChatChoicePayload>,
    #[serde(default)]
    usage: Option<UsagePayload>,
}

#[derive(serde::Deserialize)]
struct CompletionChoicePayload {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(serde::Deserialize)]
struct CompletionResponsePayload {
    #[serde(default)]
    choices: Vec<CompletionChoicePayload>,
    #[serde(default)]
    usage: Option<UsagePayload>,
}

/// Parse a non-streaming OpenAI-compatible response body for comparison.
///
/// Missing `choices`, missing message/text fields, or invalid JSON are returned as errors.
pub fn parse_decode_response(
    endpoint: ServeEndpoint,
    body: &str,
) -> std::result::Result<ParsedDecodeResponse, String> {
    match endpoint {
        ServeEndpoint::ChatCompletions => {
            let parsed: ChatResponsePayload = serde_json::from_str(body)
                .map_err(|e| format!("failed to parse chat completion JSON: {e}"))?;
            let choice = parsed
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| "missing choice in chat completion response".to_string())?;
            let message = choice
                .message
                .ok_or_else(|| "missing message in chat completion choice".to_string())?;
            let text = message
                .content
                .ok_or_else(|| "missing message.content in chat completion choice".to_string())?;
            let (prompt_tokens, completion_tokens) = match parsed.usage {
                Some(u) => (u.prompt_tokens, u.completion_tokens),
                None => (None, None),
            };
            Ok(ParsedDecodeResponse {
                text,
                finish_reason: choice.finish_reason,
                prompt_tokens,
                completion_tokens,
            })
        }
        ServeEndpoint::Completions => {
            let parsed: CompletionResponsePayload = serde_json::from_str(body)
                .map_err(|e| format!("failed to parse completion JSON: {e}"))?;
            let choice = parsed
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| "missing choice in completion response".to_string())?;
            let text =
                choice.text.ok_or_else(|| "missing text in completion choice".to_string())?;
            let (prompt_tokens, completion_tokens) = match parsed.usage {
                Some(u) => (u.prompt_tokens, u.completion_tokens),
                None => (None, None),
            };
            Ok(ParsedDecodeResponse {
                text,
                finish_reason: choice.finish_reason,
                prompt_tokens,
                completion_tokens,
            })
        }
    }
}

/// Compare paired outcomes from ordinary and speculative runs.
///
/// Every prompt index is compared for:
/// 1. Transport/HTTP/parse errors on either side.
/// 2. Exact output text equality.
/// 3. Exact `finish_reason` equality.
/// 4. Exact `completion_tokens` equality when reported by both sides.
pub fn compare_paired_outcomes(
    ordinary: &[DecodeRequestOutcome],
    speculative: &[DecodeRequestOutcome],
) -> Result<CorrectnessSummary> {
    if ordinary.len() != speculative.len() {
        bail!(
            "cannot compare mismatched outcome counts: ordinary={} vs speculative={}",
            ordinary.len(),
            speculative.len()
        );
    }

    let mut matched_pairs = 0usize;
    let mut ordinary_error_count = 0usize;
    let mut speculative_error_count = 0usize;
    let mut text_mismatch_count = 0usize;
    let mut finish_reason_mismatch_count = 0usize;
    let mut completion_tokens_mismatch_count = 0usize;
    let mut failures = Vec::new();

    for (ord, spec) in ordinary.iter().zip(speculative.iter()) {
        if ord.prompt_index != spec.prompt_index {
            bail!(
                "paired prompt index mismatch: ordinary={} vs speculative={}",
                ord.prompt_index,
                spec.prompt_index
            );
        }

        let prompt_index = ord.prompt_index;
        match (&ord.response, &ord.error, &spec.response, &spec.error) {
            (Some(ord_resp), None, Some(spec_resp), None) => {
                let mut kinds = Vec::new();
                if ord_resp.text != spec_resp.text {
                    kinds.push(MismatchKind::TextMismatch);
                    text_mismatch_count += 1;
                }
                if ord_resp.finish_reason != spec_resp.finish_reason {
                    kinds.push(MismatchKind::FinishReasonMismatch);
                    finish_reason_mismatch_count += 1;
                }
                if let (Some(ord_toks), Some(spec_toks)) =
                    (ord_resp.completion_tokens, spec_resp.completion_tokens)
                {
                    if ord_toks != spec_toks {
                        kinds.push(MismatchKind::CompletionTokensMismatch);
                        completion_tokens_mismatch_count += 1;
                    }
                }

                if kinds.is_empty() {
                    matched_pairs += 1;
                } else {
                    failures.push(PairFailure {
                        prompt_index,
                        kinds,
                        ordinary_error: None,
                        speculative_error: None,
                        ordinary_text: Some(ord_resp.text.clone()),
                        speculative_text: Some(spec_resp.text.clone()),
                        ordinary_finish_reason: ord_resp.finish_reason.clone(),
                        speculative_finish_reason: spec_resp.finish_reason.clone(),
                        ordinary_completion_tokens: ord_resp.completion_tokens,
                        speculative_completion_tokens: spec_resp.completion_tokens,
                    });
                }
            }
            _ => {
                let ord_err = ord.error.clone().or_else(|| {
                    ord.response.is_none().then(|| "missing ordinary response".to_string())
                });
                let spec_err = spec.error.clone().or_else(|| {
                    spec.response.is_none().then(|| "missing speculative response".to_string())
                });
                let kind = match (&ord_err, &spec_err) {
                    (Some(_), Some(_)) => {
                        ordinary_error_count += 1;
                        speculative_error_count += 1;
                        MismatchKind::BothErrors
                    }
                    (Some(_), None) => {
                        ordinary_error_count += 1;
                        MismatchKind::OrdinaryError
                    }
                    (None, Some(_)) => {
                        speculative_error_count += 1;
                        MismatchKind::SpeculativeError
                    }
                    (None, None) => {
                        ordinary_error_count += 1;
                        speculative_error_count += 1;
                        MismatchKind::BothErrors
                    }
                };
                failures.push(PairFailure {
                    prompt_index,
                    kinds: vec![kind],
                    ordinary_error: ord_err,
                    speculative_error: spec_err,
                    ordinary_text: ord.response.as_ref().map(|r| r.text.clone()),
                    speculative_text: spec.response.as_ref().map(|r| r.text.clone()),
                    ordinary_finish_reason: ord
                        .response
                        .as_ref()
                        .and_then(|r| r.finish_reason.clone()),
                    speculative_finish_reason: spec
                        .response
                        .as_ref()
                        .and_then(|r| r.finish_reason.clone()),
                    ordinary_completion_tokens: ord
                        .response
                        .as_ref()
                        .and_then(|r| r.completion_tokens),
                    speculative_completion_tokens: spec
                        .response
                        .as_ref()
                        .and_then(|r| r.completion_tokens),
                });
            }
        }
    }

    Ok(CorrectnessSummary {
        total_pairs: ordinary.len(),
        matched_pairs,
        failed_pairs: failures.len(),
        ordinary_error_count,
        speculative_error_count,
        text_mismatch_count,
        finish_reason_mismatch_count,
        completion_tokens_mismatch_count,
        failures,
    })
}

/// Aggregate per-server performance metrics from a measured run.
pub fn summarize_side_metrics(
    base_url: String,
    outcomes: &[DecodeRequestOutcome],
    elapsed: Duration,
) -> SideMetrics {
    let total_requests = outcomes.len();
    let successful: Vec<&DecodeRequestOutcome> =
        outcomes.iter().filter(|o| o.error.is_none() && o.response.is_some()).collect();
    let successful_requests = successful.len();
    let failed_requests = total_requests.saturating_sub(successful_requests);

    let total_prompt_tokens: u64 = successful
        .iter()
        .filter_map(|o| o.response.as_ref().and_then(|r| r.prompt_tokens))
        .map(u64::from)
        .sum();
    let total_completion_tokens: u64 = successful
        .iter()
        .filter_map(|o| o.response.as_ref().and_then(|r| r.completion_tokens))
        .map(u64::from)
        .sum();

    let elapsed_seconds = elapsed.as_secs_f64();
    let throughput_rps =
        if elapsed_seconds > 0.0 { successful_requests as f64 / elapsed_seconds } else { 0.0 };
    let generated_token_throughput_tps =
        if elapsed_seconds > 0.0 { total_completion_tokens as f64 / elapsed_seconds } else { 0.0 };

    let latencies: Vec<f64> = successful.iter().map(|o| o.latency_seconds).collect();

    SideMetrics {
        base_url,
        total_requests,
        successful_requests,
        failed_requests,
        total_prompt_tokens,
        total_completion_tokens,
        elapsed_seconds,
        throughput_rps,
        generated_token_throughput_tps,
        e2e_latency: LatencyStats::from_samples(latencies),
    }
}

fn safe_ratio(numerator: f64, denominator: f64) -> Option<f64> {
    if denominator > 0.0 && denominator.is_finite() && numerator.is_finite() {
        Some(numerator / denominator)
    } else {
        None
    }
}

/// Compute neutral relative ratios (`speculative / ordinary`).
pub fn compute_relative_ratios(
    ordinary: &SideMetrics,
    speculative: &SideMetrics,
) -> RelativeRatios {
    RelativeRatios {
        elapsed_seconds_ratio: safe_ratio(speculative.elapsed_seconds, ordinary.elapsed_seconds),
        mean_e2e_latency_ratio: safe_ratio(speculative.e2e_latency.mean, ordinary.e2e_latency.mean),
        median_e2e_latency_ratio: safe_ratio(
            speculative.e2e_latency.median,
            ordinary.e2e_latency.median,
        ),
        p95_e2e_latency_ratio: safe_ratio(speculative.e2e_latency.p95, ordinary.e2e_latency.p95),
        throughput_rps_ratio: safe_ratio(speculative.throughput_rps, ordinary.throughput_rps),
        generated_token_throughput_ratio: safe_ratio(
            speculative.generated_token_throughput_tps,
            ordinary.generated_token_throughput_tps,
        ),
    }
}

fn endpoint_path(endpoint: ServeEndpoint) -> &'static str {
    match endpoint {
        ServeEndpoint::ChatCompletions => "/v1/chat/completions",
        ServeEndpoint::Completions => "/v1/completions",
    }
}

fn endpoint_label(endpoint: ServeEndpoint) -> &'static str {
    match endpoint {
        ServeEndpoint::ChatCompletions => "chat",
        ServeEndpoint::Completions => "completions",
    }
}

async fn send_single_request(
    client: reqwest::Client,
    url: String,
    endpoint: ServeEndpoint,
    model: String,
    prompt_index: usize,
    prompt: String,
    max_tokens: u32,
) -> DecodeRequestOutcome {
    let req_start = Instant::now();
    let body = build_greedy_request_body(endpoint, &model, &prompt, max_tokens);

    match client.post(&url).json(&body).send().await {
        Ok(resp) => {
            let status = resp.status();
            let raw_body = resp.text().await.unwrap_or_default();
            let latency_seconds = req_start.elapsed().as_secs_f64();

            if !status.is_success() {
                return DecodeRequestOutcome {
                    prompt_index,
                    latency_seconds,
                    response: None,
                    error: Some(format!("HTTP {}: {}", status.as_u16(), raw_body)),
                };
            }

            match parse_decode_response(endpoint, &raw_body) {
                Ok(parsed) => DecodeRequestOutcome {
                    prompt_index,
                    latency_seconds,
                    response: Some(parsed),
                    error: None,
                },
                Err(err) => DecodeRequestOutcome {
                    prompt_index,
                    latency_seconds,
                    response: None,
                    error: Some(err),
                },
            }
        }
        Err(err) => DecodeRequestOutcome {
            prompt_index,
            latency_seconds: req_start.elapsed().as_secs_f64(),
            response: None,
            error: Some(err.to_string()),
        },
    }
}

async fn execute_batch(
    client: &reqwest::Client,
    base_url: &str,
    endpoint: ServeEndpoint,
    model: &str,
    prompts: &[String],
    max_tokens: u32,
    concurrency: usize,
) -> (Vec<DecodeRequestOutcome>, Duration) {
    let url = format!("{}{}", base_url.trim_end_matches('/'), endpoint_path(endpoint));
    let semaphore = Arc::new(Semaphore::new(concurrency.max(1)));
    let start = Instant::now();
    let mut handles = Vec::with_capacity(prompts.len());

    for (prompt_index, prompt) in prompts.iter().enumerate() {
        let permit = Arc::clone(&semaphore).acquire_owned().await;
        let client = client.clone();
        let url = url.clone();
        let model = model.to_string();
        let prompt = prompt.clone();

        let handle = tokio::spawn(async move {
            let _permit = match permit {
                Ok(p) => p,
                Err(e) => {
                    return DecodeRequestOutcome {
                        prompt_index,
                        latency_seconds: 0.0,
                        response: None,
                        error: Some(format!("concurrency semaphore closed: {e}")),
                    };
                }
            };
            send_single_request(client, url, endpoint, model, prompt_index, prompt, max_tokens)
                .await
        });
        handles.push((prompt_index, handle));
    }

    let mut outcomes = Vec::with_capacity(prompts.len());
    for (prompt_index, handle) in handles {
        match handle.await {
            Ok(outcome) => outcomes.push(outcome),
            Err(err) => outcomes.push(DecodeRequestOutcome {
                prompt_index,
                latency_seconds: 0.0,
                response: None,
                error: Some(format!("request task join error: {err}")),
            }),
        }
    }
    let elapsed = start.elapsed();
    outcomes.sort_by_key(|o| o.prompt_index);
    (outcomes, elapsed)
}

/// Run the ordinary vs N-gram speculative decode comparison against two running servers.
///
/// Runs warmup outside measurements on each server, then sends identical non-streaming,
/// greedy (`temperature: 0`, `n: 1`) measured requests at bounded concurrency.
pub async fn run_compare_decode(config: CompareDecodeConfig) -> Result<CompareDecodeReport> {
    if config.ordinary_url.trim().is_empty() {
        bail!("ordinary_url cannot be empty");
    }
    if config.speculative_url.trim().is_empty() {
        bail!("speculative_url cannot be empty");
    }
    if config.num_requests == 0 {
        bail!("num_requests must be greater than 0");
    }
    if config.concurrency == 0 {
        bail!("concurrency must be greater than 0");
    }
    if config.max_tokens == 0 {
        bail!("max_tokens must be greater than 0");
    }

    let measured_prompts =
        build_prompts(config.num_requests, config.input_tokens, config.prompts.as_deref())?;
    let warmup_prompts = if config.warmup_requests > 0 {
        build_prompts(config.warmup_requests, config.input_tokens, config.prompts.as_deref())?
    } else {
        Vec::new()
    };

    let client = reqwest::Client::builder().timeout(config.timeout).build()?;

    // Run ordinary server warmup (outside measurements) and measured requests.
    if !warmup_prompts.is_empty() {
        let _ = execute_batch(
            &client,
            &config.ordinary_url,
            config.endpoint,
            &config.model,
            &warmup_prompts,
            config.max_tokens,
            config.concurrency,
        )
        .await;
    }
    let (ordinary_outcomes, ordinary_elapsed) = execute_batch(
        &client,
        &config.ordinary_url,
        config.endpoint,
        &config.model,
        &measured_prompts,
        config.max_tokens,
        config.concurrency,
    )
    .await;

    // Run speculative server warmup (outside measurements) and measured requests.
    if !warmup_prompts.is_empty() {
        let _ = execute_batch(
            &client,
            &config.speculative_url,
            config.endpoint,
            &config.model,
            &warmup_prompts,
            config.max_tokens,
            config.concurrency,
        )
        .await;
    }
    let (speculative_outcomes, speculative_elapsed) = execute_batch(
        &client,
        &config.speculative_url,
        config.endpoint,
        &config.model,
        &measured_prompts,
        config.max_tokens,
        config.concurrency,
    )
    .await;

    let ordinary =
        summarize_side_metrics(config.ordinary_url, &ordinary_outcomes, ordinary_elapsed);
    let speculative =
        summarize_side_metrics(config.speculative_url, &speculative_outcomes, speculative_elapsed);
    let relative_ratios = compute_relative_ratios(&ordinary, &speculative);
    let correctness = compare_paired_outcomes(&ordinary_outcomes, &speculative_outcomes)?;

    Ok(CompareDecodeReport {
        note: COMPARE_DECODE_NOTE.to_string(),
        model: config.model,
        endpoint: endpoint_label(config.endpoint).to_string(),
        num_requests: config.num_requests,
        warmup_requests: config.warmup_requests,
        concurrency: config.concurrency,
        max_tokens: config.max_tokens,
        ordinary,
        speculative,
        relative_ratios,
        correctness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_outcome(
        prompt_index: usize,
        latency_seconds: f64,
        text: &str,
        finish_reason: Option<&str>,
        completion_tokens: Option<u32>,
    ) -> DecodeRequestOutcome {
        DecodeRequestOutcome {
            prompt_index,
            latency_seconds,
            response: Some(ParsedDecodeResponse {
                text: text.to_string(),
                finish_reason: finish_reason.map(str::to_string),
                prompt_tokens: Some(16),
                completion_tokens,
            }),
            error: None,
        }
    }

    fn err_outcome(prompt_index: usize, latency_seconds: f64, err: &str) -> DecodeRequestOutcome {
        DecodeRequestOutcome {
            prompt_index,
            latency_seconds,
            response: None,
            error: Some(err.to_string()),
        }
    }

    #[test]
    fn test_build_greedy_request_body_chat_and_completions() {
        let chat = build_greedy_request_body(
            ServeEndpoint::ChatCompletions,
            "qwen-test",
            "hello world",
            64,
        );
        assert_eq!(chat["model"], "qwen-test");
        assert_eq!(chat["messages"][0]["role"], "user");
        assert_eq!(chat["messages"][0]["content"], "hello world");
        assert_eq!(chat["max_tokens"], 64);
        assert_eq!(chat["temperature"], 0.0);
        assert_eq!(chat["n"], 1);
        assert_eq!(chat["stream"], false);

        let comp =
            build_greedy_request_body(ServeEndpoint::Completions, "qwen-test", "hello world", 64);
        assert_eq!(comp["model"], "qwen-test");
        assert_eq!(comp["prompt"], "hello world");
        assert_eq!(comp["max_tokens"], 64);
        assert_eq!(comp["temperature"], 0.0);
        assert_eq!(comp["n"], 1);
        assert_eq!(comp["stream"], false);
    }

    #[test]
    fn test_build_prompts_synthetic_and_sharegpt_cycle() {
        let syn1 = build_prompts(3, 8, None).unwrap();
        let syn2 = build_prompts(3, 8, None).unwrap();
        assert_eq!(syn1, syn2);
        assert_eq!(syn1.len(), 3);
        assert_ne!(syn1[0], syn1[1]);

        let custom = vec!["p0".to_string(), "p1".to_string()];
        let cycled = build_prompts(5, 8, Some(&custom)).unwrap();
        assert_eq!(cycled, vec!["p0", "p1", "p0", "p1", "p0"]);

        assert!(build_prompts(2, 8, Some(&[])).is_err());
    }

    #[test]
    fn test_parse_chat_completion_response_valid_and_missing_choice() {
        let body = r#"{
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello there!"},
                    "finish_reason": "stop"
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
        }"#;
        let parsed = parse_decode_response(ServeEndpoint::ChatCompletions, body).unwrap();
        assert_eq!(
            parsed,
            ParsedDecodeResponse {
                text: "Hello there!".to_string(),
                finish_reason: Some("stop".to_string()),
                prompt_tokens: Some(12),
                completion_tokens: Some(4),
            }
        );

        let no_usage = r#"{
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "length"}
            ]
        }"#;
        let parsed_no_usage =
            parse_decode_response(ServeEndpoint::ChatCompletions, no_usage).unwrap();
        assert_eq!(parsed_no_usage.completion_tokens, None);
        assert_eq!(parsed_no_usage.finish_reason.as_deref(), Some("length"));

        let missing_choices = r#"{"id": "chatcmpl-2", "choices": []}"#;
        let err =
            parse_decode_response(ServeEndpoint::ChatCompletions, missing_choices).unwrap_err();
        assert!(err.contains("missing choice"));

        let missing_content = r#"{
            "choices": [{"message": {"role": "assistant"}, "finish_reason": "stop"}]
        }"#;
        let err =
            parse_decode_response(ServeEndpoint::ChatCompletions, missing_content).unwrap_err();
        assert!(err.contains("missing message.content"));

        let invalid_json = "not-json";
        assert!(parse_decode_response(ServeEndpoint::ChatCompletions, invalid_json).is_err());
    }

    #[test]
    fn test_parse_completion_response_valid_and_missing_choice() {
        let body = r#"{
            "id": "cmpl-1",
            "choices": [
                {"index": 0, "text": "completed text", "finish_reason": "length"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 32, "total_tokens": 42}
        }"#;
        let parsed = parse_decode_response(ServeEndpoint::Completions, body).unwrap();
        assert_eq!(
            parsed,
            ParsedDecodeResponse {
                text: "completed text".to_string(),
                finish_reason: Some("length".to_string()),
                prompt_tokens: Some(10),
                completion_tokens: Some(32),
            }
        );

        let missing_choices = r#"{"choices": []}"#;
        let err = parse_decode_response(ServeEndpoint::Completions, missing_choices).unwrap_err();
        assert!(err.contains("missing choice"));

        let missing_text = r#"{"choices": [{"finish_reason": "stop"}]}"#;
        let err = parse_decode_response(ServeEndpoint::Completions, missing_text).unwrap_err();
        assert!(err.contains("missing text"));
    }

    #[test]
    fn test_compare_paired_outcomes_all_matching() {
        let ordinary = vec![
            ok_outcome(0, 0.5, "alpha", Some("stop"), Some(5)),
            ok_outcome(1, 0.6, "beta", Some("length"), None),
        ];
        let speculative = vec![
            ok_outcome(0, 0.3, "alpha", Some("stop"), Some(5)),
            ok_outcome(1, 0.4, "beta", Some("length"), Some(8)),
        ];

        let summary = compare_paired_outcomes(&ordinary, &speculative).unwrap();
        assert!(summary.is_correct());
        assert_eq!(summary.total_pairs, 2);
        assert_eq!(summary.matched_pairs, 2);
        assert_eq!(summary.failed_pairs, 0);
        assert!(summary.failures.is_empty());
    }

    #[test]
    fn test_compare_paired_outcomes_detects_text_finish_reason_tokens_and_errors() {
        let ordinary = vec![
            // Pair 0: text mismatch (even though speculative is faster)
            ok_outcome(0, 1.0, "expected output", Some("stop"), Some(10)),
            // Pair 1: finish_reason mismatch with identical text
            ok_outcome(1, 1.0, "same text", Some("stop"), Some(10)),
            // Pair 2: completion token count mismatch with identical text & finish_reason
            ok_outcome(2, 1.0, "same text", Some("stop"), Some(10)),
            // Pair 3: speculative side HTTP/missing choice error
            ok_outcome(3, 1.0, "ok", Some("stop"), Some(5)),
            // Pair 4: ordinary side error
            err_outcome(4, 0.2, "HTTP 500: internal error"),
            // Pair 5: both sides error
            err_outcome(5, 0.2, "missing choice in chat completion response"),
        ];
        let speculative = vec![
            ok_outcome(0, 0.2, "different output", Some("stop"), Some(10)),
            ok_outcome(1, 0.2, "same text", Some("length"), Some(10)),
            ok_outcome(2, 0.2, "same text", Some("stop"), Some(11)),
            err_outcome(3, 0.1, "missing choice in chat completion response"),
            ok_outcome(4, 0.2, "ok", Some("stop"), Some(5)),
            err_outcome(5, 0.1, "HTTP 503: unavailable"),
        ];

        let summary = compare_paired_outcomes(&ordinary, &speculative).unwrap();
        assert!(!summary.is_correct());
        assert_eq!(summary.total_pairs, 6);
        assert_eq!(summary.matched_pairs, 0);
        assert_eq!(summary.failed_pairs, 6);
        assert_eq!(summary.text_mismatch_count, 1);
        assert_eq!(summary.finish_reason_mismatch_count, 1);
        assert_eq!(summary.completion_tokens_mismatch_count, 1);
        assert_eq!(summary.ordinary_error_count, 2);
        assert_eq!(summary.speculative_error_count, 2);

        assert_eq!(summary.failures[0].kinds, vec![MismatchKind::TextMismatch]);
        assert_eq!(summary.failures[1].kinds, vec![MismatchKind::FinishReasonMismatch]);
        assert_eq!(summary.failures[2].kinds, vec![MismatchKind::CompletionTokensMismatch]);
        assert_eq!(summary.failures[3].kinds, vec![MismatchKind::SpeculativeError]);
        assert_eq!(summary.failures[4].kinds, vec![MismatchKind::OrdinaryError]);
        assert_eq!(summary.failures[5].kinds, vec![MismatchKind::BothErrors]);
    }

    #[test]
    fn test_summarize_side_metrics_and_relative_ratios() {
        let ordinary_outcomes = vec![
            ok_outcome(0, 1.0, "a", Some("stop"), Some(20)),
            ok_outcome(1, 2.0, "b", Some("stop"), Some(30)),
        ];
        let speculative_outcomes = vec![
            ok_outcome(0, 0.5, "a", Some("stop"), Some(20)),
            ok_outcome(1, 1.0, "b", Some("stop"), Some(30)),
        ];

        let ord = summarize_side_metrics(
            "http://127.0.0.1:8000".to_string(),
            &ordinary_outcomes,
            Duration::from_secs(2),
        );
        let spec = summarize_side_metrics(
            "http://127.0.0.1:8001".to_string(),
            &speculative_outcomes,
            Duration::from_secs(1),
        );

        assert_eq!(ord.total_requests, 2);
        assert_eq!(ord.successful_requests, 2);
        assert_eq!(ord.failed_requests, 0);
        assert_eq!(ord.total_completion_tokens, 50);
        assert!((ord.throughput_rps - 1.0).abs() < 1e-9);
        assert!((ord.generated_token_throughput_tps - 25.0).abs() < 1e-9);

        let ratios = compute_relative_ratios(&ord, &spec);
        assert!((ratios.elapsed_seconds_ratio.unwrap() - 0.5).abs() < 1e-9);
        assert!((ratios.mean_e2e_latency_ratio.unwrap() - 0.5).abs() < 1e-9);
        assert!((ratios.throughput_rps_ratio.unwrap() - 2.0).abs() < 1e-9);
        assert!((ratios.generated_token_throughput_ratio.unwrap() - 2.0).abs() < 1e-9);

        let empty =
            summarize_side_metrics("http://127.0.0.1:8000".to_string(), &[], Duration::ZERO);
        let zero_ratios = compute_relative_ratios(&empty, &spec);
        assert!(zero_ratios.elapsed_seconds_ratio.is_none());
        assert!(zero_ratios.throughput_rps_ratio.is_none());
        assert!(zero_ratios.generated_token_throughput_ratio.is_none());
    }
}
