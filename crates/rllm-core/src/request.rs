use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{
    error::{CoreError, Result},
    ids::RequestId,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum OutputKind {
    Text,
    TokenIds,
}

/// Minimum supported beam width for deterministic beam search.
pub const MIN_BEAM_WIDTH: usize = 2;
/// Maximum supported beam width for deterministic beam search.
pub const MAX_BEAM_WIDTH: usize = 8;

fn default_beam_length_penalty() -> f32 {
    1.0
}

/// Configuration for deterministic beam search decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeamSearchParams {
    /// Number of active beams retained after each decoding step (`2..=8`).
    pub beam_width: usize,
    /// Exponent used to normalize final cumulative log probability.
    #[serde(default = "default_beam_length_penalty")]
    pub length_penalty: f32,
    /// Stop as soon as `beam_width` completed hypotheses are available.
    #[serde(default)]
    pub early_stopping: bool,
}

impl Default for BeamSearchParams {
    fn default() -> Self {
        Self {
            beam_width: MIN_BEAM_WIDTH,
            length_penalty: default_beam_length_penalty(),
            early_stopping: false,
        }
    }
}

impl BeamSearchParams {
    pub fn validate(&self) -> Result<()> {
        if !(MIN_BEAM_WIDTH..=MAX_BEAM_WIDTH).contains(&self.beam_width) {
            return Err(CoreError::InvalidSamplingParams(format!(
                "beam_width must be in {MIN_BEAM_WIDTH}..={MAX_BEAM_WIDTH} (got {})",
                self.beam_width
            )));
        }
        if !self.length_penalty.is_finite() {
            return Err(CoreError::InvalidSamplingParams("length_penalty must be finite".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub n: u32,
    pub best_of: Option<u32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub max_tokens: Option<u32>,
    pub min_tokens: u32,
    pub logprobs: Option<u32>,
    pub prompt_logprobs: Option<u32>,
    pub detokenize: bool,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
    pub include_stop_str_in_output: bool,
    pub output_kind: OutputKind,
    pub logit_bias: std::collections::HashMap<u32, f32>,
    pub allowed_token_ids: Option<HashSet<u32>>,
    pub bad_words: Vec<String>,
    pub structured_outputs: Option<StructuredOutputParams>,
    pub skip_reading_prefix_cache: bool,
    pub speculative_decoding: Option<SpeculativeDecodingConfig>,
    /// Optional per-request cap for text inside a tagged reasoning block.
    /// Set only by API adapters that can resolve the model's tag token IDs.
    #[serde(default)]
    pub reasoning_budget: Option<ReasoningBudget>,
    /// Optional deterministic beam search configuration.
    #[serde(default)]
    pub beam_search: Option<BeamSearchParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningBudget {
    pub start_token_id: u32,
    pub end_token_id: u32,
    pub max_tokens: u32,
}

/// Configuration for speculative decoding.
///
/// Only the `"ngram"` proposer is currently supported (with greedy
/// verification). `"draft_model"`, `"eagle"`, and `"dflash"` proposers are
/// not supported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculativeDecodingConfig {
    pub enabled: bool,
    /// Proposer type. Only `"ngram"` is currently supported; `"draft_model"`,
    /// `"eagle"`, and `"dflash"` are unsupported and rejected when `enabled` is true.
    pub proposer: String,
    /// Number of speculative tokens to propose per step (must be >= 1 when enabled).
    pub num_speculative_tokens: usize,
    /// Minimum n-gram length (must be >= 1 and <= `max_ngram` when enabled).
    pub min_ngram: usize,
    /// Maximum n-gram length (must be >= `min_ngram` when enabled).
    pub max_ngram: usize,
}

impl SpeculativeDecodingConfig {
    /// Validate an active speculative decoding configuration.
    ///
    /// Disabled configurations (`enabled == false`) are inert and always valid.
    pub fn validate(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.proposer != "ngram" {
            return Err(CoreError::InvalidSamplingParams(format!(
                "unsupported speculative decoding proposer {:?}: only \"ngram\" is currently supported (\"draft_model\", \"eagle\", and \"dflash\" are unsupported)",
                self.proposer
            )));
        }
        if self.num_speculative_tokens == 0 {
            return Err(CoreError::InvalidSamplingParams(
                "num_speculative_tokens must be >= 1 when speculative decoding is enabled".into(),
            ));
        }
        if self.min_ngram == 0 {
            return Err(CoreError::InvalidSamplingParams(
                "min_ngram must be >= 1 when speculative decoding is enabled".into(),
            ));
        }
        if self.max_ngram < self.min_ngram {
            return Err(CoreError::InvalidSamplingParams(format!(
                "max_ngram ({}) must be >= min_ngram ({}) when speculative decoding is enabled",
                self.max_ngram, self.min_ngram
            )));
        }
        Ok(())
    }
}

impl Default for SpeculativeDecodingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 3,
            min_ngram: 2,
            max_ngram: 4,
        }
    }
}

/// Which grammar engine enforces structured outputs (vLLM
/// `--structured-outputs-config.backend`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StructuredOutputBackend {
    /// XGrammar for JSON/regex/choice/EBNF/XML; Guidance for Lark, and for
    /// constraints XGrammar cannot compile.
    #[default]
    Auto,
    XGrammar,
    Guidance,
}

impl std::str::FromStr for StructuredOutputBackend {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "xgrammar" => Ok(Self::XGrammar),
            "guidance" | "llguidance" => Ok(Self::Guidance),
            other => Err(format!(
                "unknown structured outputs backend {other:?} (expected auto, xgrammar, or guidance)"
            )),
        }
    }
}

impl std::fmt::Display for StructuredOutputBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::XGrammar => "xgrammar",
            Self::Guidance => "guidance",
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredOutputParams {
    #[serde(default, rename = "json", alias = "json_schema")]
    pub json_schema: Option<serde_json::Value>,
    #[serde(default)]
    pub json_object: Option<bool>,
    /// XML constraint: either an XSD 1.0 schema document (compiled to a
    /// grammar), or XGrammar EBNF describing the exact XML document shape.
    #[serde(default)]
    pub xml: Option<String>,
    /// Document element (global element local name) when `xml` is an XSD.
    /// Defaults to any non-abstract global element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xml_root: Option<String>,
    #[serde(default)]
    pub regex: Option<String>,
    /// EBNF grammar (XGrammar/GBNF dialect). With the Guidance backend this
    /// may also be a Lark grammar, as in vLLM.
    #[serde(default)]
    pub grammar: Option<String>,
    /// Lark grammar (llguidance dialect). Requires the Guidance backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lark: Option<String>,
    #[serde(default)]
    pub choice: Option<Vec<String>>,

    // ── Options (vLLM `StructuredOutputsParams` names) ──
    /// JSON schema strictness. `None`/`Some(true)`: properties not listed in
    /// a schema are rejected unless it sets `additionalProperties`
    /// (OpenAI `strict: true`). `Some(false)`: standard JSON Schema
    /// semantics, where unlisted properties are allowed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    /// Force `additionalProperties: false` where a schema does not set it,
    /// even when `strict` is false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_additional_properties: bool,
    /// Emit compact JSON with no optional whitespace. Avoids models padding
    /// output with unbounded whitespace.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_any_whitespace: bool,
}

impl StructuredOutputParams {
    /// Whether unlisted JSON object properties must be rejected.
    pub fn json_strict(&self) -> bool {
        self.strict != Some(false) || self.disable_additional_properties
    }

    pub fn validate(&self) -> Result<()> {
        let active = [
            self.json_schema.is_some(),
            self.json_object.is_some(),
            self.xml.is_some(),
            self.regex.is_some(),
            self.grammar.is_some(),
            self.lark.is_some(),
            self.choice.is_some(),
        ]
        .into_iter()
        .filter(|enabled| *enabled)
        .count();

        if active != 1 {
            return Err(CoreError::InvalidSamplingParams(
                "structured_outputs must set exactly one of json, json_object, xml, regex, grammar, lark, or choice"
                    .into(),
            ));
        }
        if self.json_object == Some(false) {
            return Err(CoreError::InvalidSamplingParams(
                "structured_outputs.json_object must be true when set".into(),
            ));
        }
        for (name, value) in [
            ("xml", self.xml.as_deref()),
            ("regex", self.regex.as_deref()),
            ("grammar", self.grammar.as_deref()),
            ("lark", self.lark.as_deref()),
        ] {
            if value.is_some_and(str::is_empty) {
                return Err(CoreError::InvalidSamplingParams(format!(
                    "structured_outputs.{name} must not be empty"
                )));
            }
            if value.is_some_and(|value| value.len() > 1_048_576) {
                return Err(CoreError::InvalidSamplingParams(format!(
                    "structured_outputs.{name} exceeds the 1 MiB limit"
                )));
            }
        }
        if self.xml_root.is_some() && self.xml.is_none() {
            return Err(CoreError::InvalidSamplingParams(
                "structured_outputs.xml_root requires structured_outputs.xml".into(),
            ));
        }
        if self.choice.as_ref().is_some_and(|choices| {
            choices.is_empty() || choices.iter().any(|choice| choice.is_empty())
        }) {
            return Err(CoreError::InvalidSamplingParams(
                "structured_outputs.choice must contain non-empty choices".into(),
            ));
        }
        if self.json_schema.as_ref().is_some_and(|schema| schema.to_string().len() > 1_048_576)
            || self
                .choice
                .as_ref()
                .is_some_and(|choices| choices.iter().map(String::len).sum::<usize>() > 1_048_576)
        {
            return Err(CoreError::InvalidSamplingParams(
                "structured output constraint exceeds the 1 MiB limit".into(),
            ));
        }
        Ok(())
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            n: 1,
            best_of: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            seed: None,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            max_tokens: Some(16),
            min_tokens: 0,
            logprobs: None,
            prompt_logprobs: None,
            detokenize: true,
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            include_stop_str_in_output: false,
            output_kind: OutputKind::Text,
            logit_bias: std::collections::HashMap::new(),
            allowed_token_ids: None,
            bad_words: Vec::new(),
            structured_outputs: None,
            skip_reading_prefix_cache: false,
            speculative_decoding: None,
            reasoning_budget: None,
            beam_search: None,
        }
    }
}

impl SamplingParams {
    /// Whether this request's sampling configuration is supported by exact
    /// greedy speculative verification.
    ///
    /// Current speculative verification checks each draft token against the
    /// target model's greedy next-token choice. Stochastic sampling
    /// (`temperature > 0.0 && top_k != 1`), multi-sequence sampling (`n > 1` or
    /// `best_of > 1`), structured outputs, and bad-word filtering are not
    /// preserved by greedy verification and must fall back to standard decode.
    pub fn supports_greedy_speculative_verification(&self) -> bool {
        let is_greedy = self.temperature <= 0.0 || self.top_k == 1;
        is_greedy
            && self.n == 1
            && self.best_of.is_none_or(|b| b <= 1)
            && self.structured_outputs.is_none()
            && self.beam_search.is_none()
            && self.bad_words.is_empty()
    }

    /// Return the active N-gram speculative config only when speculative decoding
    /// is enabled, uses a valid `"ngram"` proposer configuration, and the
    /// request's sampling mode is supported by greedy verification.
    pub fn speculative_ngram_config(&self) -> Option<&SpeculativeDecodingConfig> {
        let cfg = self.speculative_decoding.as_ref()?;
        if cfg.enabled
            && cfg.num_speculative_tokens > 0
            && cfg.proposer == "ngram"
            && cfg.min_ngram > 0
            && cfg.max_ngram >= cfg.min_ngram
            && self.supports_greedy_speculative_verification()
        {
            Some(cfg)
        } else {
            None
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.n == 0 {
            return Err(CoreError::InvalidSamplingParams("n must be >= 1".into()));
        }
        if self.temperature < 0.0 {
            return Err(CoreError::InvalidSamplingParams("temperature must be >= 0".into()));
        }
        if !(0.0..=2.0).contains(&self.presence_penalty) {
            return Err(CoreError::InvalidSamplingParams(
                "presence_penalty must be in [0, 2]".into(),
            ));
        }
        if !(0.0..=2.0).contains(&self.frequency_penalty) {
            return Err(CoreError::InvalidSamplingParams(
                "frequency_penalty must be in [0, 2]".into(),
            ));
        }
        if self.repetition_penalty <= 0.0 {
            return Err(CoreError::InvalidSamplingParams("repetition_penalty must be > 0".into()));
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(CoreError::InvalidSamplingParams("top_p must be in [0, 1]".into()));
        }
        if self.temperature == 0.0 && self.n > 1 {
            return Err(CoreError::InvalidSamplingParams(
                "n must be 1 when temperature is 0 (greedy)".into(),
            ));
        }
        if let Some(speculative) = &self.speculative_decoding {
            speculative.validate()?;
        }
        if let Some(beam) = &self.beam_search {
            beam.validate()?;
            if self.n != 1 {
                return Err(CoreError::InvalidSamplingParams("beam search requires n = 1".into()));
            }
            if self.best_of.is_some() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search cannot be combined with best_of".into(),
                ));
            }
            if !self.stop.is_empty() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search does not support string stop sequences; use stop_token_ids instead"
                        .into(),
                ));
            }
            if self.structured_outputs.is_some() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search cannot be combined with structured outputs".into(),
                ));
            }
            if self.speculative_decoding.as_ref().is_some_and(|config| config.enabled) {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search cannot be combined with speculative decoding".into(),
                ));
            }
            if self.max_tokens == Some(0) {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search requires max_tokens >= 1".into(),
                ));
            }
            if !self.bad_words.is_empty() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search does not support bad_words".into(),
                ));
            }
            if self.logprobs.is_some() || self.prompt_logprobs.is_some() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search does not support logprobs or prompt_logprobs".into(),
                ));
            }
            if self.reasoning_budget.is_some() {
                return Err(CoreError::InvalidSamplingParams(
                    "beam search cannot be combined with reasoning_budget".into(),
                ));
            }
        }
        if let Some(structured_outputs) = &self.structured_outputs {
            structured_outputs.validate()?;
            if self.speculative_decoding.as_ref().is_some_and(|config| config.enabled) {
                return Err(CoreError::InvalidSamplingParams(
                    "structured outputs cannot currently be combined with speculative decoding"
                        .into(),
                ));
            }
            if self.n != 1 {
                return Err(CoreError::InvalidSamplingParams(
                    "structured outputs currently require n = 1".into(),
                ));
            }
            if self.allowed_token_ids.is_some()
                || self.min_tokens > 0
                || self.ignore_eos
                || !self.stop.is_empty()
                || !self.stop_token_ids.is_empty()
            {
                return Err(CoreError::InvalidSamplingParams(
                    "structured outputs cannot be combined with allowed_token_ids, min_tokens, ignore_eos, or stop conditions"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: RequestId,
    pub prompt: Option<String>,
    pub token_ids: Option<Vec<u32>>,
    pub messages: Option<Vec<ChatMessage>>,
    pub sampling_params: SamplingParams,
    pub arrival_time: std::time::Instant,
    pub priority: i32,
    pub stream: bool,
    pub cache_salt: Option<String>,
    /// LoRA adapter to serve this request with, by id (as registered via
    /// `--lora-modules` or `/v1/load_lora_adapter`). `None` uses the base
    /// model weights unmodified.
    pub lora_adapter_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RequestStatus {
    Waiting,
    Running,
    WaitingForRemoteKV,
    Preempted,
    FinishedStopped,
    FinishedLength,
    FinishedAborted,
    FinishedError,
}

impl RequestStatus {
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            Self::FinishedStopped
                | Self::FinishedLength
                | Self::FinishedAborted
                | Self::FinishedError
        )
    }

    pub fn can_transition_to(self, next: RequestStatus) -> bool {
        matches!(
            (self, next),
            (Self::Waiting, Self::Running | Self::FinishedAborted)
                | (
                    Self::Running,
                    Self::Running
                        | Self::Waiting
                        | Self::Preempted
                        | Self::FinishedStopped
                        | Self::FinishedLength
                        | Self::FinishedAborted
                        | Self::FinishedError
                )
                | (Self::Preempted, Self::Waiting | Self::FinishedAborted)
                | (Self::WaitingForRemoteKV, Self::Running | Self::FinishedAborted)
        )
    }

    pub fn transition(self, next: RequestStatus) -> Result<RequestStatus> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(CoreError::InvalidStatusTransition {
                from: format!("{self:?}"),
                to: format!("{next:?}"),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- SamplingParams validation ---

    #[test]
    fn default_params_are_valid() {
        assert!(SamplingParams::default().validate().is_ok());
    }

    #[test]
    fn n_zero_rejected() {
        let p = SamplingParams { n: 0, ..Default::default() };
        let err = p.validate().unwrap_err();
        assert!(err.to_string().contains("n must be >= 1"));
    }

    #[test]
    fn negative_temperature_rejected() {
        let p = SamplingParams { temperature: -0.5, ..Default::default() };
        let err = p.validate().unwrap_err();
        assert!(err.to_string().contains("temperature must be >= 0"));
    }

    #[test]
    fn temperature_zero_ok() {
        let p = SamplingParams { temperature: 0.0, ..Default::default() };
        assert!(p.validate().is_ok());
    }

    #[test]
    fn temperature_zero_with_n_gt_1_rejected() {
        let p = SamplingParams { temperature: 0.0, n: 3, ..Default::default() };
        let err = p.validate().unwrap_err();
        assert!(err.to_string().contains("n must be 1 when temperature is 0"));
    }

    #[test]
    fn presence_penalty_out_of_range() {
        let p = SamplingParams { presence_penalty: 2.5, ..Default::default() };
        assert!(p.validate().unwrap_err().to_string().contains("presence_penalty"));

        let p = SamplingParams { presence_penalty: -0.1, ..Default::default() };
        assert!(p.validate().unwrap_err().to_string().contains("presence_penalty"));
    }

    #[test]
    fn frequency_penalty_out_of_range() {
        let p = SamplingParams { frequency_penalty: -1.0, ..Default::default() };
        assert!(p.validate().unwrap_err().to_string().contains("frequency_penalty"));
    }

    #[test]
    fn repetition_penalty_zero_rejected() {
        let p = SamplingParams { repetition_penalty: 0.0, ..Default::default() };
        assert!(p.validate().unwrap_err().to_string().contains("repetition_penalty"));
    }

    #[test]
    fn top_p_out_of_range() {
        let p = SamplingParams { top_p: 1.5, ..Default::default() };
        assert!(p.validate().unwrap_err().to_string().contains("top_p"));
    }

    #[test]
    fn sampling_params_serde_roundtrip() {
        let p = SamplingParams::default();
        let json = serde_json::to_string(&p).unwrap();
        let back: SamplingParams = serde_json::from_str(&json).unwrap();
        assert_eq!(p.n, back.n);
        assert_eq!(p.temperature, back.temperature);
        assert_eq!(p.top_p, back.top_p);
        assert_eq!(p.output_kind, back.output_kind);
    }

    #[test]
    fn sampling_params_with_all_fields_roundtrip() {
        let p = SamplingParams {
            n: 3,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.05,
            presence_penalty: 0.5,
            frequency_penalty: 0.3,
            repetition_penalty: 1.2,
            max_tokens: Some(512),
            min_tokens: 10,
            stop: vec!["\n".into(), "END".into()],
            stop_token_ids: vec![2, 50256],
            logprobs: Some(5),
            seed: Some(42),
            ..SamplingParams::default()
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: SamplingParams = serde_json::from_str(&json).unwrap();
        assert_eq!(back.n, 3);
        assert_eq!(back.stop.len(), 2);
        assert_eq!(back.seed, Some(42));
    }

    #[test]
    fn speculative_ngram_config_requires_greedy_and_valid_ngram_bounds() {
        let greedy = SamplingParams {
            temperature: 0.0,
            speculative_decoding: Some(SpeculativeDecodingConfig::default()),
            ..SamplingParams::default()
        };
        assert!(greedy.supports_greedy_speculative_verification());
        assert!(greedy.speculative_ngram_config().is_some());

        let top_k_1 = SamplingParams {
            temperature: 0.8,
            top_k: 1,
            speculative_decoding: Some(SpeculativeDecodingConfig::default()),
            ..SamplingParams::default()
        };
        assert!(top_k_1.supports_greedy_speculative_verification());
        assert!(top_k_1.speculative_ngram_config().is_some());

        // Stochastic sampling must fall back safely.
        let stochastic = SamplingParams {
            temperature: 0.7,
            top_k: -1,
            speculative_decoding: Some(SpeculativeDecodingConfig::default()),
            ..SamplingParams::default()
        };
        assert!(!stochastic.supports_greedy_speculative_verification());
        assert!(stochastic.speculative_ngram_config().is_none());

        // Invalid n-gram bounds must not reach NGramProposer::new.
        let bad_bounds = SamplingParams {
            temperature: 0.0,
            speculative_decoding: Some(SpeculativeDecodingConfig {
                min_ngram: 0,
                max_ngram: 2,
                ..SpeculativeDecodingConfig::default()
            }),
            ..SamplingParams::default()
        };
        assert!(bad_bounds.speculative_ngram_config().is_none());

        let inverted_bounds = SamplingParams {
            temperature: 0.0,
            speculative_decoding: Some(SpeculativeDecodingConfig {
                min_ngram: 4,
                max_ngram: 2,
                ..SpeculativeDecodingConfig::default()
            }),
            ..SamplingParams::default()
        };
        assert!(inverted_bounds.speculative_ngram_config().is_none());

        // Non-ngram proposer is not active on this path.
        let draft_model = SamplingParams {
            temperature: 0.0,
            speculative_decoding: Some(SpeculativeDecodingConfig {
                proposer: "draft_model".to_string(),
                ..SpeculativeDecodingConfig::default()
            }),
            ..SamplingParams::default()
        };
        assert!(draft_model.speculative_ngram_config().is_none());
    }

    #[test]
    fn speculative_decoding_validation_rejects_enabled_unsupported_proposers_and_bad_bounds() {
        let valid = SamplingParams {
            temperature: 0.0,
            speculative_decoding: Some(SpeculativeDecodingConfig::default()),
            ..SamplingParams::default()
        };
        assert!(valid.validate().is_ok());

        for unsupported in ["draft_model", "eagle", "dflash", "unknown"] {
            let enabled = SamplingParams {
                temperature: 0.0,
                speculative_decoding: Some(SpeculativeDecodingConfig {
                    proposer: unsupported.to_string(),
                    ..SpeculativeDecodingConfig::default()
                }),
                ..SamplingParams::default()
            };
            let err = enabled.validate().unwrap_err().to_string();
            assert!(err.contains("unsupported speculative decoding proposer"), "{err}");

            // Disabled configurations remain inert.
            let disabled = SamplingParams {
                temperature: 0.0,
                speculative_decoding: Some(SpeculativeDecodingConfig {
                    enabled: false,
                    proposer: unsupported.to_string(),
                    num_speculative_tokens: 0,
                    min_ngram: 5,
                    max_ngram: 1,
                }),
                ..SamplingParams::default()
            };
            assert!(disabled.validate().is_ok());
        }

        let zero_drafts = SpeculativeDecodingConfig {
            num_speculative_tokens: 0,
            ..SpeculativeDecodingConfig::default()
        };
        assert!(zero_drafts.validate().unwrap_err().to_string().contains("num_speculative_tokens"));

        let zero_min =
            SpeculativeDecodingConfig { min_ngram: 0, ..SpeculativeDecodingConfig::default() };
        assert!(zero_min.validate().unwrap_err().to_string().contains("min_ngram"));

        let inverted = SpeculativeDecodingConfig {
            min_ngram: 4,
            max_ngram: 2,
            ..SpeculativeDecodingConfig::default()
        };
        assert!(inverted.validate().unwrap_err().to_string().contains("max_ngram"));
    }

    #[test]
    fn beam_search_params_validation_and_serde_roundtrip() {
        for width in [0, 1, MAX_BEAM_WIDTH + 1] {
            let params = SamplingParams {
                beam_search: Some(BeamSearchParams {
                    beam_width: width,
                    ..BeamSearchParams::default()
                }),
                ..SamplingParams::default()
            };
            assert!(params.validate().unwrap_err().to_string().contains("beam_width"));
        }

        for penalty in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let params = SamplingParams {
                beam_search: Some(BeamSearchParams {
                    beam_width: 2,
                    length_penalty: penalty,
                    early_stopping: false,
                }),
                ..SamplingParams::default()
            };
            assert!(params.validate().unwrap_err().to_string().contains("length_penalty"));
        }

        let valid = SamplingParams {
            temperature: 0.0,
            beam_search: Some(BeamSearchParams {
                beam_width: 4,
                length_penalty: 1.25,
                early_stopping: true,
            }),
            ..SamplingParams::default()
        };
        assert!(valid.validate().is_ok());
        assert!(!valid.supports_greedy_speculative_verification());
        let json = serde_json::to_string(&valid).unwrap();
        let back: SamplingParams = serde_json::from_str(&json).unwrap();
        assert_eq!(back.beam_search, valid.beam_search);
    }

    #[test]
    fn beam_search_rejects_incompatible_sampling_modes() {
        let beam = Some(BeamSearchParams::default());
        let cases = [
            SamplingParams { n: 2, beam_search: beam.clone(), ..Default::default() },
            SamplingParams { best_of: Some(2), beam_search: beam.clone(), ..Default::default() },
            SamplingParams {
                stop: vec!["END".into()],
                beam_search: beam.clone(),
                ..Default::default()
            },
            SamplingParams {
                structured_outputs: Some(StructuredOutputParams {
                    json_object: Some(true),
                    ..Default::default()
                }),
                beam_search: beam.clone(),
                ..Default::default()
            },
            SamplingParams {
                speculative_decoding: Some(SpeculativeDecodingConfig::default()),
                beam_search: beam.clone(),
                ..Default::default()
            },
            SamplingParams { max_tokens: Some(0), beam_search: beam.clone(), ..Default::default() },
            SamplingParams {
                bad_words: vec!["bad".into()],
                beam_search: beam.clone(),
                ..Default::default()
            },
            SamplingParams { logprobs: Some(1), beam_search: beam.clone(), ..Default::default() },
            SamplingParams {
                reasoning_budget: Some(ReasoningBudget {
                    start_token_id: 1,
                    end_token_id: 2,
                    max_tokens: 4,
                }),
                beam_search: beam,
                ..Default::default()
            },
        ];
        for params in cases {
            assert!(params.validate().is_err(), "expected validation failure for {params:?}");
        }
    }

    // --- RequestStatus transitions ---

    #[test]
    fn finished_statuses() {
        assert!(RequestStatus::FinishedStopped.is_finished());
        assert!(RequestStatus::FinishedLength.is_finished());
        assert!(RequestStatus::FinishedAborted.is_finished());
        assert!(RequestStatus::FinishedError.is_finished());
        assert!(!RequestStatus::Waiting.is_finished());
        assert!(!RequestStatus::Running.is_finished());
        assert!(!RequestStatus::Preempted.is_finished());
    }

    #[test]
    fn waiting_to_running() {
        assert!(RequestStatus::Waiting.can_transition_to(RequestStatus::Running));
        assert_eq!(
            RequestStatus::Waiting.transition(RequestStatus::Running).unwrap(),
            RequestStatus::Running
        );
    }

    #[test]
    fn waiting_to_aborted() {
        assert!(RequestStatus::Waiting.can_transition_to(RequestStatus::FinishedAborted));
    }

    #[test]
    fn running_to_finished_stopped() {
        assert!(RequestStatus::Running.can_transition_to(RequestStatus::FinishedStopped));
    }

    #[test]
    fn running_to_finished_length() {
        assert!(RequestStatus::Running.can_transition_to(RequestStatus::FinishedLength));
    }

    #[test]
    fn running_to_finished_error() {
        assert!(RequestStatus::Running.can_transition_to(RequestStatus::FinishedError));
    }

    #[test]
    fn running_preempted_to_waiting() {
        assert!(RequestStatus::Running.can_transition_to(RequestStatus::Preempted));
        assert!(RequestStatus::Preempted.can_transition_to(RequestStatus::Waiting));
    }

    #[test]
    fn running_can_loop() {
        assert!(RequestStatus::Running.can_transition_to(RequestStatus::Running));
    }

    #[test]
    fn waiting_for_remote_kv_transitions() {
        assert!(RequestStatus::WaitingForRemoteKV.can_transition_to(RequestStatus::Running));
        assert!(
            RequestStatus::WaitingForRemoteKV.can_transition_to(RequestStatus::FinishedAborted)
        );
    }

    #[test]
    fn invalid_transitions_rejected() {
        // Cannot go from Waiting to FinishedStopped directly
        assert!(!RequestStatus::Waiting.can_transition_to(RequestStatus::FinishedStopped));
        assert!(RequestStatus::Waiting.transition(RequestStatus::FinishedStopped).is_err());

        // Cannot go from finished to anything
        for finished in [
            RequestStatus::FinishedStopped,
            RequestStatus::FinishedLength,
            RequestStatus::FinishedAborted,
            RequestStatus::FinishedError,
        ] {
            for target in [
                RequestStatus::Waiting,
                RequestStatus::Running,
                RequestStatus::Preempted,
                RequestStatus::WaitingForRemoteKV,
            ] {
                assert!(!finished.can_transition_to(target));
            }
        }
    }

    #[test]
    fn request_status_serde_roundtrip() {
        for status in [
            RequestStatus::Waiting,
            RequestStatus::Running,
            RequestStatus::WaitingForRemoteKV,
            RequestStatus::Preempted,
            RequestStatus::FinishedStopped,
            RequestStatus::FinishedLength,
            RequestStatus::FinishedAborted,
            RequestStatus::FinishedError,
        ] {
            let json = serde_json::to_string(&status).unwrap();
            let back: RequestStatus = serde_json::from_str(&json).unwrap();
            assert_eq!(status, back);
        }
    }

    // --- InferenceRequest ---

    #[test]
    fn inference_request_construction() {
        let req = InferenceRequest {
            request_id: RequestId::new(),
            prompt: Some("Hello world".into()),
            token_ids: None,
            messages: None,
            sampling_params: SamplingParams::default(),
            arrival_time: std::time::Instant::now(),
            priority: 0,
            stream: false,
            cache_salt: None,
            lora_adapter_id: None,
        };
        assert!(req.prompt.is_some());
        assert!(!req.stream);
        assert_eq!(req.priority, 0);
    }
}
