pub mod beam_search;
pub mod logits;
pub mod logprobs;
pub mod sampler;
pub mod speculative;
#[cfg(feature = "structured")]
pub mod structured;
pub mod xsd;

pub use beam_search::{
    Beam, BeamFinishReason, BeamSearch, BeamSearchConfig, BeamSearchError, BeamSearchStep,
};
pub use sampler::{Sampler, SamplingInput, SamplingOutput};
pub use speculative::{
    DraftModelProposer, DraftProposal, EagleProposer, NGramProposer, SpeculativeProposer,
    SpeculativeState, SpeculativeVerification, accept_matching_prefix, verify_speculative_drafts,
};
#[cfg(feature = "structured")]
pub use structured::{
    StructuredOutputManager, validate_structured_output, validate_structured_output_with,
};
