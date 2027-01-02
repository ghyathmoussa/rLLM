pub mod gptq;
pub mod hf_config;
pub mod loader;
pub mod quantize;
pub mod registry;

#[cfg(feature = "candle-backend")]
pub mod deepseek;
#[cfg(feature = "candle-backend")]
pub mod deepseek_gguf;
#[cfg(feature = "candle-backend")]
pub mod deepseek_v3;
#[cfg(feature = "candle-backend")]
pub mod gguf_loader;
#[cfg(feature = "candle-backend")]
pub mod layers;
#[cfg(feature = "candle-backend")]
pub mod llama;
#[cfg(feature = "candle-backend")]
pub mod lora;
#[cfg(all(feature = "candle-backend", has_cuda))]
mod paged_read;
#[cfg(feature = "candle-backend")]
pub mod qwen;
#[cfg(feature = "candle-backend")]
pub mod rope;
#[cfg(feature = "candle-backend")]
pub mod runner;

#[cfg(feature = "candle-backend")]
pub use llama::LlamaForCausalLM;
#[cfg(feature = "candle-backend")]
pub use qwen::QwenForCausalLM;
pub use registry::{CausalLM, Model};
#[cfg(feature = "candle-backend")]
pub use runner::ModelRunner;
