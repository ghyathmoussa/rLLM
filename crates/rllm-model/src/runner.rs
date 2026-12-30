#[cfg(feature = "candle-backend")]
use anyhow::{Context, Result};
#[cfg(feature = "candle-backend")]
use candle_core::Device;
#[cfg(feature = "candle-backend")]
use rllm_core::{
    config::{ModelConfig, QuantizationKind},
    dtype::DType as CoreDType,
};

#[cfg(feature = "candle-backend")]
use crate::deepseek::DeepseekForCausalLM;
#[cfg(feature = "candle-backend")]
use crate::hf_config;
#[cfg(feature = "candle-backend")]
use crate::llama::LlamaForCausalLM;
#[cfg(feature = "candle-backend")]
use crate::loader;
#[cfg(feature = "candle-backend")]
use crate::qwen::QwenForCausalLM;
#[cfg(feature = "candle-backend")]
use crate::registry::CausalLM;

/// Simple model runner for single-prompt greedy decode.
#[cfg(feature = "candle-backend")]
pub struct ModelRunner {
    model: Box<dyn CausalLM>,
    device: Device,
}

#[cfg(feature = "candle-backend")]
impl ModelRunner {
    /// Construct a `ModelRunner` around an existing `CausalLM` implementation.
    pub fn from_model(model: Box<dyn CausalLM>, device: Device) -> Self {
        Self { model, device }
    }

    /// Load a model from a local directory or Hugging Face model ID.
    pub fn from_model_ref(model_ref: &str) -> Result<Self> {
        let model_dir = loader::resolve_model_dir(model_ref)
            .with_context(|| format!("resolving model reference {model_ref}"))?;
        Self::from_dir_path_with_config(&model_dir, None)
    }

    /// Load a model from a reference while preserving server-side config overrides.
    pub fn from_model_ref_with_config(model_ref: &str, mut config: ModelConfig) -> Result<Self> {
        let model_dir = loader::resolve_model_dir(model_ref)
            .with_context(|| format!("resolving model reference {model_ref}"))?;
        config.model_id = model_dir.to_string_lossy().to_string();
        Self::from_dir_path_with_config(&model_dir, Some(config))
    }

    /// Load a model from a local directory.
    pub fn from_dir(model_dir: &str) -> Result<Self> {
        Self::from_dir_path_with_config(std::path::Path::new(model_dir), None)
    }

    fn from_dir_path_with_config(
        model_dir: &std::path::Path,
        config: Option<ModelConfig>,
    ) -> Result<Self> {
        let device = Self::select_default_device()?;
        Self::from_dir_path_with_device(model_dir, config, device)
    }

    /// Select the default execution device.
    ///
    /// On CUDA builds, prefer a non-default capture-capable CUDA stream
    /// (`Device::new_cuda_with_stream(0)`) so CUDA graph capture is supported
    /// without altering eager execution semantics; fall back to
    /// `Device::cuda_if_available(0)` if CUDA is unavailable on the host.
    fn select_default_device() -> Result<Device> {
        #[cfg(feature = "cuda")]
        {
            match Device::new_cuda_with_stream(0) {
                Ok(device) => return Ok(device),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "CUDA non-default stream unavailable; falling back to Device::cuda_if_available"
                    );
                }
            }
        }
        Device::cuda_if_available(0).map_err(|e| anyhow::anyhow!("device init: {e}"))
    }

    fn from_dir_path_with_device(
        model_dir: &std::path::Path,
        config: Option<ModelConfig>,
        device: Device,
    ) -> Result<Self> {
        let is_gguf = model_dir.is_file() && model_dir.extension().is_some_and(|ext| ext == "gguf");
        let gguf_file_path = if is_gguf {
            Some(model_dir.to_path_buf())
        } else if model_dir.is_dir() {
            let mut gguf_path = None;
            if let Ok(entries) = std::fs::read_dir(model_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() && path.extension().is_some_and(|ext| ext == "gguf") {
                        gguf_path = Some(path);
                        break;
                    }
                }
            }
            gguf_path
        } else {
            None
        };

        let (mut config, mut weight_map) = if let Some(ref path) = gguf_file_path {
            let config = match config {
                Some(config) => config,
                None => crate::gguf_loader::parse_gguf_config(path)
                    .context("parsing GGUF model config")?,
            };
            tracing::info!(
                model_path = %path.display(),
                architecture = %config.architecture,
                device = ?device,
                "loading GGUF model"
            );
            let weight_map = crate::gguf_loader::load_gguf_weights(path, &device)
                .context("loading GGUF weights")?;
            (config, weight_map)
        } else {
            let config = match config {
                Some(config) => config,
                None => {
                    let config_path = model_dir.join("config.json");
                    hf_config::parse_hf_config(&config_path).context("parsing model config")?
                }
            };

            let is_int8 =
                config.quantization.as_ref().is_some_and(|q| q.kind == QuantizationKind::Int8);
            let load_device = if is_int8 && matches!(device, Device::Cuda(_)) {
                tracing::info!(
                    model_dir = %model_dir.display(),
                    "INT8 quantization active — loading weights to CPU first to save GPU memory"
                );
                Some(&Device::Cpu)
            } else {
                None
            };

            tracing::info!(
                model_dir = %model_dir.display(),
                architecture = %config.architecture,
                device = ?device,
                load_to_cpu = load_device.is_some(),
                "loading model"
            );

            let (weight_map, _tied) =
                loader::load_weights_with_tied_detection(model_dir, &device, load_device)
                    .context("loading weights")?;
            (config, weight_map)
        };

        if matches!(device, Device::Cpu) {
            let promoted = loader::promote_cpu_weights_to_f32(&mut weight_map)
                .context("promoting CPU model weights to F32")?;
            if promoted > 0 {
                tracing::info!(
                    tensors = promoted,
                    "promoted F16/BF16 checkpoint weights to F32 for CPU inference"
                );
                config.dtype = CoreDType::F32;
            }
        }

        tracing::debug!(
            model_dir = %model_dir.display(),
            tensors = weight_map.weights.len(),
            quantized_tensors = weight_map.quantized.len(),
            gguf_tensors = weight_map.gguf_weights.len(),
            "model weights loaded into memory"
        );

        let model: Box<dyn CausalLM> = match config.architecture.as_str() {
            "LlamaForCausalLM" | "MistralForCausalLM" | "DeepseekForCausalLM" => {
                Box::new(LlamaForCausalLM::from_weights(config, weight_map)?)
            }
            "DeepseekV2ForCausalLM" | "DeepseekV3ForCausalLM" | "DeepseekR1ForCausalLM" => {
                let deepseek_config =
                    DeepseekForCausalLM::parse_config(&model_dir.join("config.json"))?;
                Box::new(DeepseekForCausalLM::from_weights(config, deepseek_config, weight_map)?)
            }
            "Qwen2ForCausalLM"
            | "Qwen2MoeForCausalLM"
            | "Qwen3ForCausalLM"
            | "Qwen3MoeForCausalLM" => {
                let qwen_config = if let Some(path) = gguf_file_path.as_deref() {
                    crate::qwen::QwenConfig::from_gguf(path, &config)?
                } else {
                    QwenForCausalLM::parse_config(&model_dir.join("config.json"))?
                };
                Box::new(QwenForCausalLM::from_weights(config, qwen_config, weight_map)?)
            }
            arch => anyhow::bail!("unsupported architecture: {arch}"),
        };

        Ok(Self { model, device })
    }

    pub fn config(&self) -> &ModelConfig {
        self.model.config()
    }

    pub fn quantized_layer_count(&self) -> usize {
        self.model.quantized_layer_count()
    }

    pub fn device_description(&self) -> String {
        format!("{:?}", self.device)
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self.device, Device::Cuda(_))
    }

    /// True when the model is loaded on a CUDA device backed by a non-default
    /// (capture-capable) CUDA stream.
    pub fn is_capture_capable_cuda_stream(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            match &self.device {
                Device::Cuda(cuda_dev) => !cuda_dev.cuda_stream().cu_stream().is_null(),
                _ => false,
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Run greedy generation on a tokenized prompt.
    pub fn generate(&self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        self.model.generate(prompt, max_tokens)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn forward(
        &self,
        input_ids: &candle_core::Tensor,
        positions: &[usize],
        kv_cache: &mut [Option<(candle_core::Tensor, candle_core::Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<candle_core::Tensor> {
        self.model.forward(input_ids, positions, kv_cache, lora)
    }

    /// Paged forward pass using global GPU KV cache and PagedAttention kernels.
    pub fn forward_paged(
        &self,
        input_ids: &candle_core::Tensor,
        positions: &[usize],
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        attn_meta: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<candle_core::Tensor> {
        self.model.forward_paged(input_ids, positions, gpu_kv_cache, attn_meta, lora)
    }

    /// Decode-only paged forward pass using pre-allocated, address-stable
    /// device buffers for `input_ids`, `positions`, and attention metadata.
    pub fn forward_paged_graph_decode(
        &self,
        input_ids: &candle_core::Tensor,
        positions_dev: &candle_core::Tensor,
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<candle_core::Tensor> {
        self.model.forward_paged_graph_decode(input_ids, positions_dev, gpu_kv_cache, device_meta)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    use std::sync::Mutex;

    use super::ModelRunner;

    #[cfg(feature = "cuda")]
    static CUDA_FIXTURE_LOCK: Mutex<()> = Mutex::new(());

    fn packed_safetensors_smoke(
        env_name: &str,
        expected_arch: &str,
        expected_packed: usize,
        generation_prompt: &[u32],
        expected_first_token: u32,
    ) -> anyhow::Result<()> {
        let path = std::env::var(env_name)?;
        let runner = ModelRunner::from_dir(&path)?;
        assert_eq!(runner.config().architecture, expected_arch);
        let packed = runner.quantized_layer_count();
        assert!(
            packed == expected_packed,
            "{} loaded {packed} packed linears; expected {expected_packed}",
            runner.config().architecture
        );
        let generated = runner.generate(&[1, 2], 3)?;
        assert_eq!(generated.len(), 3, "packed checkpoint failed a short CPU/GPU generation");
        let generated = runner.generate(generation_prompt, generation_prompt.len() + 1)?;
        assert_eq!(
            generated.get(generation_prompt.len()),
            Some(&expected_first_token),
            "packed checkpoint produced an unexpected first token"
        );
        eprintln!(
            "loaded {} from {path} on {} with {packed} packed linear layers",
            runner.config().architecture,
            runner.device_description(),
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn packed_safetensors_cuda_parity(
        env_name: &str,
        expected_arch: &str,
        expected_packed: usize,
        prompt: &[u32],
        expected_next: u32,
    ) -> anyhow::Result<()> {
        // A failed fixture must not fail the others: the lock guards no data.
        let _guard = CUDA_FIXTURE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        anyhow::ensure!(
            std::env::var("RLLM_REQUIRE_CUDA").as_deref() == Ok("1"),
            "set RLLM_REQUIRE_CUDA=1 for CUDA checkpoint parity tests"
        );
        let path = std::env::var(env_name)?;

        // Construct an explicit CUDA device. This cannot silently degrade to
        // CPU as Device::cuda_if_available can.
        let gpu_device = candle_core::Device::new_cuda(0)?;
        let gpu_runner =
            ModelRunner::from_dir_path_with_device(std::path::Path::new(&path), None, gpu_device)?;
        anyhow::ensure!(gpu_runner.is_cuda(), "checkpoint runner fell back from CUDA");
        assert_eq!(gpu_runner.config().architecture, expected_arch);
        assert_eq!(gpu_runner.quantized_layer_count(), expected_packed);

        let input =
            candle_core::Tensor::new(prompt, gpu_runner.device())?.reshape((1, prompt.len()))?;
        let positions = (0..prompt.len()).collect::<Vec<_>>();
        let mut gpu_cache = vec![None; gpu_runner.config().num_layers];
        let gpu_logits = gpu_runner.forward(&input, &positions, &mut gpu_cache, None)?;
        // The packed kernels accept F16 and BF16 activations; any other dtype
        // would silently test the dense fallback instead.
        assert!(matches!(gpu_logits.dtype(), candle_core::DType::F16 | candle_core::DType::BF16));
        let gpu_logits =
            gpu_logits.to_device(&candle_core::Device::Cpu)?.to_dtype(candle_core::DType::F32)?;
        let gpu_values = gpu_logits.flatten_all()?.to_vec1::<f32>()?;
        let generated = gpu_runner.generate(prompt, prompt.len() + 1)?;
        assert_eq!(generated.get(prompt.len()), Some(&expected_next));
        drop(gpu_runner);

        // Load an independent CPU instance after dropping the GPU instance so
        // the large checkpoint fixture uses only one resident model at a time.
        let cpu_runner = ModelRunner::from_dir_path_with_device(
            std::path::Path::new(&path),
            None,
            candle_core::Device::Cpu,
        )?;
        anyhow::ensure!(!cpu_runner.is_cuda());
        assert_eq!(cpu_runner.quantized_layer_count(), expected_packed);
        let input =
            candle_core::Tensor::new(prompt, cpu_runner.device())?.reshape((1, prompt.len()))?;
        let mut cpu_cache = vec![None; cpu_runner.config().num_layers];
        let cpu_logits = cpu_runner.forward(&input, &positions, &mut cpu_cache, None)?;
        let cpu_values = cpu_logits.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gpu_values.len(), cpu_values.len());
        let argmax = |row: &[f32]| {
            row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(token, _)| token)
        };
        let vocab = gpu_values.len() / prompt.len();
        for (position, (gpu, cpu)) in
            gpu_values.chunks(vocab).zip(cpu_values.chunks(vocab)).enumerate()
        {
            let max_error =
                gpu.iter().zip(cpu).map(|(gpu, cpu)| (gpu - cpu).abs()).fold(0.0f32, f32::max);
            eprintln!("{env_name} position {position}: max logit error {max_error:.4}");
            // F16 rounding dominates at the first token: on Qwen AWQ, dense F16
            // matmul without the packed kernel is off by 0.46 there (A100).
            let tolerance = if position == 0 { 0.5 } else { 0.2 };
            assert!(
                max_error < tolerance,
                "position {position}: CUDA vs CPU max logit error was {max_error}"
            );
            assert_eq!(argmax(gpu), argmax(cpu), "position {position}: top token differs");
        }
        let cpu_generated = cpu_runner.generate(prompt, prompt.len() + 1)?;
        assert_eq!(cpu_generated.get(prompt.len()), Some(&expected_next));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and local Qwen AWQ checkpoint"]
    fn qwen_awq_safetensors_cuda_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_cuda_parity(
            "RLLM16_QWEN_AWQ",
            "Qwen2ForCausalLM",
            168,
            &[785, 6722, 315, 9625, 374],
            12095,
        )
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and local Qwen GPTQ checkpoint"]
    fn qwen_gptq_safetensors_cuda_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_cuda_parity(
            "RLLM16_QWEN_GPTQ",
            "Qwen2ForCausalLM",
            168,
            &[785, 6722, 315, 9625, 374],
            12095,
        )
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and local TinyLlama AWQ checkpoint"]
    fn tinyllama_awq_safetensors_cuda_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_cuda_parity(
            "RLLM16_TINYLLAMA_AWQ",
            "LlamaForCausalLM",
            154,
            &[1, 450, 7483, 310, 3444, 338],
            3681,
        )
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and local TinyLlama GPTQ checkpoint"]
    fn tinyllama_gptq_safetensors_cuda_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_cuda_parity(
            "RLLM16_TINYLLAMA_GPTQ",
            "LlamaForCausalLM",
            154,
            &[1, 450, 7483, 310, 3444, 338],
            3681,
        )
    }

    /// Local SafeTensors integration fixture. Set RLLM16_QWEN_AWQ to the
    /// downloaded Qwen2.5-0.5B-Instruct-AWQ directory.
    #[test]
    #[ignore = "requires local Qwen AWQ checkpoint; set RLLM16_QWEN_AWQ"]
    fn qwen_awq_safetensors_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_smoke(
            "RLLM16_QWEN_AWQ",
            "Qwen2ForCausalLM",
            168,
            &[785, 6722, 315, 9625, 374],
            12095,
        )
    }

    /// Local SafeTensors integration fixture. Set RLLM16_QWEN_GPTQ to the
    /// downloaded Qwen2.5-0.5B-Instruct-GPTQ-Int4 directory.
    #[test]
    #[ignore = "requires local Qwen GPTQ checkpoint; set RLLM16_QWEN_GPTQ"]
    fn qwen_gptq_safetensors_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_smoke(
            "RLLM16_QWEN_GPTQ",
            "Qwen2ForCausalLM",
            168,
            &[785, 6722, 315, 9625, 374],
            12095,
        )
    }

    /// Local SafeTensors integration fixture. The TinyLlama GPTQ checkpoint
    /// uses `desc_act` and a per-input-channel `g_idx` tensor.
    #[test]
    #[ignore = "requires local TinyLlama GPTQ checkpoint; set RLLM16_TINYLLAMA_GPTQ"]
    fn tinyllama_gptq_safetensors_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_smoke(
            "RLLM16_TINYLLAMA_GPTQ",
            "LlamaForCausalLM",
            154,
            &[1, 450, 7483, 310, 3444, 338],
            3681,
        )
    }

    /// Local SafeTensors integration fixture for the TinyLlama AWQ layout.
    #[test]
    #[ignore = "requires local TinyLlama AWQ checkpoint; set RLLM16_TINYLLAMA_AWQ"]
    fn tinyllama_awq_safetensors_checkpoint() -> anyhow::Result<()> {
        packed_safetensors_smoke(
            "RLLM16_TINYLLAMA_AWQ",
            "LlamaForCausalLM",
            154,
            &[1, 450, 7483, 310, 3444, 338],
            3681,
        )
    }

    /// Opt-in real-model smoke test. Set RLLM_QWEN_GGUF to a Qwen2 or
    /// Qwen3 dense or MoE GGUF file and run with --features cuda -- --ignored.
    #[test]
    #[ignore = "requires a local Qwen GGUF checkpoint and CUDA GPU"]
    fn qwen_gguf_cuda_smoke() -> anyhow::Result<()> {
        let path = std::env::var("RLLM_QWEN_GGUF")?;
        let runner = ModelRunner::from_dir(&path)?;
        assert!(runner.is_cuda(), "GGUF smoke test must execute on CUDA");
        assert!(matches!(
            runner.config().architecture.as_str(),
            "Qwen2ForCausalLM" | "Qwen2MoeForCausalLM" | "Qwen3ForCausalLM" | "Qwen3MoeForCausalLM"
        ));
        assert!(runner.quantized_layer_count() > 0);
        eprintln!(
            "loaded {} on {} with {} quantized linear layers",
            runner.config().architecture,
            runner.device_description(),
            runner.quantized_layer_count()
        );
        let output = runner.generate(&[0], 2)?;
        assert_eq!(output.len(), 2);
        Ok(())
    }

    #[test]
    fn model_runner_placeholder() {
        // ModelRunner requires actual model files to instantiate.
        // Integration tests with real models are in the examples directory.
    }
}
