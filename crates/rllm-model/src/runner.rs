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

        // Precision the checkpoint declares for itself; `config` may override it.
        let checkpoint_dtype = match &gguf_file_path {
            Some(path) => crate::gguf_loader::parse_gguf_config(path),
            None => hf_config::parse_hf_config(&model_dir.join("config.json")),
        }
        .ok()
        .map(|config| config.dtype);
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
        } else if let Some(dtype) = checkpoint_dtype.filter(|&dtype| dtype != config.dtype) {
            // The caller asked for another precision than the checkpoint's own.
            let target = match config.dtype {
                CoreDType::F16 => Some(candle_core::DType::F16),
                CoreDType::BF16 => Some(candle_core::DType::BF16),
                CoreDType::F32 => Some(candle_core::DType::F32),
                _ => None,
            };
            match target {
                Some(target)
                    if config.quantization.is_none() && weight_map.quantized.is_empty() =>
                {
                    let converted = loader::convert_float_weights(&mut weight_map, target)
                        .context("converting model weights to the requested dtype")?;
                    tracing::info!(tensors = converted, dtype = ?target, "converted model weights");
                }
                _ => {
                    tracing::warn!(
                        requested = ?config.dtype,
                        checkpoint = ?dtype,
                        "the requested dtype does not apply to quantized weights; \
                         keeping the checkpoint's"
                    );
                    config.dtype = dtype;
                }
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
                let deepseek_config = if let Some(path) = gguf_file_path.as_deref() {
                    crate::deepseek_gguf::config_from_gguf(path, &config)?
                } else {
                    DeepseekForCausalLM::parse_config(&model_dir.join("config.json"))?
                };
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

    /// Expected results from an independent implementation of the same file.
    #[cfg(feature = "cuda")]
    struct CheckpointReference {
        env_name: &'static str,
        architecture: &'static str,
        prompt: &'static [u32],
        /// Greedy continuation of `prompt`.
        tokens: &'static [u32],
        /// Highest logit at the last prompt position.
        top_logit: f32,
        /// Allowed difference from `top_logit`.
        reference_tolerance: f32,
        /// Allowed CUDA vs CPU difference at the last prompt position.
        device_tolerance: f32,
    }

    /// Compare CUDA and CPU execution of one checkpoint with each other and
    /// with an external reference.
    #[cfg(feature = "cuda")]
    fn checkpoint_reference_parity(reference: &CheckpointReference) -> anyhow::Result<()> {
        use candle_core::{DType, Device, Tensor};

        let _guard = CUDA_FIXTURE_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let env_name = reference.env_name;
        anyhow::ensure!(
            std::env::var("RLLM_REQUIRE_CUDA").as_deref() == Ok("1"),
            "set RLLM_REQUIRE_CUDA=1 for CUDA checkpoint parity tests"
        );
        let path = std::env::var(env_name).map_err(|_| anyhow::anyhow!("{env_name} is unset"))?;
        let prompt = reference.prompt;
        let run = |device: Device| -> anyhow::Result<Vec<f32>> {
            let name = if device.is_cuda() { "CUDA" } else { "CPU" };
            let runner =
                ModelRunner::from_dir_path_with_device(std::path::Path::new(&path), None, device)?;
            assert_eq!(runner.config().architecture, reference.architecture);
            let input = Tensor::new(prompt, runner.device())?.reshape((1, prompt.len()))?;
            let positions = (0..prompt.len()).collect::<Vec<_>>();
            let mut cache = vec![None; runner.config().num_layers];
            let logits = runner
                .forward(&input, &positions, &mut cache, None)?
                .narrow(1, prompt.len() - 1, 1)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let generated = runner.generate(prompt, prompt.len() + reference.tokens.len())?;
            let generated = &generated[prompt.len()..];
            eprintln!(
                "{env_name} {name}: {} quantized linears, top logit {top:.4} (reference {:.4}), \
                 tokens {generated:?}",
                runner.quantized_layer_count(),
                reference.top_logit
            );
            assert!(
                (top - reference.top_logit).abs() < reference.reference_tolerance,
                "{name} top logit {top} differs from reference {}",
                reference.top_logit
            );
            assert_eq!(generated, reference.tokens, "{name} tokens differ from the reference");
            Ok(logits)
        };
        let gpu = run(Device::new_cuda(0)?)?;
        let cpu = run(Device::Cpu)?;
        assert_eq!(gpu.len(), cpu.len());
        let max_error = gpu.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("{env_name}: max CUDA vs CPU logit error {max_error:.4}");
        assert!(
            max_error < reference.device_tolerance,
            "CUDA vs CPU max logit error was {max_error}"
        );
        Ok(())
    }

    /// Qwen3-0.6B with Qwen's documented YaRN `rope_scaling` (factor 4,
    /// original context 32768). Reference: Transformers, F32.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_QWEN3_YARN"]
    fn qwen3_yarn_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_QWEN3_YARN",
            architecture: "Qwen3ForCausalLM",
            prompt: &[785, 6722, 315, 9625, 374],
            tokens: &[12095, 13, 576, 6722, 315, 15344, 374, 21718],
            top_logit: 16.3834,
            reference_tolerance: 0.3,
            device_tolerance: 0.5,
        })
    }

    /// Qwen2.5-0.5B-Instruct with the same YaRN settings. Reference:
    /// Transformers, F32.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_QWEN25_YARN"]
    fn qwen25_yarn_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_QWEN25_YARN",
            architecture: "Qwen2ForCausalLM",
            prompt: &[785, 6722, 315, 9625, 374],
            tokens: &[12095, 13, 1084, 374, 279, 7772, 3283, 304],
            top_logit: 17.0564,
            reference_tolerance: 0.3,
            device_tolerance: 0.5,
        })
    }

    /// DeepSeek-R1-0528-Qwen3-8B Q4_K_M: a GGUF file whose own metadata
    /// requests YaRN. Reference: Transformers, F32, on the dequantized GGUF
    /// weights with the same YaRN settings.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_QWEN3_YARN_GGUF"]
    fn qwen3_yarn_gguf_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_QWEN3_YARN_GGUF",
            architecture: "Qwen3ForCausalLM",
            // "One, two, three, four, five, six,"
            prompt: &[3966, 11, 1378, 11, 2326, 11, 3040, 11, 4236, 11, 4743, 11],
            tokens: &[8094, 11, 8063, 11, 11627, 11],
            top_logit: 34.005,
            reference_tolerance: 1.0,
            // Dequantized, rLLM matches Transformers exactly here. Candle's CPU
            // and CUDA quantized kernels each deviate by about 2 over the
            // vocabulary (2.17 and 1.91), and by 2.57 from each other.
            device_tolerance: 3.0,
        })
    }

    /// Qwen2.5-0.5B-Instruct Q4_K_M. Its 896-wide rows need zeroed padding in
    /// Candle's batched CUDA kernels, which run above eight tokens. Reference:
    /// Transformers, F32, on the dequantized GGUF weights.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_QWEN25_GGUF"]
    fn qwen25_gguf_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_QWEN25_GGUF",
            architecture: "Qwen2ForCausalLM",
            prompt: &[3966, 11, 1378, 11, 2326, 11, 3040, 11, 4236, 11, 4743, 11],
            tokens: &[8094, 11, 8063, 11, 11627, 11],
            top_logit: 19.956,
            reference_tolerance: 1.0,
            device_tolerance: 1.5,
        })
    }

    /// DeepSeek-V2-Lite-Chat Q4_K_M: softmax routing, combined `attn_kv_b`.
    /// Reference: llama.cpp.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_DEEPSEEK_V2_GGUF"]
    fn deepseek_v2_gguf_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_DEEPSEEK_V2_GGUF",
            architecture: "DeepseekV2ForCausalLM",
            prompt: &[100000, 549, 6077, 280, 7239, 317],
            tokens: &[8913, 13, 185, 185, 549, 6269, 4706, 317],
            top_logit: 27.1886,
            reference_tolerance: 1.0,
            // Quantized activations differ between Candle's CPU and CUDA
            // kernels: about 1.3 at most over the vocabulary on an A100, while CUDA
            // is within 0.49 of its own dequantized F16 result.
            device_tolerance: 1.5,
        })
    }

    /// Moonlight-16B-A3B Q4_K_M: DeepSeek V3 sigmoid routing with correction
    /// bias, split `attn_k_b`/`attn_v_b`. Reference: llama.cpp.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and RLLM19_DEEPSEEK_V3_GGUF"]
    fn deepseek_v3_gguf_cuda_checkpoint() -> anyhow::Result<()> {
        checkpoint_reference_parity(&CheckpointReference {
            env_name: "RLLM19_DEEPSEEK_V3_GGUF",
            architecture: "DeepseekV3ForCausalLM",
            prompt: &[1008, 10484, 318, 15383, 387],
            // The next llama.cpp step is a tie (16.69 vs 16.67).
            tokens: &[17374],
            top_logit: 15.1285,
            reference_tolerance: 1.0,
            device_tolerance: 1.0,
        })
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
