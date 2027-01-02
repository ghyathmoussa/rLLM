#[cfg(feature = "candle-backend")]
use anyhow::{Context, Result};
#[cfg(feature = "candle-backend")]
use candle_core::{D, DType, Device, Tensor};
#[cfg(feature = "candle-backend")]
use rllm_core::config::ModelConfig;
#[cfg(feature = "candle-backend")]
use rllm_quant::{WeightSource, factory_from_config};

#[cfg(feature = "candle-backend")]
use crate::gptq::GptqCalibration;
#[cfg(feature = "candle-backend")]
use crate::layers::{
    Linear, LlamaAttention, LlamaDecoderLayer, LlamaMLP, RmsNorm, causal_mask, repeat_kv,
};
#[cfg(feature = "candle-backend")]
use crate::loader::{WeightMap, validate_quantized_checkpoint};
#[cfg(feature = "candle-backend")]
use crate::registry::{CausalLM, Model};
#[cfg(feature = "candle-backend")]
use crate::rope::RotaryEmbedding;

#[cfg(feature = "candle-backend")]
pub struct LlamaForCausalLM {
    model: LlamaModel,
    config: ModelConfig,
}

#[cfg(feature = "candle-backend")]
impl LlamaForCausalLM {
    pub fn factory(_config: &ModelConfig) -> Result<Box<dyn CausalLM>> {
        anyhow::bail!(
            "LlamaForCausalLM::factory requires a loaded model. \
             Use LlamaForCausalLM::from_weights() instead."
        );
    }

    pub fn from_weights(config: ModelConfig, weights: WeightMap) -> Result<Self> {
        let device = weights.device.clone();
        let model = LlamaModel::new(&config, weights, &device)
            .context("building Llama model from weights")?;

        Ok(Self { model, config })
    }

    pub fn device(&self) -> &Device {
        self.model.device()
    }

    pub fn collect_gptq_calibrations(
        &self,
        calibration_token_batches: &[Vec<u32>],
        include_lm_head: bool,
    ) -> Result<std::collections::BTreeMap<String, GptqCalibration>> {
        let mut calibrations = std::collections::BTreeMap::new();
        for token_ids in calibration_token_batches {
            if token_ids.is_empty() {
                continue;
            }
            let input_ids = Tensor::new(token_ids.clone(), self.device())
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .reshape((1, token_ids.len()))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let positions: Vec<usize> = (0..token_ids.len()).collect();
            self.model.collect_gptq_calibrations(
                &input_ids,
                &positions,
                include_lm_head,
                &mut calibrations,
            )?;
        }
        Ok(calibrations)
    }
}

#[cfg(feature = "candle-backend")]
impl Model for LlamaForCausalLM {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn quantized_layer_count(&self) -> usize {
        self.model.quantized_layer_count
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let hidden = self.model.forward(input_ids, positions, kv_cache, lora)?;
        let logits = self.model.lm_head.forward(&hidden).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(logits)
    }

    fn forward_paged(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        attn_meta: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let hidden =
            self.model.forward_paged(input_ids, positions, gpu_kv_cache, attn_meta, lora)?;
        let hidden = crate::layers::select_logit_positions(hidden, attn_meta)?;
        let logits = self.model.lm_head.forward(&hidden).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(logits)
    }

    fn forward_paged_graph_decode(
        &self,
        input_ids: &Tensor,
        positions_dev: &Tensor,
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<Tensor> {
        let hidden = self.model.forward_paged_graph_decode(
            input_ids,
            positions_dev,
            gpu_kv_cache,
            device_meta,
        )?;
        let logits = self.model.lm_head.forward(&hidden).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(logits)
    }
}

#[cfg(feature = "candle-backend")]
impl CausalLM for LlamaForCausalLM {
    fn generate(&self, prompt: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        let device = self.device();

        // Prefill
        let input_ids = Tensor::new(prompt.to_vec(), device)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .reshape((1, prompt.len()))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let positions: Vec<usize> = (0..prompt.len()).collect();
        let mut kv_cache = vec![None; self.config.num_layers];

        let logits = self.forward(&input_ids, &positions, &mut kv_cache, None)?;
        let seq_len = logits.dim(D::Minus2).map_err(|e| anyhow::anyhow!("{e}"))?;
        let last_logits =
            logits.narrow(D::Minus2, seq_len - 1, 1).map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut tokens = prompt.to_vec();
        let mut next_token = argmax(&last_logits)?;

        if tokens.len() >= max_tokens {
            return Ok(tokens);
        }
        tokens.push(next_token);

        // Decode loop
        let num_decode_steps = max_tokens.saturating_sub(tokens.len());
        for _step in 0..num_decode_steps {
            let input_ids = Tensor::new(&[next_token], device)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .reshape((1, 1))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let pos = tokens.len() - 1;

            let logits = self.forward(&input_ids, &[pos], &mut kv_cache, None)?;
            next_token = argmax(&logits)?;
            tokens.push(next_token);
        }

        Ok(tokens)
    }
}

#[cfg(feature = "candle-backend")]
fn argmax(logits: &Tensor) -> Result<u32> {
    let (batch, seq, vocab) = logits.dims3().map_err(|e| anyhow::anyhow!("{e}"))?;
    let flat = logits
        .reshape((batch * seq, vocab))
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .to_dtype(candle_core::DType::F32)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let vals = flat.to_vec2::<f32>().map_err(|e| anyhow::anyhow!("{e}"))?;
    let best = vals[0]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);
    Ok(best)
}

// ── LlamaModel (transformer backbone, no LM head) ───────────────────────

#[cfg(feature = "candle-backend")]
pub struct LlamaModel {
    embed_tokens: Linear,
    layers: Vec<LlamaDecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    rope: RotaryEmbedding,
    #[allow(dead_code)]
    config: ModelConfig,
    device: Device,
    pub quantized_layer_count: usize,
}

#[cfg(feature = "candle-backend")]
pub(crate) fn load_linear(
    prefix: &str,
    weights: &mut WeightMap,
    config: &ModelConfig,
    _device: &Device,
) -> Result<Linear> {
    let packed_kind = config.quantization.as_ref().is_some_and(|q| {
        matches!(
            q.kind,
            rllm_core::config::QuantizationKind::GPTQ | rllm_core::config::QuantizationKind::AWQ
        )
    });
    if packed_kind {
        let packed_keys =
            ["qweight", "qzeros", "scales", "g_idx"].map(|suffix| format!("{prefix}.{suffix}"));
        let has_any_packed = packed_keys.iter().any(|key| weights.weights.contains_key(key));
        if has_any_packed {
            anyhow::ensure!(
                !weights.weights.contains_key(&format!("{prefix}.weight")),
                "{prefix}: ambiguous dense weight and packed GPTQ/AWQ tensors"
            );
            anyhow::ensure!(
                weights.weights.contains_key(&packed_keys[0]),
                "{prefix}: packed GPTQ/AWQ tensors are incomplete (missing qweight)"
            );
            let factory =
                factory_from_config(config.quantization.as_ref(), weights.quant_schema.as_ref())?;
            let mut source = WeightSource::new(&mut weights.weights, &mut weights.quantized)
                .with_gguf(&mut weights.gguf_weights);
            let method = factory
                .build_linear(prefix, &mut source)
                .with_context(|| format!("building packed GPTQ/AWQ linear {prefix}"))?;
            return Ok(Linear::from_method(method));
        }

        // GPTQ/AWQ checkpoints can intentionally retain a dense projection
        // (for example lm_head when excluded from quantization). A missing
        // projection is still an error and is never replaced by a fake dense
        // weight or an unquantized method.
        if let Some(weight) = weights.weights.remove(&format!("{prefix}.weight")) {
            return Ok(Linear::new(weight));
        }
        anyhow::bail!("{prefix}: missing packed qweight and dense weight");
    }

    // GGUF files can keep individual projections in F32/F16/BF16.
    let is_gguf = config
        .quantization
        .as_ref()
        .is_some_and(|q| q.kind == rllm_core::config::QuantizationKind::Gguf);
    let weight_name = format!("{prefix}.weight");
    if is_gguf
        && !weights.gguf_weights.contains_key(&weight_name)
        && let Some(weight) = weights.weights.remove(&weight_name)
    {
        return Ok(Linear::new(weight));
    }

    let quant_factory =
        factory_from_config(config.quantization.as_ref(), weights.quant_schema.as_ref())?;
    let mut source = WeightSource::new(&mut weights.weights, &mut weights.quantized)
        .with_gguf(&mut weights.gguf_weights);
    let method = quant_factory.build_linear(prefix, &mut source)?;
    Ok(Linear::from_method(method))
}

#[cfg(feature = "candle-backend")]
pub(crate) fn validate_linear_shape(
    prefix: &str,
    linear: &Linear,
    expected_out: usize,
    expected_in: usize,
) -> Result<()> {
    let actual_in = linear.in_features().map_err(|error| anyhow::anyhow!("{error}"))?;
    let actual_out = linear.out_features().map_err(|error| anyhow::anyhow!("{error}"))?;
    anyhow::ensure!(
        (actual_out, actual_in) == (expected_out, expected_in),
        "{prefix}: projection shape [{actual_out}, {actual_in}] does not match model config [{expected_out}, {expected_in}]"
    );
    Ok(())
}

#[cfg(feature = "candle-backend")]
impl LlamaModel {
    pub fn new(config: &ModelConfig, mut weights: WeightMap, device: &Device) -> Result<Self> {
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let hidden_size = config.hidden_size;

        let _quant_factory =
            factory_from_config(config.quantization.as_ref(), weights.quant_schema.as_ref())
                .context("building quantization method factory")?;

        // When INT8 quantization is active, weights may have been loaded to CPU
        // to avoid allocating full BF16 tensors on GPU.  Non-quantized tensors
        // (embeddings, layernorms) must be moved to the target device before use.
        let to_device = |t: Tensor| -> candle_core::Result<Tensor> {
            if t.device().is_cpu() && !device.is_cpu() { t.to_device(device) } else { Ok(t) }
        };

        // Embedding
        let embed_weight = weights
            .weights
            .remove("model.embed_tokens.weight")
            .ok_or_else(|| anyhow::anyhow!("missing model.embed_tokens.weight"))?;
        let embed_weight = to_device(embed_weight).map_err(|e| anyhow::anyhow!("{e}"))?;
        let embed_tokens = Linear::new(embed_weight);

        // LM head - may be tied with embedding
        let lm_head = if weights.weights.contains_key("lm_head.qweight")
            || weights.weights.contains_key("lm_head.weight")
        {
            load_linear("lm_head", &mut weights, config, device)?
        } else {
            tracing::info!("lm_head is tied with embed_tokens, reusing embedding weight");
            Linear::new(embed_tokens.weight()?.clone())
        };
        validate_linear_shape("lm_head", &lm_head, config.vocab_size, hidden_size)?;

        let rms_norm_eps = 1e-6;

        // Build decoder layers
        let mut layers = Vec::with_capacity(config.num_layers);
        let mut quantized_linears = usize::from(lm_head.is_quantized());
        let mut unquantized_linears = usize::from(!lm_head.is_quantized());
        for i in 0..config.num_layers {
            let prefix = format!("model.layers.{i}");

            let q_proj =
                load_linear(&format!("{prefix}.self_attn.q_proj"), &mut weights, config, device)?;
            let k_proj =
                load_linear(&format!("{prefix}.self_attn.k_proj"), &mut weights, config, device)?;
            let v_proj =
                load_linear(&format!("{prefix}.self_attn.v_proj"), &mut weights, config, device)?;
            let o_proj =
                load_linear(&format!("{prefix}.self_attn.o_proj"), &mut weights, config, device)?;
            let attention_width = num_heads * head_dim;
            let kv_width = num_kv_heads * head_dim;
            validate_linear_shape(
                &format!("{prefix}.self_attn.q_proj"),
                &q_proj,
                attention_width,
                hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.k_proj"),
                &k_proj,
                kv_width,
                hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.v_proj"),
                &v_proj,
                kv_width,
                hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.self_attn.o_proj"),
                &o_proj,
                hidden_size,
                attention_width,
            )?;

            let attn = LlamaAttention::new(
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                num_heads,
                num_kv_heads,
                head_dim,
            );

            let gate_proj =
                load_linear(&format!("{prefix}.mlp.gate_proj"), &mut weights, config, device)?;
            let up_proj =
                load_linear(&format!("{prefix}.mlp.up_proj"), &mut weights, config, device)?;
            let down_proj =
                load_linear(&format!("{prefix}.mlp.down_proj"), &mut weights, config, device)?;
            validate_linear_shape(
                &format!("{prefix}.mlp.gate_proj"),
                &gate_proj,
                config.intermediate_size,
                hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.mlp.up_proj"),
                &up_proj,
                config.intermediate_size,
                hidden_size,
            )?;
            validate_linear_shape(
                &format!("{prefix}.mlp.down_proj"),
                &down_proj,
                hidden_size,
                config.intermediate_size,
            )?;
            let mlp = LlamaMLP::new(gate_proj, up_proj, down_proj);

            let linears = [
                attn.q_proj(),
                attn.k_proj(),
                attn.v_proj(),
                attn.o_proj(),
                mlp.gate_proj(),
                mlp.up_proj(),
                mlp.down_proj(),
            ];
            for lin in linears {
                if lin.is_quantized() {
                    quantized_linears += 1;
                } else {
                    unquantized_linears += 1;
                }
            }

            let input_ln_w = weights
                .weights
                .remove(&format!("{prefix}.input_layernorm.weight"))
                .ok_or_else(|| anyhow::anyhow!("missing {prefix}.input_layernorm.weight"))?;
            let input_ln_w = to_device(input_ln_w).map_err(|e| anyhow::anyhow!("{e}"))?;
            let post_attn_ln_w = weights
                .weights
                .remove(&format!("{prefix}.post_attention_layernorm.weight"))
                .ok_or_else(|| {
                    anyhow::anyhow!("missing {prefix}.post_attention_layernorm.weight")
                })?;
            let post_attn_ln_w = to_device(post_attn_ln_w).map_err(|e| anyhow::anyhow!("{e}"))?;

            layers.push(LlamaDecoderLayer::new(
                attn,
                mlp,
                RmsNorm::new(input_ln_w, rms_norm_eps),
                RmsNorm::new(post_attn_ln_w, rms_norm_eps),
            ));
        }

        // Final norm
        let final_norm_w = weights
            .weights
            .remove("model.norm.weight")
            .ok_or_else(|| anyhow::anyhow!("missing model.norm.weight"))?;
        let final_norm_w = to_device(final_norm_w).map_err(|e| anyhow::anyhow!("{e}"))?;
        let norm = RmsNorm::new(final_norm_w, rms_norm_eps);

        // Release any remaining weight allocations before building the model.
        // After this point, only the tensors inside layers/norm/embed/lm_head
        // should be alive.  Log unconsumed names as a diagnostic.
        validate_quantized_checkpoint(config, quantized_linears, &weights)?;
        weights.shrink_to_fit();
        if !weights.is_empty() {
            tracing::warn!(
                unconsumed = ?weights.unconsumed_names(),
                "some weights were not consumed during model construction"
            );
        }
        // Log if we performed CPU→GPU transfer for non-quantized weights
        // (happens when INT8 quantization is active with CUDA).
        let is_int8 = config
            .quantization
            .as_ref()
            .is_some_and(|q| q.kind == rllm_core::config::QuantizationKind::Int8);
        if is_int8 && !device.is_cpu() {
            tracing::info!(
                "transferred non-quantized weights from CPU to GPU after INT8 quantization"
            );
        }

        // Log quantization mode, bits, and strategy at startup.
        if let Some(ref q) = config.quantization {
            let strategy = weights
                .quant_schema
                .as_ref()
                .and_then(|s| s.weight_strategy.clone())
                .unwrap_or_else(|| "channel".to_string());
            tracing::info!(
                kind = ?q.kind,
                bits = ?q.bits,
                strategy = %strategy,
                "Quantization configured at startup"
            );
        } else {
            tracing::info!("Quantization not configured at startup (running in full precision)");
        }

        drop(weights);

        // Rotary embeddings
        let rope = RotaryEmbedding::new(head_dim, config.max_model_len, config.rope_theta, device)
            .map_err(|e| anyhow::anyhow!("creating rotary embeddings: {e}"))?;

        tracing::info!(
            "LlamaModel: {} layers, {} heads ({} KV heads), head_dim={}, hidden={}, vocab={}",
            config.num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            config.vocab_size,
        );
        tracing::info!(
            quantized_linears,
            unquantized_linears,
            embed_tokens_quantized = false,
            lm_head_quantized = lm_head.is_quantized(),
            "Llama quantization summary"
        );

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            rope,
            config: config.clone(),
            device: device.clone(),
            quantized_layer_count: quantized_linears,
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        kv_cache: &mut [Option<(Tensor, Tensor)>],
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let hidden_states = embedding_lookup(self.embed_tokens.weight()?, input_ids)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut hidden_states = hidden_states;
        for (i, layer) in self.layers.iter().enumerate() {
            hidden_states = layer
                .forward(&hidden_states, positions, &mut kv_cache[i], &self.rope, i, lora)
                .map_err(|e| anyhow::anyhow!("layer {i}: {e}"))?;
        }

        self.norm.forward(&hidden_states).map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Paged forward pass using PagedAttention kernels for all layers.
    pub fn forward_paged(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        attn_meta: &rllm_kernels::AttentionMetadata,
        lora: Option<&crate::lora::LoraBatchMeta>,
    ) -> Result<Tensor> {
        let hidden_states = embedding_lookup(self.embed_tokens.weight()?, input_ids)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut hidden_states = hidden_states;
        for (i, layer) in self.layers.iter().enumerate() {
            hidden_states = layer
                .forward_paged(
                    &hidden_states,
                    positions,
                    gpu_kv_cache,
                    attn_meta,
                    i,
                    &self.rope,
                    lora,
                )
                .map_err(|e| anyhow::anyhow!("layer {i}: {e}"))?;
        }

        self.norm.forward(&hidden_states).map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Decode-only paged forward pass using pre-allocated device inputs and
    /// attention metadata (no host-device sync or per-layer H2D uploads).
    pub fn forward_paged_graph_decode(
        &self,
        input_ids: &Tensor,
        positions_dev: &Tensor,
        gpu_kv_cache: &rllm_kernels::cache_ops::GpuKVCache,
        device_meta: crate::layers::PagedDecodeDeviceMeta,
    ) -> Result<Tensor> {
        let mut hidden_states = embedding_lookup(self.embed_tokens.weight()?, input_ids)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        for (i, layer) in self.layers.iter().enumerate() {
            hidden_states = layer
                .forward_paged_graph_decode(
                    &hidden_states,
                    positions_dev,
                    gpu_kv_cache,
                    device_meta,
                    i,
                    &self.rope,
                )
                .map_err(|e| anyhow::anyhow!("layer {i}: {e}"))?;
        }
        self.norm.forward(&hidden_states).map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn collect_gptq_calibrations(
        &self,
        input_ids: &Tensor,
        positions: &[usize],
        include_lm_head: bool,
        calibrations: &mut std::collections::BTreeMap<String, GptqCalibration>,
    ) -> Result<()> {
        let mut hidden_states = embedding_lookup(self.embed_tokens.weight()?, input_ids)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        for (i, layer) in self.layers.iter().enumerate() {
            hidden_states = collect_decoder_layer_calibration(
                layer,
                &hidden_states,
                positions,
                &self.rope,
                &format!("model.layers.{i}"),
                calibrations,
            )
            .map_err(|e| anyhow::anyhow!("layer {i}: {e}"))?;
        }

        let hidden_states =
            self.norm.forward(&hidden_states).map_err(|e| anyhow::anyhow!("{e}"))?;
        if include_lm_head {
            observe_linear_input("lm_head", &self.lm_head, &hidden_states, calibrations)?;
        }
        Ok(())
    }
}

#[cfg(feature = "candle-backend")]
fn embedding_lookup(weight: &Tensor, ids: &Tensor) -> candle_core::Result<Tensor> {
    let (bsz, seq) = ids.dims2()?;
    let hidden = weight.dim(D::Minus1)?;
    let indices = ids.reshape((bsz * seq,))?;
    let indices =
        if indices.dtype() == DType::U32 { indices } else { indices.to_dtype(DType::U32)? };
    let embedded = weight.index_select(&indices, 0)?;
    embedded.reshape((bsz, seq, hidden))
}

#[cfg(feature = "candle-backend")]
fn collect_decoder_layer_calibration(
    layer: &LlamaDecoderLayer,
    hidden_states: &Tensor,
    positions: &[usize],
    rope: &RotaryEmbedding,
    prefix: &str,
    calibrations: &mut std::collections::BTreeMap<String, GptqCalibration>,
) -> Result<Tensor> {
    let residual = hidden_states.clone();
    let normed = layer.input_layernorm().forward(hidden_states)?;
    let attn_out = collect_attention_calibration(
        layer.self_attn(),
        &normed,
        positions,
        rope,
        prefix,
        calibrations,
    )?;
    let hidden_states = (residual + attn_out)?;

    let residual = hidden_states.clone();
    let normed = layer.post_attention_layernorm().forward(&hidden_states)?;
    let mlp_out = collect_mlp_calibration(layer.mlp(), &normed, prefix, calibrations)?;
    Ok((residual + mlp_out)?)
}

#[cfg(feature = "candle-backend")]
fn collect_attention_calibration(
    attn: &LlamaAttention,
    hidden_states: &Tensor,
    positions: &[usize],
    rope: &RotaryEmbedding,
    prefix: &str,
    calibrations: &mut std::collections::BTreeMap<String, GptqCalibration>,
) -> Result<Tensor> {
    let (bsz, seq_len, _) = hidden_states.dims3()?;

    observe_linear_input(
        &format!("{prefix}.self_attn.q_proj"),
        attn.q_proj(),
        hidden_states,
        calibrations,
    )?;
    let q = attn.q_proj().forward(hidden_states)?;
    observe_linear_input(
        &format!("{prefix}.self_attn.k_proj"),
        attn.k_proj(),
        hidden_states,
        calibrations,
    )?;
    let k = attn.k_proj().forward(hidden_states)?;
    observe_linear_input(
        &format!("{prefix}.self_attn.v_proj"),
        attn.v_proj(),
        hidden_states,
        calibrations,
    )?;
    let v = attn.v_proj().forward(hidden_states)?;

    let q = q.reshape((bsz, seq_len, attn.num_heads(), attn.head_dim()))?.transpose(1, 2)?;
    let k = k.reshape((bsz, seq_len, attn.num_kv_heads(), attn.head_dim()))?.transpose(1, 2)?;
    let v = v.reshape((bsz, seq_len, attn.num_kv_heads(), attn.head_dim()))?.transpose(1, 2)?;
    let (q, k) = rope.apply(&q, &k, positions)?;
    let (k, v) = if attn.num_kv_heads() < attn.num_heads() {
        let n_rep = attn.num_heads() / attn.num_kv_heads();
        (repeat_kv(k, n_rep)?, repeat_kv(v, n_rep)?)
    } else {
        (k, v)
    };

    let scale = 1.0f32 / (attn.head_dim() as f32).sqrt();
    let attn_weights =
        q.matmul(&k.t()?)?.broadcast_mul(&Tensor::new(scale, q.device())?.to_dtype(q.dtype())?)?;
    let attn_weights = if seq_len > 1 {
        let mask = causal_mask(seq_len, seq_len, q.device())?.to_dtype(q.dtype())?;
        attn_weights.broadcast_add(&mask)?
    } else {
        attn_weights
    };
    let attn_weights = candle_nn::ops::softmax(&attn_weights, D::Minus1)?;
    let attn_output = attn_weights.matmul(&v)?;
    let attn_output =
        attn_output.transpose(1, 2)?.reshape((bsz, seq_len, attn.num_heads() * attn.head_dim()))?;

    observe_linear_input(
        &format!("{prefix}.self_attn.o_proj"),
        attn.o_proj(),
        &attn_output,
        calibrations,
    )?;
    attn.o_proj().forward(&attn_output).map_err(|e| anyhow::anyhow!("{e}"))
}

#[cfg(feature = "candle-backend")]
fn collect_mlp_calibration(
    mlp: &LlamaMLP,
    hidden_states: &Tensor,
    prefix: &str,
    calibrations: &mut std::collections::BTreeMap<String, GptqCalibration>,
) -> Result<Tensor> {
    observe_linear_input(
        &format!("{prefix}.mlp.gate_proj"),
        mlp.gate_proj(),
        hidden_states,
        calibrations,
    )?;
    let gate = mlp.gate_proj().forward(hidden_states)?;
    observe_linear_input(
        &format!("{prefix}.mlp.up_proj"),
        mlp.up_proj(),
        hidden_states,
        calibrations,
    )?;
    let up = mlp.up_proj().forward(hidden_states)?;
    let gate = gate.silu()?;
    let down_input = gate.broadcast_mul(&up)?;
    observe_linear_input(
        &format!("{prefix}.mlp.down_proj"),
        mlp.down_proj(),
        &down_input,
        calibrations,
    )?;
    mlp.down_proj().forward(&down_input).map_err(|e| anyhow::anyhow!("{e}"))
}

#[cfg(feature = "candle-backend")]
fn observe_linear_input(
    name: &str,
    linear: &Linear,
    input: &Tensor,
    calibrations: &mut std::collections::BTreeMap<String, GptqCalibration>,
) -> Result<()> {
    let weight = linear.weight()?;
    let in_features = weight.dim(D::Minus1)?;
    let input = input.to_dtype(DType::F32)?;
    let numel = input.dims().iter().product::<usize>();
    let samples = input.reshape((numel / in_features, in_features))?.to_vec2::<f32>()?;
    let calib =
        calibrations.entry(name.to_string()).or_insert_with(|| GptqCalibration::new(in_features));
    calib.observe(&samples)
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use std::collections::HashMap;

    use candle_core::DType;

    use super::*;

    fn toy_config() -> ModelConfig {
        ModelConfig {
            model_id: "test-llama".into(),
            architecture: "LlamaForCausalLM".into(),
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            max_model_len: 256,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: rllm_core::dtype::DType::F32,
            quantization: None,
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        }
    }

    #[test]
    fn packed_loader_preserves_dense_fallback_and_rejects_missing_projection() -> Result<()> {
        let mut config = toy_config();
        config.quantization = Some(rllm_core::config::QuantizationConfig {
            kind: rllm_core::config::QuantizationKind::GPTQ,
            bits: Some(4),
            group_size: Some(128),
        });
        let device = Device::Cpu;
        let dense = Tensor::ones((8, 8), DType::F32, &device)?;
        let mut dense_map = WeightMap {
            weights: HashMap::from([("model.layers.0.q_proj.weight".into(), dense)]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: device.clone(),
        };
        let linear = load_linear("model.layers.0.q_proj", &mut dense_map, &config, &device)?;
        assert!(!linear.is_quantized(), "explicit dense layer must remain dense");

        let mut incomplete_map = WeightMap {
            weights: HashMap::from([(
                "model.layers.0.q_proj.qzeros".into(),
                Tensor::zeros((1, 1), DType::I32, &device)?,
            )]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device,
        };
        let error = match load_linear(
            "model.layers.0.q_proj",
            &mut incomplete_map,
            &config,
            &Device::Cpu,
        ) {
            Err(error) => error,
            Ok(_) => anyhow::bail!("incomplete packed layer unexpectedly loaded"),
        };
        assert!(error.to_string().contains("missing qweight"));
        Ok(())
    }

    #[test]
    fn packed_loader_rejects_ambiguous_dense_and_packed_projection() -> Result<()> {
        let mut config = toy_config();
        config.quantization = Some(rllm_core::config::QuantizationConfig {
            kind: rllm_core::config::QuantizationKind::GPTQ,
            bits: Some(4),
            group_size: Some(128),
        });
        let device = Device::Cpu;
        let mut weights = WeightMap {
            weights: HashMap::from([
                ("model.layers.0.q_proj.weight".into(), Tensor::ones((8, 8), DType::F32, &device)?),
                (
                    "model.layers.0.q_proj.qweight".into(),
                    Tensor::zeros((1, 8), DType::I32, &device)?,
                ),
            ]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: device.clone(),
        };
        let error = match load_linear("model.layers.0.q_proj", &mut weights, &config, &device) {
            Err(error) => error,
            Ok(_) => anyhow::bail!("ambiguous dense and packed projection unexpectedly loaded"),
        };
        assert!(error.to_string().contains("ambiguous dense weight"));
        Ok(())
    }

    #[test]
    fn declared_packed_quantization_rejects_all_dense_model() {
        for kind in [
            rllm_core::config::QuantizationKind::GPTQ,
            rllm_core::config::QuantizationKind::AWQ,
            rllm_core::config::QuantizationKind::FP8,
        ] {
            let mut config = toy_config();
            config.quantization = Some(rllm_core::config::QuantizationConfig {
                kind,
                bits: Some(if kind == rllm_core::config::QuantizationKind::FP8 { 8 } else { 4 }),
                group_size: Some(128),
            });
            let weights = build_toy_weight_map(&config, true);
            let error = match LlamaForCausalLM::from_weights(config, weights) {
                Err(error) => error,
                Ok(_) => panic!("all-dense checkpoint unexpectedly accepted as {kind:?}"),
            };
            assert!(format!("{error:#}").contains("loaded zero quantized projections"));
        }
    }

    #[test]
    fn rejects_projection_shapes_that_disagree_with_model_config() {
        let config = toy_config();
        let mut weights = build_toy_weight_map(&config, true);
        weights.weights.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            Tensor::zeros((31, config.hidden_size), DType::F32, &Device::Cpu).unwrap(),
        );
        let error = match LlamaForCausalLM::from_weights(config, weights) {
            Err(error) => error,
            Ok(_) => panic!("incorrect q_proj dimensions unexpectedly loaded"),
        };
        assert!(format!("{error:#}").contains("does not match model config"));
    }

    fn build_toy_weight_map(config: &ModelConfig, include_lm_head: bool) -> WeightMap {
        let device = Device::Cpu;
        let mut weights = HashMap::new();

        weights.insert(
            "model.embed_tokens.weight".into(),
            Tensor::randn(0.0f32, 1.0f32, (config.vocab_size, config.hidden_size), &device)
                .unwrap(),
        );
        weights.insert(
            "model.norm.weight".into(),
            Tensor::ones(config.hidden_size, DType::F32, &device).unwrap(),
        );
        if include_lm_head {
            weights.insert(
                "lm_head.weight".into(),
                Tensor::randn(0.0f32, 0.02f32, (config.vocab_size, config.hidden_size), &device)
                    .unwrap(),
            );
        }

        for i in 0..config.num_layers {
            let p = format!("model.layers.{i}");
            let h = config.hidden_size;
            let ih = config.intermediate_size;
            let nq = config.num_attention_heads * config.head_dim;
            let nkv = config.num_kv_heads * config.head_dim;

            weights.insert(
                format!("{p}.self_attn.q_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (nq, h), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.self_attn.k_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (nkv, h), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.self_attn.v_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (nkv, h), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.self_attn.o_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (h, nq), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (ih, h), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (ih, h), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                Tensor::randn(0.0f32, 0.02f32, (h, ih), &device).unwrap(),
            );
            weights.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones(h, DType::F32, &device).unwrap(),
            );
            weights.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones(h, DType::F32, &device).unwrap(),
            );
        }

        WeightMap {
            weights,
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: device.clone(),
        }
    }

    fn build_toy_model(config: &ModelConfig) -> LlamaForCausalLM {
        let weight_map = build_toy_weight_map(config, false);
        LlamaForCausalLM::from_weights(config.clone(), weight_map).unwrap()
    }

    #[test]
    fn forward_shape_is_batch_seq_vocab() -> Result<()> {
        let config = toy_config();
        let model = build_toy_model(&config);
        let device = model.device();

        let input_ids = Tensor::new(vec![1u32, 2, 3, 4, 5], device)?.reshape((1, 5))?;
        let positions: Vec<usize> = (0..5).collect();
        let mut kv_cache = vec![None; config.num_layers];

        let logits = model.forward(&input_ids, &positions, &mut kv_cache, None)?;
        assert_eq!(
            logits.dims(),
            &[1, 5, config.vocab_size],
            "forward output shape should be [batch, seq, vocab]"
        );

        for kv in &kv_cache {
            assert!(kv.is_some(), "KV cache should be populated after prefill");
        }
        Ok(())
    }

    #[test]
    fn decode_step_extends_kv_cache() -> Result<()> {
        let config = toy_config();
        let model = build_toy_model(&config);
        let device = model.device();

        let input_ids = Tensor::new(vec![1u32, 2, 3], device)?.reshape((1, 3))?;
        let mut kv_cache = vec![None; config.num_layers];

        model.forward(&input_ids, &[0, 1, 2], &mut kv_cache, None)?;
        let prefilled_len = kv_cache[0].as_ref().unwrap().0.dim(2)?;
        assert_eq!(prefilled_len, 3);

        let next_id = Tensor::new(vec![4u32], device)?.reshape((1, 1))?;
        model.forward(&next_id, &[3], &mut kv_cache, None)?;
        let decoded_len = kv_cache[0].as_ref().unwrap().0.dim(2)?;
        assert_eq!(decoded_len, 4, "KV cache should grow after decode step");
        Ok(())
    }

    #[test]
    fn greedy_generation_is_stable() -> Result<()> {
        let config = toy_config();
        let model = build_toy_model(&config);

        let prompt = vec![1u32, 2, 3];
        let gen1 = model.generate(&prompt, 10)?;
        let gen2 = model.generate(&prompt, 10)?;
        assert_eq!(gen1, gen2, "greedy generation should be deterministic");
        assert!(gen1.len() <= 13);
        Ok(())
    }

    #[test]
    fn lora_adapter_changes_forward_output() -> Result<()> {
        use crate::lora::{LoadedLoraAdapter, LoraBatchMeta, LoraWeights};

        let config = toy_config();
        let model = build_toy_model(&config);
        let device = Device::Cpu;

        let input_ids = Tensor::new(vec![1u32, 2, 3], &device)?.reshape((1, 3))?;
        let positions: Vec<usize> = (0..3).collect();

        let mut base_cache = vec![None; config.num_layers];
        let base_logits = model.forward(&input_ids, &positions, &mut base_cache, None)?;

        // A LoRA adapter targeting only q_proj on every layer, with a large
        // scale so the output provably differs from the unmodified base.
        let rank = 4;
        let hidden = config.hidden_size;
        let q_out = config.num_attention_heads * config.head_dim;
        let mut modules = HashMap::new();
        modules.insert(
            (0, "q_proj".to_string()),
            LoraWeights {
                a: Tensor::randn(0.0f32, 1.0f32, (rank, hidden), &device)?,
                b: Tensor::randn(0.0f32, 1.0f32, (q_out, rank), &device)?,
                scale: 10.0,
            },
        );
        let adapter = LoadedLoraAdapter {
            config: rllm_core::optimizations::LoraAdapterConfig {
                adapter_id: "test-adapter".into(),
                path: "/tmp/test-adapter".into(),
                rank,
                alpha: (rank as f64 * 10.0) as usize,
                target_modules: vec!["q_proj".into()],
            },
            modules,
        };
        let lora_meta = LoraBatchMeta::single(adapter);

        let mut lora_cache = vec![None; config.num_layers];
        let lora_logits =
            model.forward(&input_ids, &positions, &mut lora_cache, Some(&lora_meta))?;

        assert_eq!(lora_logits.dims(), base_logits.dims());
        let base_vals = base_logits.flatten_all()?.to_vec1::<f32>()?;
        let lora_vals = lora_logits.flatten_all()?.to_vec1::<f32>()?;
        let max_diff = base_vals
            .iter()
            .zip(lora_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "LoRA adapter should perceptibly change the forward output");
        Ok(())
    }

    #[test]
    fn lora_weights_are_isolated_per_layer() -> Result<()> {
        use crate::lora::{LoadedLoraAdapter, LoraBatchMeta, LoraWeights};

        let config = toy_config();
        assert_eq!(config.num_layers, 2, "this test assumes the toy model has exactly 2 layers");
        let model = build_toy_model(&config);
        let device = Device::Cpu;

        let input_ids = Tensor::new(vec![1u32, 2, 3], &device)?.reshape((1, 3))?;
        let positions: Vec<usize> = (0..3).collect();

        let rank = 4;
        let hidden = config.hidden_size;
        let q_out = config.num_attention_heads * config.head_dim;
        let layer0_weights = LoraWeights {
            a: Tensor::randn(0.0f32, 1.0f32, (rank, hidden), &device)?,
            b: Tensor::randn(0.0f32, 1.0f32, (q_out, rank), &device)?,
            scale: 10.0,
        };

        // Adapter with weights only at layer 0.
        let mut modules_layer0_only = HashMap::new();
        modules_layer0_only.insert((0, "q_proj".to_string()), layer0_weights.clone());
        let meta_layer0_only = LoraBatchMeta::single(LoadedLoraAdapter {
            config: rllm_core::optimizations::LoraAdapterConfig {
                adapter_id: "a".into(),
                path: "/tmp/a".into(),
                rank,
                alpha: (rank as f64 * 10.0) as usize,
                target_modules: vec!["q_proj".into()],
            },
            modules: modules_layer0_only,
        });

        // Same weights duplicated onto layer 1 too.
        let mut modules_both_layers = HashMap::new();
        modules_both_layers.insert((0, "q_proj".to_string()), layer0_weights.clone());
        modules_both_layers.insert((1, "q_proj".to_string()), layer0_weights);
        let meta_both_layers = LoraBatchMeta::single(LoadedLoraAdapter {
            config: rllm_core::optimizations::LoraAdapterConfig {
                adapter_id: "a".into(),
                path: "/tmp/a".into(),
                rank,
                alpha: (rank as f64 * 10.0) as usize,
                target_modules: vec!["q_proj".into()],
            },
            modules: modules_both_layers,
        });

        let mut cache_a = vec![None; config.num_layers];
        let logits_layer0_only =
            model.forward(&input_ids, &positions, &mut cache_a, Some(&meta_layer0_only))?;
        let mut cache_b = vec![None; config.num_layers];
        let logits_both_layers =
            model.forward(&input_ids, &positions, &mut cache_b, Some(&meta_both_layers))?;

        let vals_a = logits_layer0_only.flatten_all()?.to_vec1::<f32>()?;
        let vals_b = logits_both_layers.flatten_all()?.to_vec1::<f32>()?;
        let max_diff =
            vals_a.iter().zip(vals_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "applying the adapter's weights at layer 1 as well must change the output; \
             a bug that ignored layer_idx would make this identical to the layer-0-only case"
        );
        Ok(())
    }

    #[test]
    fn no_lora_adapter_matches_base_forward_exactly() -> Result<()> {
        use crate::lora::LoraBatchMeta;

        let config = toy_config();
        let model = build_toy_model(&config);
        let device = Device::Cpu;
        let input_ids = Tensor::new(vec![1u32, 2, 3], &device)?.reshape((1, 3))?;
        let positions: Vec<usize> = (0..3).collect();

        let mut cache_a = vec![None; config.num_layers];
        let logits_a = model.forward(&input_ids, &positions, &mut cache_a, None)?;

        let empty_meta = LoraBatchMeta::none();
        let mut cache_b = vec![None; config.num_layers];
        let logits_b = model.forward(&input_ids, &positions, &mut cache_b, Some(&empty_meta))?;

        let vals_a = logits_a.flatten_all()?.to_vec1::<f32>()?;
        let vals_b = logits_b.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(vals_a, vals_b, "an inactive LoraBatchMeta must not change the output");
        Ok(())
    }

    #[test]
    fn embedding_lookup_shape() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::randn(0.0f32, 1.0f32, (64, 32), &device)?;
        let ids = Tensor::new(vec![1u32, 5, 10], &device)?.reshape((1, 3))?;
        let out = embedding_lookup(&weight, &ids)?;
        assert_eq!(out.dims(), &[1, 3, 32]);
        Ok(())
    }

    #[test]
    fn standalone_lm_head_is_quantized_when_int8_requested() -> Result<()> {
        let mut config = toy_config();
        config.quantization = Some(rllm_core::config::QuantizationConfig {
            kind: rllm_core::config::QuantizationKind::Int8,
            group_size: None,
            bits: Some(8),
        });
        let weight_map = build_toy_weight_map(&config, true);
        let model = LlamaForCausalLM::from_weights(config, weight_map)?;

        assert!(model.model.lm_head.is_quantized());
        assert!(!model.model.embed_tokens.is_quantized());
        Ok(())
    }
}
