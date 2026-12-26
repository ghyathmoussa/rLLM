//! Multi-LoRA adapter weights and the forward-pass delta they apply.
//!
//! A PEFT LoRA adapter replaces `y = W @ x` with
//! `y = W @ x + scale * B @ (A @ x)`, where `A` is `[rank, in_features]`,
//! `B` is `[out_features, rank]`, and `scale = alpha / rank`. This module
//! holds the per-module `(A, B)` pair and the scale, and applies the delta
//! on top of whatever base `Linear` forward already computed — unquantized
//! or quantized, since the delta is purely additive and never touches the
//! base weight.
//!
//! CPU-reference only for now: everything here runs through Candle's
//! portable tensor ops (`matmul`, `broadcast_add`), so it executes on CPU
//! or CUDA identically, just without the fused SGMV/BGMV kernels a
//! production CUDA path would use for large batches of mixed adapters.

#[cfg(feature = "candle-backend")]
use std::collections::HashMap;

#[cfg(feature = "candle-backend")]
use candle_core::{Result, Tensor};
#[cfg(feature = "candle-backend")]
use rllm_core::optimizations::LoraAdapterConfig;

/// One target module's `(A, B)` pair for a single adapter.
#[cfg(feature = "candle-backend")]
#[derive(Debug, Clone)]
pub struct LoraWeights {
    /// `[rank, in_features]`
    pub a: Tensor,
    /// `[out_features, rank]`
    pub b: Tensor,
    pub scale: f64,
}

#[cfg(feature = "candle-backend")]
impl LoraWeights {
    /// `scale * B @ (A @ x)`, added by the caller to the base `Linear`
    /// output. `x` has shape `[..., in_features]`; the result has shape
    /// `[..., out_features]`.
    pub fn delta(&self, x: &Tensor) -> Result<Tensor> {
        let x_shape = x.dims();
        let trailing = x_shape.len().saturating_sub(1);
        let in_features = self.a.dim(1)?;
        let out_features = self.b.dim(0)?;
        let batch: usize = x_shape[..trailing].iter().product();
        let x_2d = x.reshape((batch, in_features))?;

        let low_rank = x_2d.matmul(&self.a.t()?)?; // [batch, rank]
        let delta = low_rank.matmul(&self.b.t()?)?; // [batch, out_features]
        let delta = (delta * self.scale)?;

        let mut out_shape = x_shape[..trailing].to_vec();
        out_shape.push(out_features);
        delta.reshape(out_shape)
    }
}

/// All target modules of one loaded adapter, keyed by `(layer_idx,
/// module_name)` — e.g. `(3, "q_proj")` — since a real PEFT adapter has
/// independent `A`/`B` matrices per decoder layer, not one shared matrix
/// pair reused at every layer. `module_name` is the PEFT target name
/// (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
/// `down_proj`); a `Linear`'s owner tells it which key applies via
/// [`LoraBatchMeta::weights_for`].
#[cfg(feature = "candle-backend")]
#[derive(Debug, Clone)]
pub struct LoadedLoraAdapter {
    pub config: LoraAdapterConfig,
    pub modules: HashMap<(usize, String), LoraWeights>,
}

/// PEFT target modules this crate knows how to apply a LoRA delta to —
/// the `Linear`s on `LlamaAttention`/`LlamaMLP` (and Qwen's dense
/// backbone, which reuses the same structs). Adapters trained against any
/// other target name (e.g. MoE expert weights, embeddings) load without
/// error but that module's delta is silently never applied, since nothing
/// in the forward pass looks it up — see [`LoadedLoraAdapter::load`]'s
/// doc for why this isn't treated as an error.
#[cfg(feature = "candle-backend")]
pub const SUPPORTED_TARGET_MODULES: &[&str] =
    &["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

#[cfg(feature = "candle-backend")]
impl LoadedLoraAdapter {
    /// Copy adapter tensors to another device while preserving metadata.
    pub fn to_device(&self, device: &candle_core::Device) -> Result<Self> {
        let mut modules = HashMap::with_capacity(self.modules.len());
        for (key, weights) in &self.modules {
            modules.insert(
                key.clone(),
                LoraWeights {
                    a: weights.a.to_device(device)?,
                    b: weights.b.to_device(device)?,
                    scale: weights.scale,
                },
            );
        }
        Ok(Self { config: self.config.clone(), modules })
    }

    /// Loads a PEFT LoRA adapter from a directory containing
    /// `adapter_config.json` and `adapter_model.safetensors`.
    ///
    /// PEFT's saved tensor keys look like
    /// `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`
    /// (the exact prefix depth before `layers.N` varies by how the model
    /// was wrapped when saved) — this parses out just the layer index and
    /// the target module name from each key, rather than assuming a fixed
    /// prefix, so it tolerates that variation.
    ///
    /// Modules outside [`SUPPORTED_TARGET_MODULES`] (e.g. an adapter that
    /// also targets `embed_tokens` or MoE expert weights) are loaded into
    /// `config.target_modules` for bookkeeping but never reach `modules`,
    /// since nothing in the forward pass would look them up anyway; this
    /// is reported as a warning, not a load failure, since a partially
    /// applicable adapter is still useful for the modules it does cover.
    pub fn load(
        adapter_id: &str,
        dir: &std::path::Path,
        device: &candle_core::Device,
    ) -> Result<Self> {
        let config_path = dir.join("adapter_config.json");
        let config_json = std::fs::read_to_string(&config_path).map_err(|e| {
            candle_core::Error::Msg(format!("reading {}: {e}", config_path.display()))
        })?;
        let parsed: serde_json::Value = serde_json::from_str(&config_json).map_err(|e| {
            candle_core::Error::Msg(format!("parsing {}: {e}", config_path.display()))
        })?;
        let rank = parsed.get("r").and_then(serde_json::Value::as_u64).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "{}: missing integer field \"r\"",
                config_path.display()
            ))
        })? as usize;
        let alpha =
            parsed.get("lora_alpha").and_then(serde_json::Value::as_u64).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "{}: missing integer field \"lora_alpha\"",
                    config_path.display()
                ))
            })? as usize;
        if rank == 0 {
            return Err(candle_core::Error::Msg(format!(
                "{}: LoRA rank `r` must be greater than zero",
                config_path.display()
            )));
        }
        let target_modules: Vec<String> = parsed
            .get("target_modules")
            .and_then(serde_json::Value::as_array)
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();

        let weights_path = dir.join("adapter_model.safetensors");
        let data = std::fs::read(&weights_path).map_err(|e| {
            candle_core::Error::Msg(format!("reading {}: {e}", weights_path.display()))
        })?;
        let safetensors = safetensors::SafeTensors::deserialize(&data).map_err(|e| {
            candle_core::Error::Msg(format!("parsing {}: {e}", weights_path.display()))
        })?;

        let mut a_by_key: HashMap<(usize, String), Tensor> = HashMap::new();
        let mut b_by_key: HashMap<(usize, String), Tensor> = HashMap::new();
        let mut skipped_unsupported = std::collections::HashSet::new();

        for (name, view) in safetensors.tensors() {
            let Some((layer_idx, module, is_a)) = parse_lora_tensor_name(&name) else {
                continue;
            };
            if !SUPPORTED_TARGET_MODULES.contains(&module.as_str()) {
                skipped_unsupported.insert(module.clone());
                continue;
            }
            let tensor = crate::loader::load_non_i8_view(&view, device)?;
            let key = (layer_idx, module);
            if is_a {
                if a_by_key.insert(key.clone(), tensor).is_some() {
                    return Err(candle_core::Error::Msg(format!(
                        "adapter {adapter_id}: duplicate lora_A tensor for {}.{}",
                        key.0, key.1
                    )));
                }
            } else {
                if b_by_key.insert(key.clone(), tensor).is_some() {
                    return Err(candle_core::Error::Msg(format!(
                        "adapter {adapter_id}: duplicate lora_B tensor for {}.{}",
                        key.0, key.1
                    )));
                }
            }
        }

        if !skipped_unsupported.is_empty() {
            tracing::warn!(
                adapter_id,
                unsupported_modules = ?skipped_unsupported,
                "LoRA adapter targets modules this build does not apply a delta to; \
                 loading the rest and ignoring these"
            );
        }

        let scale = alpha as f64 / rank as f64;
        let mut modules = HashMap::new();
        for (key, a) in a_by_key {
            let Some(b) = b_by_key.remove(&key) else {
                return Err(candle_core::Error::Msg(format!(
                    "adapter {adapter_id}: {}.{} has lora_A but no matching lora_B",
                    key.0, key.1
                )));
            };
            if a.dims().len() != 2 || b.dims().len() != 2 || a.dim(0)? != rank || b.dim(1)? != rank
            {
                return Err(candle_core::Error::Msg(format!(
                    "adapter {adapter_id}: {}.{} tensors must have shapes [r, in] and [out, r] with r={rank}; got {:?} and {:?}",
                    key.0,
                    key.1,
                    a.dims(),
                    b.dims()
                )));
            }
            modules.insert(key, LoraWeights { a, b, scale });
        }
        if !b_by_key.is_empty() {
            let orphaned: Vec<String> = b_by_key.keys().map(|(l, m)| format!("{l}.{m}")).collect();
            return Err(candle_core::Error::Msg(format!(
                "adapter {adapter_id}: lora_B with no matching lora_A: {}",
                orphaned.join(", ")
            )));
        }
        if modules.is_empty() {
            return Err(candle_core::Error::Msg(format!(
                "adapter {adapter_id}: no supported layer LoRA tensors found"
            )));
        }

        Ok(Self {
            config: LoraAdapterConfig {
                adapter_id: adapter_id.to_string(),
                path: dir.to_string_lossy().to_string(),
                rank,
                alpha,
                target_modules,
            },
            modules,
        })
    }
}

/// Extracts `(layer_idx, module_name, is_lora_a)` from a PEFT-saved tensor
/// key, e.g. `base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight`
/// → `(3, "q_proj", true)`. Returns `None` for keys this doesn't recognize
/// (e.g. `modules_to_save.*`, embedding LoRA, or anything without a
/// `layers.N` segment).
#[cfg(feature = "candle-backend")]
fn parse_lora_tensor_name(name: &str) -> Option<(usize, String, bool)> {
    let segments: Vec<&str> = name.split('.').collect();
    let layers_pos = segments.iter().position(|&s| s == "layers")?;
    let layer_idx: usize = segments.get(layers_pos + 1)?.parse().ok()?;

    let lora_pos = segments.iter().position(|&s| s == "lora_A" || s == "lora_B")?;
    let is_a = segments[lora_pos] == "lora_A";
    let module = segments.get(lora_pos.checked_sub(1)?)?.to_string();
    Some((layer_idx, module, is_a))
}

/// The LoRA state visible to one forward pass: which adapter (if any)
/// applies, keyed by target-module name. Built once per step from the
/// scheduler's per-request adapter assignment and threaded through
/// `Model::forward`/`forward_paged` the same way `kv_cache`/`attn_meta`
/// are — every decoder layer and `Linear::forward_lora` call receives the
/// same reference.
///
/// CPU-reference scope: one adapter (or none) per forward call, matching
/// `execute_model_step`'s one-request-at-a-time legacy path. A production
/// CUDA path batches requests with *different* adapters together via
/// per-token slot indices (SGMV/BGMV); that requires the batched
/// `forward_paged` path and is out of scope here (see docs/multi-lora.md).
#[cfg(feature = "candle-backend")]
#[derive(Debug, Clone, Default)]
pub struct LoraBatchMeta {
    adapters: Vec<std::sync::Arc<LoadedLoraAdapter>>,
    /// One adapter slot per flattened token row. `None` means the base
    /// model for that token. When absent, slot 0 applies to every row.
    token_slots: Option<Vec<Option<usize>>>,
}

#[cfg(feature = "candle-backend")]
impl LoraBatchMeta {
    pub fn none() -> Self {
        Self { adapters: Vec::new(), token_slots: None }
    }

    pub fn single(adapter: LoadedLoraAdapter) -> Self {
        Self { adapters: vec![std::sync::Arc::new(adapter)], token_slots: None }
    }

    /// Like [`Self::single`], taking an already-shared adapter (avoids
    /// cloning tensors when the caller holds the adapter in a registry,
    /// e.g. `Worker`'s loaded-adapters map).
    pub fn single_shared(adapter: std::sync::Arc<LoadedLoraAdapter>) -> Self {
        Self { adapters: vec![adapter], token_slots: None }
    }

    /// Build token-level routing for a flattened paged batch. `token_slots`
    /// must contain one entry per row in the model input; each entry selects
    /// an element of `adapters`, or `None` for the base model.
    pub fn mixed(
        adapters: Vec<std::sync::Arc<LoadedLoraAdapter>>,
        token_slots: Vec<Option<usize>>,
    ) -> Self {
        Self { adapters, token_slots: Some(token_slots) }
    }

    /// The adapter's weights for a decoder layer's target module (e.g.
    /// layer 3's `"q_proj"`), or `None` if no adapter is active or it
    /// doesn't target this module at this layer.
    pub fn weights_for(&self, layer_idx: usize, target_module: &str) -> Option<&LoraWeights> {
        if self.token_slots.is_some() || self.adapters.len() != 1 {
            return None;
        }
        self.adapters[0].modules.get(&(layer_idx, target_module.to_string()))
    }

    pub fn is_active(&self) -> bool {
        !self.adapters.is_empty()
    }

    /// Compute additive LoRA output for an input with flattened token rows.
    /// Rows are grouped by adapter slot in the reference implementation;
    /// this is correct for mixed batches and leaves room for SGMV/BGMV to
    /// replace the per-row loop on CUDA.
    pub fn delta_for(
        &self,
        x: &Tensor,
        layer_idx: usize,
        target_module: &str,
    ) -> Result<Option<Tensor>> {
        if self.adapters.is_empty() {
            return Ok(None);
        }
        let dims = x.dims();
        let Some(&in_features) = dims.last() else {
            return Err(candle_core::Error::Msg(
                "LoRA input must have at least one dimension".into(),
            ));
        };
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let slots = self.token_slots.as_deref();
        if let Some(slots) = slots {
            if slots.len() != rows {
                return Err(candle_core::Error::Msg(format!(
                    "LoRA token routing has {} slots for {rows} input rows",
                    slots.len()
                )));
            }
        }
        let first_weights = self
            .adapters
            .iter()
            .find_map(|adapter| adapter.modules.get(&(layer_idx, target_module.to_string())));
        let Some(first_weights) = first_weights else {
            return Ok(None);
        };
        if first_weights.a.dim(1)? != in_features {
            return Err(candle_core::Error::Msg(format!(
                "LoRA input width {in_features} does not match {}.{} width {}",
                layer_idx,
                target_module,
                first_weights.a.dim(1)?
            )));
        }
        let out_features = first_weights.b.dim(0)?;
        #[cfg(has_cuda)]
        if matches!(x.device(), candle_core::Device::Cuda(_))
            && x.dtype() == candle_core::DType::F16
            && rows > 0
        {
            return self.cuda_delta_for(
                x,
                layer_idx,
                target_module,
                rows,
                in_features,
                out_features,
            );
        }
        let flat = x.reshape((rows, in_features))?;
        let mut deltas = Vec::with_capacity(rows);
        for row in 0..rows {
            let slot = slots.map_or(Some(0), |s| s[row]);
            let delta = match slot
                .and_then(|slot| self.adapters.get(slot))
                .and_then(|adapter| adapter.modules.get(&(layer_idx, target_module.to_string())))
            {
                Some(weights) => {
                    if weights.a.dim(1)? != in_features || weights.b.dim(0)? != out_features {
                        return Err(candle_core::Error::Msg(format!(
                            "incompatible mixed LoRA shapes for {}.{}",
                            layer_idx, target_module
                        )));
                    }
                    weights.delta(&flat.narrow(0, row, 1)?)?
                }
                None => Tensor::zeros((1, out_features), x.dtype(), x.device())?,
            };
            deltas.push(delta);
        }
        let refs: Vec<&Tensor> = deltas.iter().collect();
        Ok(Some(Tensor::cat(&refs, 0)?.reshape({
            let mut shape = dims[..dims.len() - 1].to_vec();
            shape.push(out_features);
            shape
        })?))
    }

    #[cfg(has_cuda)]
    fn cuda_delta_for(
        &self,
        x: &Tensor,
        layer_idx: usize,
        target_module: &str,
        rows: usize,
        in_features: usize,
        out_features: usize,
    ) -> Result<Option<Tensor>> {
        let slot_count = self.adapters.len();
        let max_rank = self
            .adapters
            .iter()
            .filter_map(|adapter| {
                adapter
                    .modules
                    .get(&(layer_idx, target_module.to_string()))
                    .map(|weights| weights.a.dims()[0])
            })
            .max()
            .unwrap_or(0);
        if max_rank == 0 {
            return Ok(None);
        }

        let mut a_slots = Vec::with_capacity(slot_count);
        let mut b_slots = Vec::with_capacity(slot_count);
        for adapter in &self.adapters {
            let weights = adapter.modules.get(&(layer_idx, target_module.to_string()));
            let (a, b) = if let Some(weights) = weights {
                let rank = weights.a.dim(0)?;
                let a = weights.a.to_device(x.device())?.to_dtype(candle_core::DType::F16)?;
                let b = (weights.b.to_device(x.device())?.to_dtype(candle_core::DType::F16)?
                    * weights.scale)?;
                if rank == max_rank {
                    // CUDA rejects zero-byte allocations, so an empty pad is an error.
                    (a, b)
                } else {
                    let pad = max_rank - rank;
                    let dtype = candle_core::DType::F16;
                    let a_pad = Tensor::zeros((pad, in_features), dtype, x.device())?;
                    let b_pad = Tensor::zeros((out_features, pad), dtype, x.device())?;
                    (Tensor::cat(&[&a, &a_pad], 0)?, Tensor::cat(&[&b, &b_pad], 1)?)
                }
            } else {
                (
                    Tensor::zeros((max_rank, in_features), candle_core::DType::F16, x.device())?,
                    Tensor::zeros((out_features, max_rank), candle_core::DType::F16, x.device())?,
                )
            };
            a_slots.push(a.reshape((1, max_rank, in_features))?);
            b_slots.push(b.reshape((1, out_features, max_rank))?);
        }
        let a_refs: Vec<&Tensor> = a_slots.iter().collect();
        let b_refs: Vec<&Tensor> = b_slots.iter().collect();
        let packed_a = Tensor::cat(&a_refs, 0)?.flatten_all()?;
        let packed_b = Tensor::cat(&b_refs, 0)?.flatten_all()?;
        let packed = Tensor::cat(&[&packed_a, &packed_b], 0)?.contiguous()?;
        let slots =
            self.token_slots.as_ref().map_or_else(|| vec![Some(0); rows], |slots| slots.clone());
        if slots.len() != rows {
            return Err(candle_core::Error::Msg(format!(
                "LoRA token routing has {} slots for {rows} input rows",
                slots.len()
            )));
        }
        let slots: Vec<u32> = slots
            .into_iter()
            .map(|slot| match slot {
                Some(slot) if slot < slot_count => u32::try_from(slot)
                    .map_err(|_| candle_core::Error::Msg("LoRA slot id exceeds u32".into())),
                Some(slot) => Err(candle_core::Error::Msg(format!("invalid LoRA slot {slot}"))),
                None => Ok(u32::MAX),
            })
            .collect::<Result<_>>()?;
        let slot_tensor = Tensor::from_vec(slots, rows, x.device())?;
        let x_flat = x.reshape((rows, in_features))?.contiguous()?;
        let op = LoraCudaSgmv { rows, in_features, out_features, rank: max_rank, slot_count };
        let delta = x_flat.apply_op3_no_bwd(&packed, &slot_tensor, &op)?;
        let mut shape = x.dims()[..x.dims().len() - 1].to_vec();
        shape.push(out_features);
        Ok(Some(delta.reshape(shape)?))
    }
}

#[cfg(has_cuda)]
struct LoraCudaSgmv {
    rows: usize,
    in_features: usize,
    out_features: usize,
    rank: usize,
    slot_count: usize,
}

#[cfg(has_cuda)]
impl candle_core::CustomOp3 for LoraCudaSgmv {
    fn name(&self) -> &'static str {
        "rllm-lora-sgmv-bgmv"
    }

    fn cpu_fwd(
        &self,
        _x: &candle_core::CpuStorage,
        _xl: &candle_core::Layout,
        _packed: &candle_core::CpuStorage,
        _pl: &candle_core::Layout,
        _slots: &candle_core::CpuStorage,
        _sl: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        Err(candle_core::Error::Msg("LoRA CUDA op was dispatched on CPU".into()))
    }

    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &candle_core::Layout,
        packed: &candle_core::CudaStorage,
        pl: &candle_core::Layout,
        slots: &candle_core::CudaStorage,
        sl: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
        if !xl.is_contiguous() || !pl.is_contiguous() || !sl.is_contiguous() {
            return Err(candle_core::Error::Msg("LoRA CUDA inputs must be contiguous".into()));
        }
        let device = x.device.clone();
        let stream = device.cuda_stream();
        let x_slice = x.as_cuda_slice::<half::f16>()?;
        let x_slice = x_slice.slice(xl.start_offset()..xl.start_offset() + xl.shape().elem_count());
        let packed_slice = packed.as_cuda_slice::<half::f16>()?;
        let packed_slice =
            packed_slice.slice(pl.start_offset()..pl.start_offset() + pl.shape().elem_count());
        let slots_slice = slots.as_cuda_slice::<u32>()?;
        let slots_slice =
            slots_slice.slice(sl.start_offset()..sl.start_offset() + sl.shape().elem_count());
        let mut z = unsafe { device.alloc::<half::f16>(self.rows * self.rank)? };
        let mut output = unsafe { device.alloc::<half::f16>(self.rows * self.out_features)? };
        let (x_ptr, _gx) = x_slice.device_ptr(&stream);
        let (packed_ptr, _gp) = packed_slice.device_ptr(&stream);
        let (slots_ptr, _gs) = slots_slice.device_ptr(&stream);
        let (z_ptr, _gz) = z.device_ptr_mut(&stream);
        let (out_ptr, out_guard) = output.device_ptr_mut(&stream);
        let cu_stream = stream.cu_stream() as usize;
        let a_len = self.slot_count * self.rank * self.in_features;
        let a_ptr = packed_ptr as *const u16;
        let b_ptr = (packed_ptr as *const u16).wrapping_add(a_len);
        unsafe {
            rllm_kernels::cuda::lora_shrink_f16(
                x_ptr as *const u16,
                a_ptr,
                slots_ptr as *const u32,
                z_ptr as *mut u16,
                self.rows as i64,
                self.in_features as i64,
                self.rank as i64,
                cu_stream,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            rllm_kernels::cuda::lora_expand_f16(
                z_ptr as *const u16,
                b_ptr,
                slots_ptr as *const u32,
                out_ptr as *mut u16,
                self.rows as i64,
                self.out_features as i64,
                self.rank as i64,
                cu_stream,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        }
        drop(out_guard);
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            (self.rows, self.out_features).into(),
        ))
    }
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use candle_core::Device;

    use super::*;

    fn make_weights(
        rank: usize,
        in_features: usize,
        out_features: usize,
        scale: f64,
    ) -> LoraWeights {
        let device = Device::Cpu;
        let a_data: Vec<f32> = (0..rank * in_features).map(|i| (i as f32) * 0.01).collect();
        let b_data: Vec<f32> = (0..out_features * rank).map(|i| (i as f32) * 0.02).collect();
        LoraWeights {
            a: Tensor::from_vec(a_data, (rank, in_features), &device).unwrap(),
            b: Tensor::from_vec(b_data, (out_features, rank), &device).unwrap(),
            scale,
        }
    }

    #[test]
    fn delta_matches_naive_matmul() {
        let rank = 4;
        let in_features = 8;
        let out_features = 6;
        let weights = make_weights(rank, in_features, out_features, 2.0);

        let device = Device::Cpu;
        let x_data: Vec<f32> = (0..in_features).map(|i| i as f32 * 0.1 - 0.3).collect();
        let x = Tensor::from_vec(x_data.clone(), (1, in_features), &device).unwrap();

        let delta = weights.delta(&x).unwrap();
        assert_eq!(delta.dims(), &[1, out_features]);

        // Naive reference: scale * B @ (A @ x^T), computed with plain f64 loops.
        let a = weights.a.to_vec2::<f32>().unwrap();
        let b = weights.b.to_vec2::<f32>().unwrap();
        let mut low_rank = vec![0f64; rank];
        for r in 0..rank {
            for i in 0..in_features {
                low_rank[r] += a[r][i] as f64 * x_data[i] as f64;
            }
        }
        let mut expected = vec![0f64; out_features];
        for o in 0..out_features {
            for r in 0..rank {
                expected[o] += b[o][r] as f64 * low_rank[r];
            }
            expected[o] *= weights.scale;
        }

        let got = delta.reshape((out_features,)).unwrap().to_vec1::<f32>().unwrap();
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((*g as f64 - e).abs() < 1e-3, "got {g}, expected {e}");
        }
    }

    #[test]
    fn delta_preserves_batch_shape() {
        let weights = make_weights(2, 4, 3, 1.0);
        let device = Device::Cpu;
        let x = Tensor::zeros((2, 5, 4), candle_core::DType::F32, &device).unwrap();
        let delta = weights.delta(&x).unwrap();
        assert_eq!(delta.dims(), &[2, 5, 3]);
    }

    proptest::proptest! {
        #[test]
        fn delta_matches_naive_matmul_for_random_shapes(
            rank in 1usize..9,
            in_features in 1usize..17,
            out_features in 1usize..17,
            batch in 1usize..5,
            scale in 0.01f64..4.0,
            seed in 0u64..10_000,
        ) {
            let device = Device::Cpu;
            let mut rng_state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
            let mut next = || {
                // splitmix64, deterministic and dependency-free.
                rng_state = rng_state.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                let z = z ^ (z >> 31);
                ((z as f64 / u64::MAX as f64) - 0.5) * 2.0
            };

            let a_data: Vec<f32> = (0..rank * in_features).map(|_| next() as f32).collect();
            let b_data: Vec<f32> = (0..out_features * rank).map(|_| next() as f32).collect();
            let x_data: Vec<f32> = (0..batch * in_features).map(|_| next() as f32).collect();

            let weights = LoraWeights {
                a: Tensor::from_vec(a_data.clone(), (rank, in_features), &device).unwrap(),
                b: Tensor::from_vec(b_data.clone(), (out_features, rank), &device).unwrap(),
                scale,
            };
            let x = Tensor::from_vec(x_data.clone(), (batch, in_features), &device).unwrap();
            let delta = weights.delta(&x).unwrap();
            let got = delta.to_vec2::<f32>().unwrap();

            for b_idx in 0..batch {
                let mut low_rank = vec![0f64; rank];
                for r in 0..rank {
                    for i in 0..in_features {
                        low_rank[r] +=
                            a_data[r * in_features + i] as f64 * x_data[b_idx * in_features + i] as f64;
                    }
                }
                for o in 0..out_features {
                    let mut expected = 0f64;
                    for r in 0..rank {
                        expected += b_data[o * rank + r] as f64 * low_rank[r];
                    }
                    expected *= scale;
                    let diff = (got[b_idx][o] as f64 - expected).abs();
                    let tol = 1e-3 * (1.0 + expected.abs());
                    assert!(diff < tol, "batch {b_idx} out {o}: got {}, expected {expected}", got[b_idx][o]);
                }
            }
        }
    }

    #[test]
    fn batch_meta_looks_up_by_layer_and_module_name() {
        let adapter = LoadedLoraAdapter {
            config: LoraAdapterConfig {
                adapter_id: "a1".into(),
                path: "/tmp/a1".into(),
                rank: 4,
                alpha: 8,
                target_modules: vec!["q_proj".into()],
            },
            modules: HashMap::from([((0, "q_proj".to_string()), make_weights(4, 8, 8, 2.0))]),
        };
        let meta = LoraBatchMeta::single(adapter);
        assert!(meta.weights_for(0, "q_proj").is_some());
        assert!(meta.weights_for(0, "k_proj").is_none());
        assert!(meta.weights_for(1, "q_proj").is_none(), "layer 1 has no adapter weights");
        assert!(meta.is_active());

        let empty = LoraBatchMeta::none();
        assert!(!empty.is_active());
        assert!(empty.weights_for(0, "q_proj").is_none());
    }

    #[test]
    fn mixed_token_slots_apply_the_selected_adapter_per_row() {
        let mk = |id: &str, scale: f64| LoadedLoraAdapter {
            config: LoraAdapterConfig {
                adapter_id: id.into(),
                path: String::new(),
                rank: 1,
                alpha: 1,
                target_modules: vec!["q_proj".into()],
            },
            modules: HashMap::from([((0, "q_proj".into()), make_weights(1, 2, 1, scale))]),
        };
        let meta = LoraBatchMeta::mixed(
            vec![std::sync::Arc::new(mk("a", 1.0)), std::sync::Arc::new(mk("b", 3.0))],
            vec![Some(0), Some(1), None],
        );
        let x = Tensor::new(&[[1f32, 2.0], [1.0, 2.0], [1.0, 2.0]], &Device::Cpu).unwrap();
        let delta = meta.delta_for(&x, 0, "q_proj").unwrap().unwrap().to_vec2::<f32>().unwrap();
        assert!((delta[1][0] - 3.0 * delta[0][0]).abs() < 1e-5);
        assert_eq!(delta[2][0], 0.0, "base-model row must have no LoRA delta");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA; set RLLM_REQUIRE_CUDA=1"]
    fn mixed_token_slots_cuda_match_cpu_reference_with_none() -> Result<()> {
        assert!(
            std::env::var("RLLM_REQUIRE_CUDA").as_deref() == Ok("1"),
            "set RLLM_REQUIRE_CUDA=1 for CUDA LoRA parity tests"
        );
        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0)?;
        let adapter =
            |id: &str, rank: usize, scale: f64, salt: usize| -> Result<LoadedLoraAdapter> {
                let a = (0..rank * 8)
                    .map(|i| ((i * 7 + salt) % 17) as f32 / 9.0 - 0.8)
                    .collect::<Vec<_>>();
                let b = (0..6 * rank)
                    .map(|i| ((i * 5 + salt) % 13) as f32 / 7.0 - 0.7)
                    .collect::<Vec<_>>();
                Ok(LoadedLoraAdapter {
                    config: LoraAdapterConfig {
                        adapter_id: id.into(),
                        path: String::new(),
                        rank,
                        alpha: (rank as f64 * scale) as usize,
                        target_modules: vec!["q_proj".into()],
                    },
                    modules: HashMap::from([(
                        (0, "q_proj".into()),
                        LoraWeights {
                            a: Tensor::from_vec(a, (rank, 8), &cpu)?,
                            b: Tensor::from_vec(b, (6, rank), &cpu)?,
                            scale,
                        },
                    )]),
                })
            };
        let meta = LoraBatchMeta::mixed(
            vec![
                std::sync::Arc::new(adapter("a", 2, 0.75, 1)?),
                std::sync::Arc::new(adapter("b", 3, 1.25, 4)?),
            ],
            vec![Some(0), None, Some(1), Some(0)],
        );
        let input_values = (0..32).map(|i| (i as f32 - 11.0) / 13.0).collect::<Vec<_>>();
        let cpu_input = Tensor::from_vec(input_values, (4, 8), &cpu)?;
        let expected = meta.delta_for(&cpu_input, 0, "q_proj")?.unwrap().to_vec2::<f32>()?;
        let cuda_input = cpu_input.to_dtype(candle_core::DType::F16)?.to_device(&cuda)?;
        let actual = meta
            .delta_for(&cuda_input, 0, "q_proj")?
            .expect("mixed LoRA CUDA dispatch returned no delta")
            .to_device(&cpu)?
            .to_dtype(candle_core::DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(actual.len(), expected.len());
        for (row, (actual_row, expected_row)) in actual.iter().zip(&expected).enumerate() {
            for (column, (actual, expected)) in actual_row.iter().zip(expected_row).enumerate() {
                assert!(
                    (actual - expected).abs() < 0.02,
                    "row {row}, column {column}: CUDA {actual}, CPU {expected}"
                );
            }
        }
        assert!(actual[1].iter().all(|value| value.abs() < 1e-6), "None slot must be zero");
        Ok(())
    }

    fn write_fake_adapter(
        dir: &std::path::Path,
        rank: usize,
        alpha: usize,
        target_modules: &[&str],
        extra_tensors: &[(&str, Vec<f32>, Vec<usize>)],
    ) {
        use safetensors::tensor::{Dtype, TensorView, serialize_to_file};

        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string(&serde_json::json!({
                "r": rank,
                "lora_alpha": alpha,
                "target_modules": target_modules,
            }))
            .unwrap(),
        )
        .unwrap();

        let mut byte_buffers: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
        let hidden = 8;
        for &module in target_modules {
            let out_dim = hidden;
            let a_data: Vec<f32> = (0..rank * hidden).map(|i| i as f32 * 0.01).collect();
            let b_data: Vec<f32> = (0..out_dim * rank).map(|i| i as f32 * 0.02).collect();
            byte_buffers.push((
                format!("base_model.model.model.layers.0.self_attn.{module}.lora_A.weight"),
                a_data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![rank, hidden],
            ));
            byte_buffers.push((
                format!("base_model.model.model.layers.0.self_attn.{module}.lora_B.weight"),
                b_data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![out_dim, rank],
            ));
        }
        for (name, data, shape) in extra_tensors {
            byte_buffers.push((
                name.to_string(),
                data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape.clone(),
            ));
        }

        let views: Vec<(String, TensorView<'_>)> = byte_buffers
            .iter()
            .map(|(name, bytes, shape)| {
                (name.clone(), TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap())
            })
            .collect();
        let metadata: Option<HashMap<String, String>> = None;
        serialize_to_file(views, metadata, &dir.join("adapter_model.safetensors")).unwrap();
    }

    #[test]
    fn loads_real_peft_style_adapter_directory() {
        let dir = tempfile::tempdir().unwrap();
        write_fake_adapter(dir.path(), 4, 8, &["q_proj", "v_proj"], &[]);

        let adapter = LoadedLoraAdapter::load("my-adapter", dir.path(), &Device::Cpu).unwrap();

        assert_eq!(adapter.config.adapter_id, "my-adapter");
        assert_eq!(adapter.config.rank, 4);
        assert_eq!(adapter.config.alpha, 8);
        assert_eq!(adapter.config.scale(), 2.0);
        assert_eq!(adapter.modules.len(), 2);
        assert!(adapter.modules.contains_key(&(0, "q_proj".to_string())));
        assert!(adapter.modules.contains_key(&(0, "v_proj".to_string())));
        assert!(!adapter.modules.contains_key(&(0, "k_proj".to_string())));

        let qw = &adapter.modules[&(0, "q_proj".to_string())];
        assert_eq!(qw.a.dims(), &[4, 8]);
        assert_eq!(qw.b.dims(), &[8, 4]);
        assert_eq!(qw.scale, 2.0);
    }

    #[test]
    fn unsupported_target_module_is_skipped_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        write_fake_adapter(dir.path(), 4, 4, &["q_proj"], &[]);
        // An embedding LoRA target this crate doesn't apply a delta to.
        let extra_a: Vec<f32> = vec![0.0; 4 * 8];
        let extra_b: Vec<f32> = vec![0.0; 8 * 4];
        write_fake_adapter(
            dir.path(),
            4,
            4,
            &["q_proj"],
            &[
                (
                    "base_model.model.model.embed_tokens.lora_embedding_A.weight",
                    extra_a,
                    vec![4, 8],
                ),
                (
                    "base_model.model.model.embed_tokens.lora_embedding_B.weight",
                    extra_b,
                    vec![8, 4],
                ),
            ],
        );

        let adapter = LoadedLoraAdapter::load("partial", dir.path(), &Device::Cpu).unwrap();
        // Only q_proj is a recognized target; the embedding tensors (no
        // "layers.N" segment) are silently not parsed as LoRA weights.
        assert_eq!(adapter.modules.len(), 1);
        assert!(adapter.modules.contains_key(&(0, "q_proj".to_string())));
    }

    #[test]
    fn mismatched_lora_a_and_b_is_an_error() {
        use safetensors::tensor::{Dtype, TensorView, serialize_to_file};

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("adapter_config.json"),
            serde_json::to_string(&serde_json::json!({
                "r": 4,
                "lora_alpha": 8,
                "target_modules": ["q_proj"],
            }))
            .unwrap(),
        )
        .unwrap();
        // Only lora_A, no lora_B, for q_proj.
        let a_data: Vec<f32> = vec![0.0; 4 * 8];
        let a_bytes: Vec<u8> = a_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![4, 8], &a_bytes).unwrap();
        let metadata: Option<HashMap<String, String>> = None;
        serialize_to_file(
            vec![(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                view,
            )],
            metadata,
            &dir.path().join("adapter_model.safetensors"),
        )
        .unwrap();

        let result = LoadedLoraAdapter::load("broken", dir.path(), &Device::Cpu);
        assert!(result.is_err());
    }

    #[test]
    fn rank_zero_is_rejected_before_scaling() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("adapter_config.json"),
            r#"{"r":0,"lora_alpha":8,"target_modules":["q_proj"]}"#,
        )
        .unwrap();
        let result = LoadedLoraAdapter::load("zero-rank", dir.path(), &Device::Cpu);
        assert!(result.unwrap_err().to_string().contains("rank `r` must be greater than zero"));
    }

    #[test]
    fn parses_tensor_names_with_varying_prefix_depth() {
        assert_eq!(
            parse_lora_tensor_name(
                "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
            ),
            Some((3, "q_proj".to_string(), true))
        );
        assert_eq!(
            parse_lora_tensor_name("base_model.model.layers.12.mlp.down_proj.lora_B.weight"),
            Some((12, "down_proj".to_string(), false))
        );
        assert_eq!(
            parse_lora_tensor_name("base_model.model.model.embed_tokens.lora_embedding_A.weight"),
            None,
            "no layers.N segment"
        );
    }
}
