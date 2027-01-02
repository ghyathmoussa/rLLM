//! KV cache scale calibration for INT8 quantization.
//!
//! Runs a calibration forward pass with representative input tokens and derives
//! one key and one value scale per layer, KV head and channel:
//!
//! ```text
//! scale[layer][head][channel] = absmax(activations[layer][head][channel]) / 127.0
//! ```
//!
//! A few channels are much larger than the rest, so a scale shared by a layer or
//! even a head leaves the small channels with only a few INT8 steps.

use std::path::Path;

use anyhow::{Context, Result};

#[cfg(feature = "candle-backend")]
use crate::worker::Worker;

/// Read a JSON array of token IDs for INT8 KV calibration.
pub fn load_calibration_tokens(path: &Path) -> Result<Vec<u32>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("reading INT8 calibration token file {}", path.display()))?;
    let tokens: Vec<u32> = serde_json::from_str(&content)
        .with_context(|| format!("parsing INT8 calibration token file {}", path.display()))?;
    anyhow::ensure!(
        !tokens.is_empty(),
        "INT8 calibration token file must contain a non-empty JSON array"
    );
    Ok(tokens)
}

/// Validate calibration token IDs against model vocabulary and context bounds.
pub fn validate_calibration_tokens(
    tokens: &[u32],
    vocab_size: usize,
    max_model_len: usize,
) -> Result<()> {
    anyhow::ensure!(!tokens.is_empty(), "INT8 calibration tokens must not be empty");
    anyhow::ensure!(
        tokens.len() <= max_model_len,
        "INT8 calibration sequence has {} tokens but max_model_len is {}",
        tokens.len(),
        max_model_len
    );
    for (position, &token_id) in tokens.iter().enumerate() {
        anyhow::ensure!(
            (token_id as usize) < vocab_size,
            "INT8 calibration token ID {token_id} at position {position} is outside vocabulary size {vocab_size}"
        );
        anyhow::ensure!(
            position < max_model_len,
            "INT8 calibration position {position} exceeds max_model_len {max_model_len}"
        );
    }
    Ok(())
}

/// INT8 key and value scales of one layer, each `[num_kv_heads, head_dim]`.
pub type LayerScales = (Vec<f32>, Vec<f32>);

/// Run a calibration forward pass and return the scales of every layer, or
/// `None` when the KV cache is not INT8.
///
/// Call this before the KV cache is allocated: the pass needs memory that the
/// cache would otherwise take.
#[cfg(feature = "candle-backend")]
pub fn calibrate_kv_scales(
    worker: &Worker,
    spec: &rllm_cache::spec::KVCacheSpec,
) -> Result<Option<Vec<LayerScales>>> {
    if spec.dtype != rllm_core::dtype::DType::INT8 {
        tracing::debug!("skipping KV cache calibration: dtype is not INT8");
        return Ok(None);
    }
    let num_layers = spec.num_layers;

    // Scales from synthetic input clip real activations and corrupt output, so
    // there is no default.
    let calib_tokens = worker
        .int8_calibration_tokens()
        .map(ToOwned::to_owned)
        .context("an INT8 KV cache requires representative calibration tokens")?;
    tracing::info!(
        num_calibration_tokens = calib_tokens.len(),
        num_layers,
        "starting INT8 KV cache scale calibration"
    );
    validate_calibration_tokens(
        &calib_tokens,
        worker.model_config().vocab_size,
        worker.model_config().max_model_len,
    )?;

    // Run the non-paged forward pass to populate local KV cache.
    let model = worker
        .candle_model()
        .ok_or_else(|| anyhow::anyhow!("cannot calibrate KV cache: model not loaded"))?;
    let device = model.device();

    let input_ids =
        candle_core::Tensor::new(calib_tokens.clone(), device)?.reshape((1, calib_tokens.len()))?;
    let positions: Vec<usize> = (0..calib_tokens.len()).collect();
    let mut kv_cache = vec![None; num_layers];

    // Forward pass populates kv_cache with post-RoPE K and raw V tensors.
    model.forward(&input_ids, &positions, &mut kv_cache, None)?;

    let (num_kv_heads, head_dim) = (spec.num_kv_heads, spec.head_dim);
    let mut scales = Vec::with_capacity(num_layers);
    for (i, kv) in kv_cache.iter().enumerate() {
        let (k, v) = kv.as_ref().ok_or_else(|| {
            anyhow::anyhow!("calibration forward did not populate KV cache for layer {i}")
        })?;
        let k_scales = channel_scales(&rotation_magnitude(k)?, num_kv_heads, head_dim)?;
        let v_scales = channel_scales(v, num_kv_heads, head_dim)?;
        scales.push((k_scales, v_scales));
    }

    // Freed buffers go back to the driver at the next synchronization, which has
    // to happen before the KV cache is sized and allocated.
    drop(kv_cache);
    device.synchronize()?;

    tracing::info!(num_layers = scales.len(), num_kv_heads, head_dim, "INT8 KV cache calibrated");
    Ok(Some(scales))
}

/// Bound of each key channel over all rotary positions.
///
/// RoPE rotates channel `d` together with `d + head_dim / 2`, so a channel can
/// reach the length of the pair at positions the calibration did not cover. For
/// layouts that pair channels differently this is still an upper bound of the
/// observed values.
#[cfg(feature = "candle-backend")]
fn rotation_magnitude(keys: &candle_core::Tensor) -> Result<candle_core::Tensor> {
    use candle_core::{D, DType};
    let half = keys.dim(D::Minus1)? / 2;
    let squares = keys.to_dtype(DType::F32)?.sqr()?;
    let first = squares.narrow(D::Minus1, 0, half)?;
    let second = squares.narrow(D::Minus1, half, half)?;
    let pair = (first + second)?.sqrt()?;
    Ok(candle_core::Tensor::cat(&[&pair, &pair], D::Minus1)?)
}

/// INT8 scales `[num_kv_heads, head_dim]` for activations
/// `[1, num_kv_heads, seq_len, channels]`. Channels the model pads in the cache
/// (`channels < head_dim`) hold zeros and get a unit scale.
#[cfg(feature = "candle-backend")]
fn channel_scales(
    activations: &candle_core::Tensor,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let (batch, heads, _, channels) = activations.dims4()?;
    anyhow::ensure!(
        batch == 1 && heads == num_kv_heads && channels <= head_dim,
        "calibration activations {:?} do not match a cache of {num_kv_heads} heads x {head_dim}",
        activations.dims()
    );
    let absmax = activations
        .to_dtype(candle_core::DType::F32)?
        .abs()?
        .max(2)?
        .squeeze(0)?
        .to_vec2::<f32>()?;
    let mut scales = Vec::with_capacity(num_kv_heads * head_dim);
    for head in absmax {
        for channel in 0..head_dim {
            scales.push(int8_scale(head.get(channel).copied().unwrap_or(0.0))?);
        }
    }
    Ok(scales)
}

#[cfg(feature = "candle-backend")]
fn int8_scale(absmax: f32) -> Result<f32> {
    if !absmax.is_finite() || absmax < 0.0 {
        anyhow::bail!("INT8 KV calibration produced invalid activation magnitude {absmax}");
    }
    if absmax == 0.0 { Ok(1.0) } else { Ok((absmax / 127.0).max(f32::MIN_POSITIVE)) }
}

#[cfg(not(feature = "candle-backend"))]
pub fn calibrate_kv_scales(
    _worker: &crate::worker::Worker,
    _spec: &rllm_cache::spec::KVCacheSpec,
) -> Result<Option<Vec<LayerScales>>> {
    tracing::debug!("skipping KV cache calibration: candle-backend feature not enabled");
    Ok(None)
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use candle_core::{Device, Tensor};

    use super::{channel_scales, int8_scale, rotation_magnitude, validate_calibration_tokens};

    #[test]
    fn each_head_and_channel_gets_its_own_scale() {
        // Two heads, two positions, two channels; the cache pads a third channel.
        let values = [1.0f32, -20.0, -2.0, 10.0, 0.5, 0.0, 0.25, 0.0];
        let values = Tensor::from_slice(&values, (1, 2, 2, 2), &Device::Cpu).unwrap();
        let scales = channel_scales(&values, 2, 3).unwrap();
        let expected = [2.0 / 127.0, 20.0 / 127.0, 1.0, 0.5 / 127.0, 1.0, 1.0];
        for (scale, want) in scales.iter().zip(expected) {
            assert!((scale - want).abs() < 1e-7, "{scales:?}");
        }
        assert!(channel_scales(&values, 4, 2).is_err());
        assert!(channel_scales(&values, 2, 1).is_err());
    }

    #[test]
    fn key_scales_cover_every_rotation_of_a_pair() {
        // Channels 0 and 2 form one rotary pair, 1 and 3 the other.
        let keys = Tensor::from_slice(&[3.0f32, 0.0, -4.0, 2.0], (1, 1, 1, 4), &Device::Cpu);
        let bound = rotation_magnitude(&keys.unwrap()).unwrap();
        assert_eq!(bound.flatten_all().unwrap().to_vec1::<f32>().unwrap(), [5.0, 2.0, 5.0, 2.0]);
    }

    #[test]
    fn calibration_uses_full_int8_range_for_small_activations() {
        let scale = int8_scale(1.0).unwrap();
        assert!((scale - 1.0 / 127.0).abs() < 1e-7);
        assert_eq!(int8_scale(0.0).unwrap(), 1.0);
        assert!(int8_scale(f32::NAN).is_err());
    }

    #[test]
    fn calibration_tokens_validate_vocab_and_context_bounds() {
        assert!(validate_calibration_tokens(&[1, 2, 3], 8, 3).is_ok());
        assert!(validate_calibration_tokens(&[], 8, 3).is_err());
        assert!(validate_calibration_tokens(&[1, 8], 8, 3).is_err());
        assert!(validate_calibration_tokens(&[1, 2, 3, 4], 8, 3).is_err());
    }
}
