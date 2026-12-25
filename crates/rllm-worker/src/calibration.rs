//! KV cache scale calibration for INT8 quantization.
//!
//! Runs a calibration forward pass through the model to compute per-layer
//! `k_scale` and `v_scale` values. The scales are derived from the absolute
//! maximum of K/V activations observed during a forward pass with
//! representative input tokens, following the same approach as vLLM:
//!
//! ```text
//! scale[layer] = absmax(K_or_V_activations[layer]) / 127.0
//! ```

use std::path::Path;

use anyhow::{Context, Result};

#[cfg(feature = "candle-backend")]
use crate::worker::Worker;

/// Default number of calibration tokens.
const DEFAULT_CALIBRATION_TOKENS: usize = 128;

/// Default token ID used for calibration (BOS-like token).
const DEFAULT_CALIBRATION_TOKEN_ID: u32 = 1;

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

/// Run a calibration forward pass and set per-layer KV scales on the GPU cache.
///
/// This must be called after `initialize_kv_cache()` and only when the KV
/// cache dtype is INT8.
#[cfg(feature = "candle-backend")]
pub fn calibrate_kv_cache(worker: &mut Worker) -> Result<()> {
    let num_layers = worker.gpu_kv_cache().map(|c| c.num_layers()).unwrap_or(0);

    let is_int8 = worker.gpu_kv_cache().is_some_and(|c| c.dtype() == rllm_core::dtype::DType::INT8);

    if !is_int8 {
        tracing::debug!("skipping KV cache calibration: dtype is not INT8");
        return Ok(());
    }

    tracing::info!(
        num_calibration_tokens = DEFAULT_CALIBRATION_TOKENS,
        num_layers,
        "starting INT8 KV cache scale calibration"
    );

    // Build calibration input from the operator-provided token IDs, or retain
    // the historical repeated BOS-like token as the safe default.
    let calib_tokens = worker
        .int8_calibration_tokens()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| vec![DEFAULT_CALIBRATION_TOKEN_ID; DEFAULT_CALIBRATION_TOKENS]);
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
    let _logits = model.forward(&input_ids, &positions, &mut kv_cache, None)?;

    // Extract absmax per layer and compute scales.
    let mut k_scales = Vec::with_capacity(num_layers);
    let mut v_scales = Vec::with_capacity(num_layers);

    for (i, kv) in kv_cache.iter().enumerate() {
        let (k, v) = kv.as_ref().ok_or_else(|| {
            anyhow::anyhow!("calibration forward did not populate KV cache for layer {i}")
        })?;

        // K shape: [batch, num_kv_heads, seq_len, head_dim]
        // V shape: [batch, num_kv_heads, seq_len, head_dim]
        let k_f32 = k.to_dtype(candle_core::DType::F32)?;
        let v_f32 = v.to_dtype(candle_core::DType::F32)?;

        let k_absmax = k_f32.flatten_all()?.abs()?.max(0)?.to_scalar::<f32>()?;
        let v_absmax = v_f32.flatten_all()?.abs()?.max(0)?.to_scalar::<f32>()?;

        // Use the available INT8 range even when activations are smaller than 127.
        // A unit scale would round most small activations to zero.
        let k_scale = int8_scale(k_absmax)?;
        let v_scale = int8_scale(v_absmax)?;

        k_scales.push(k_scale);
        v_scales.push(v_scale);

        tracing::debug!(layer = i, k_absmax, v_absmax, k_scale, v_scale, "calibrated KV scales");
    }

    if let Some(gpu_cache) = worker.gpu_kv_cache_mut() {
        gpu_cache.set_all_kv_scales(k_scales.clone(), v_scales.clone());
    }

    tracing::info!(
        k_scale_min = k_scales.iter().cloned().fold(f32::INFINITY, f32::min),
        k_scale_max = k_scales.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        v_scale_min = v_scales.iter().cloned().fold(f32::INFINITY, f32::min),
        v_scale_max = v_scales.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        "INT8 KV cache calibration complete"
    );

    Ok(())
}

#[cfg(feature = "candle-backend")]
fn int8_scale(absmax: f32) -> Result<f32> {
    if !absmax.is_finite() || absmax < 0.0 {
        anyhow::bail!("INT8 KV calibration produced invalid activation magnitude {absmax}");
    }
    if absmax == 0.0 { Ok(1.0) } else { Ok((absmax / 127.0).max(f32::MIN_POSITIVE)) }
}

#[cfg(not(feature = "candle-backend"))]
pub fn calibrate_kv_cache(_worker: &mut crate::worker::Worker) -> Result<()> {
    tracing::debug!("skipping KV cache calibration: candle-backend feature not enabled");
    Ok(())
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use super::{int8_scale, validate_calibration_tokens};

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
