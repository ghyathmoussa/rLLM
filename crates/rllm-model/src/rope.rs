#[cfg(feature = "candle-backend")]
use candle_core::{D, DType, Device, Result, Tensor};

/// YaRN context extension (<https://arxiv.org/abs/2309.00071>).
#[derive(Debug, Clone, PartialEq)]
pub struct YarnScaling {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// Multiplier applied to the rotary cos/sin values.
    pub attention_factor: f64,
}

impl YarnScaling {
    /// Default attention factor from the YaRN paper: `0.1 * ln(factor) + 1`.
    pub fn default_attention_factor(factor: f64) -> f64 {
        if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 }
    }

    /// Inverse frequencies: high-frequency dimensions keep the original RoPE,
    /// low-frequency ones are interpolated by `factor`, with a linear ramp
    /// between the two correction bounds.
    pub fn inv_freq(&self, dim: usize, theta: f64) -> Vec<f64> {
        let correction = |rotations: f64| {
            dim as f64
                * (self.original_max_position_embeddings as f64
                    / (rotations * 2.0 * std::f64::consts::PI))
                    .ln()
                / (2.0 * theta.ln())
        };
        let low = correction(self.beta_fast).floor().max(0.0);
        let high = correction(self.beta_slow).ceil().min(dim as f64 - 1.0);
        let width = if high == low { 0.001 } else { high - low };
        (0..dim / 2)
            .map(|i| {
                let base = 1.0 / theta.powf(2.0 * i as f64 / dim as f64);
                let ramp = ((i as f64 - low) / width).clamp(0.0, 1.0);
                base / self.factor * ramp + base * (1.0 - ramp)
            })
            .collect()
    }
}

/// Precomputed RoPE (Rotary Position Embedding) cache.
#[cfg(feature = "candle-backend")]
pub struct RotaryEmbedding {
    cos_cache: Tensor,
    sin_cache: Tensor,
}

#[cfg(feature = "candle-backend")]
impl RotaryEmbedding {
    pub fn new(dim: usize, max_seq_len: usize, theta: f32, device: &Device) -> Result<Self> {
        Self::new_with_linear_scale(dim, max_seq_len, theta, 1.0, device)
    }

    /// Linear RoPE scaling divides positions by `factor` before computing phases.
    pub fn new_with_linear_scale(
        dim: usize,
        max_seq_len: usize,
        theta: f32,
        factor: f64,
        device: &Device,
    ) -> Result<Self> {
        if !factor.is_finite() || factor < 1.0 {
            candle_core::bail!("RoPE linear scale factor must be finite and >= 1, got {factor}");
        }
        let inv_freq: Vec<f64> =
            (0..dim).step_by(2).map(|i| 1.0 / (theta as f64).powf(i as f64 / dim as f64)).collect();
        Self::from_inv_freq(inv_freq, max_seq_len, factor, 1.0, device)
    }

    /// YaRN scaling: per-dimension frequency interpolation plus an attention
    /// factor on the rotary values.
    pub fn new_with_yarn(
        dim: usize,
        max_seq_len: usize,
        theta: f64,
        yarn: &YarnScaling,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq = yarn.inv_freq(dim, theta);
        Self::from_inv_freq(inv_freq, max_seq_len, 1.0, yarn.attention_factor, device)
    }

    fn from_inv_freq(
        inv_freq: Vec<f64>,
        max_seq_len: usize,
        position_divisor: f64,
        attention_factor: f64,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq_len = inv_freq.len();
        let inv_freq =
            Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?.to_dtype(DType::F64)?;

        let positions = (Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F64)?
            .reshape((max_seq_len, 1))?
            / position_divisor)?;

        let freqs = positions.matmul(&inv_freq.reshape((1, inv_freq_len))?)?;

        let cos_cache = (freqs.cos()? * attention_factor)?.to_dtype(DType::F32)?;
        let sin_cache = (freqs.sin()? * attention_factor)?.to_dtype(DType::F32)?;

        Ok(Self { cos_cache, sin_cache })
    }

    /// Apply rotary embeddings to query and key tensors.
    pub fn apply(&self, q: &Tensor, k: &Tensor, positions: &[usize]) -> Result<(Tensor, Tensor)> {
        let cos = self.gather_cache(&self.cos_cache, positions)?;
        let sin = self.gather_cache(&self.sin_cache, positions)?;

        let q_rot = apply_rotary_emb(q, &cos, &sin)?;
        let k_rot = apply_rotary_emb(k, &cos, &sin)?;

        Ok((q_rot, k_rot))
    }

    /// Apply rotary embeddings using a pre-allocated 1D `U32` device tensor
    /// of token positions, avoiding per-layer host-to-device uploads during
    /// CUDA graph capture.
    pub fn apply_with_positions_tensor(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions_dev: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let cos = self.cos_cache.index_select(positions_dev, 0)?;
        let sin = self.sin_cache.index_select(positions_dev, 0)?;

        let q_rot = apply_rotary_emb(q, &cos, &sin)?;
        let k_rot = apply_rotary_emb(k, &cos, &sin)?;

        Ok((q_rot, k_rot))
    }

    fn gather_cache(&self, cache: &Tensor, positions: &[usize]) -> Result<Tensor> {
        if positions.is_empty() {
            return cache.narrow(0, 0, 0);
        }

        let device = cache.device();
        let indices = Tensor::from_iter(positions.iter().map(|&p| p as u32), device)?;

        cache.index_select(&indices, 0)
    }
}

#[cfg(feature = "candle-backend")]
fn apply_rotary_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    // x: [batch, heads, seq_len, head_dim]
    // cos, sin: [seq_len, dim/2]

    let dim = x.dim(D::Minus1)?;
    let half_dim = dim / 2;

    let x1 = x.narrow(D::Minus1, 0, half_dim)?;
    let x2 = x.narrow(D::Minus1, half_dim, half_dim)?;

    let dtype = x.dtype();
    let cos = cos.to_dtype(dtype)?;
    let sin = sin.to_dtype(dtype)?;

    // Reshape cos/sin for broadcasting: [1, 1, seq_len, dim/2]
    // Then repeat along last dim to match head_dim: [1, 1, seq_len, dim]
    let cos = Tensor::cat(&[&cos, &cos], D::Minus1)?.unsqueeze(0)?.unsqueeze(0)?;
    let sin = Tensor::cat(&[&sin, &sin], D::Minus1)?.unsqueeze(0)?.unsqueeze(0)?;

    // rotate_half: [-x2, x1]
    let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;

    // x * cos + rotated * sin
    let out = (x.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?;
    Ok(out)
}

#[cfg(all(test, feature = "candle-backend"))]
mod tests {
    use super::*;

    #[test]
    fn rope_shape_preserved() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(128, 4096, 10000.0, &device)?;

        let q = Tensor::randn(0.0f32, 1.0f32, (1, 32, 10, 128), &device)?;
        let k = Tensor::randn(0.0f32, 1.0f32, (1, 8, 10, 128), &device)?;
        let positions: Vec<usize> = (0..10).collect();

        let (q_rot, k_rot) = rope.apply(&q, &k, &positions)?;
        assert_eq!(q_rot.dims(), q.dims());
        assert_eq!(k_rot.dims(), k.dims());
        Ok(())
    }

    #[test]
    fn rope_position_0_is_identity_like() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(4, 16, 10000.0, &device)?;

        let q = Tensor::new(&[[[[1.0f32, 2.0, 3.0, 4.0]]]], &device)?;
        let k = Tensor::new(&[[[[1.0f32, 2.0, 3.0, 4.0]]]], &device)?;

        let (q_rot, _) = rope.apply(&q, &k, &[0])?;
        let expected = q.flatten_all()?.to_vec1::<f32>()?;
        let actual = q_rot.flatten_all()?.to_vec1::<f32>()?;

        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            let diff = (e - a).abs();
            assert!(diff < 1e-5, "mismatch at index {i}: expected {e}, got {a}");
        }
        Ok(())
    }

    #[test]
    fn rope_different_positions_differ() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(16, 128, 10000.0, &device)?;

        let q = Tensor::ones((1, 1, 1, 16), DType::F32, &device)?;
        let k = Tensor::ones((1, 1, 1, 16), DType::F32, &device)?;

        let (q_pos0, _) = rope.apply(&q, &k, &[0])?;
        let (q_pos1, _) = rope.apply(&q, &k, &[1])?;

        let v0 = q_pos0.flatten_all()?.to_vec1::<f32>()?;
        let v1 = q_pos1.flatten_all()?.to_vec1::<f32>()?;

        assert_ne!(v0, v1, "different positions should produce different embeddings");
        Ok(())
    }

    #[test]
    fn linear_scale_halves_rotary_phase() -> Result<()> {
        let device = Device::Cpu;
        let normal = RotaryEmbedding::new(4, 8, 10000.0, &device)?;
        let scaled = RotaryEmbedding::new_with_linear_scale(4, 8, 10000.0, 2.0, &device)?;
        let q = Tensor::new(&[[[[1.0f32, 2.0, 3.0, 4.0]]]], &device)?;
        let (expected, _) = normal.apply(&q, &q, &[1])?;
        let (actual, _) = scaled.apply(&q, &q, &[2])?;
        let diff = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "linear RoPE phase mismatch: {diff}");
        Ok(())
    }

    #[test]
    fn yarn_inv_freq_matches_transformers() {
        // `inv_freq[[0, 1, 8, 14, 16, 18, 20, 24, 28, 31]]` from Transformers for
        // Qwen2.5-0.5B (head_dim 64) and Qwen3-0.6B (head_dim 128), factor 4.
        let indices = [0, 1, 8, 14, 16, 18, 20, 24, 28, 31];
        for (dim, expected) in [
            (
                64,
                [
                    1.0,
                    0.6493816375732422,
                    0.03162277862429619,
                    0.0017785303061828017,
                    0.0005833333707414567,
                    0.0001757068675942719,
                    4.4456985051510856e-05,
                    7.905693564680405e-06,
                    1.405853367941745e-06,
                    3.8498163235090033e-07,
                ],
            ),
            (
                128,
                [
                    1.0,
                    0.8058422207832336,
                    0.17782793939113617,
                    0.04869675263762474,
                    0.03162277862429619,
                    0.02053525112569332,
                    0.01333521492779255,
                    0.005375321488827467,
                    0.0018482765881344676,
                    0.000802959781140089,
                ],
            ),
        ] {
            let yarn = YarnScaling {
                factor: 4.0,
                original_max_position_embeddings: 32768,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: YarnScaling::default_attention_factor(4.0),
            };
            assert!((yarn.attention_factor - 1.138629436111989).abs() < 1e-12);
            let actual = yarn.inv_freq(dim, 1e6);
            assert_eq!(actual.len(), dim / 2);
            for (index, expected) in indices.into_iter().zip(expected) {
                let error = (actual[index] - expected).abs() / expected;
                assert!(error < 1e-6, "dim {dim} index {index}: {} vs {expected}", actual[index]);
            }
        }
    }

    #[test]
    fn yarn_attention_factor_scales_rotary_values() -> Result<()> {
        let device = Device::Cpu;
        let yarn = YarnScaling {
            factor: 4.0,
            original_max_position_embeddings: 8,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.25,
        };
        let rope = RotaryEmbedding::new_with_yarn(4, 32, 10000.0, &yarn, &device)?;
        let q = Tensor::new(&[[[[1.0f32, 2.0, 3.0, 4.0]]]], &device)?;
        let (rotated, _) = rope.apply(&q, &q, &[0])?;
        assert_eq!(rotated.flatten_all()?.to_vec1::<f32>()?, [1.25, 2.5, 3.75, 5.0]);
        Ok(())
    }

    #[test]
    fn rope_apply_with_positions_tensor_matches_slice() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new(16, 128, 10000.0, &device)?;

        let q = Tensor::randn(0.0f32, 1.0f32, (1, 2, 4, 16), &device)?;
        let k = Tensor::randn(0.0f32, 1.0f32, (1, 2, 4, 16), &device)?;
        let positions = [0usize, 5, 17, 42];
        let pos_dev = Tensor::from_slice(&[0u32, 5, 17, 42], (4,), &device)?;

        let (q_ref, k_ref) = rope.apply(&q, &k, &positions)?;
        let (q_dev, k_dev) = rope.apply_with_positions_tensor(&q, &k, &pos_dev)?;

        let q_diff = (q_ref - q_dev)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let k_diff = (k_ref - k_dev)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(q_diff < 1e-6, "q mismatch: {q_diff}");
        assert!(k_diff < 1e-6, "k mismatch: {k_diff}");
        Ok(())
    }
}
