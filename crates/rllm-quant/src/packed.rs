//! Packed GPTQ/AWQ linear methods.
//!
//! The CPU implementation is the correctness reference: it unpacks a
//! validated checkpoint once, caches the dense matrix, then uses Candle's
//! matmul for each application. The CUDA fast path is limited to the existing
//! 4-bit layouts and dtypes consumed by the packed GEMM kernels.

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use rllm_core::config::QuantizationKind;

use crate::method::{LinearMethod, QuantMethodFactory, WeightSource};

pub struct PackedLinearFactory {
    kind: QuantizationKind,
    bits: usize,
    group_size: usize,
}

impl PackedLinearFactory {
    pub fn new(kind: QuantizationKind, bits: usize, group_size: usize) -> Self {
        Self { kind, bits, group_size }
    }
}

impl QuantMethodFactory for PackedLinearFactory {
    fn build_linear(
        &self,
        prefix: &str,
        source: &mut WeightSource<'_>,
    ) -> Result<Box<dyn LinearMethod>> {
        ensure!(
            matches!(self.kind, QuantizationKind::GPTQ | QuantizationKind::AWQ),
            "packed factory requires GPTQ or AWQ, got {:?}",
            self.kind
        );
        let qweight_name = format!("{prefix}.qweight");
        let qzeros_name = format!("{prefix}.qzeros");
        let scales_name = format!("{prefix}.scales");
        let found = [
            source.has_tensor(&qweight_name),
            source.has_tensor(&qzeros_name),
            source.has_tensor(&scales_name),
        ];
        ensure!(
            found.iter().all(|found| *found),
            "incomplete {:?} packed linear {prefix:?}: expected qweight, qzeros, and scales",
            self.kind
        );
        let qweight = source.remove_tensor(&qweight_name)?;
        let qzeros = source.remove_tensor(&qzeros_name)?;
        let scales = source.remove_tensor(&scales_name)?;
        let g_idx = if self.kind == QuantizationKind::GPTQ {
            source.weights.remove(&format!("{prefix}.g_idx"))
        } else {
            ensure!(
                !source.has_tensor(&format!("{prefix}.g_idx")),
                "AWQ packed linear {prefix:?} must not contain GPTQ g_idx"
            );
            None
        };
        Ok(Box::new(PackedLinear::new(
            self.kind,
            self.bits,
            self.group_size,
            qweight,
            qzeros,
            scales,
            g_idx,
        )?))
    }
}

/// Factory for ordinary (tensor/channel scaled) FP8 E4M3 checkpoints.
/// Block-scaled DeepSeek layouts use a separate model-specific implementation.
pub struct Fp8WeightOnlyFactory;

impl QuantMethodFactory for Fp8WeightOnlyFactory {
    fn build_linear(
        &self,
        prefix: &str,
        source: &mut WeightSource<'_>,
    ) -> Result<Box<dyn LinearMethod>> {
        let weight_name = format!("{prefix}.weight");
        let scale_name = format!("{prefix}.weight_scale");
        let inverse_scale_name = format!("{prefix}.weight_scale_inv");
        let has_scale = source.has_tensor(&scale_name);
        let has_inverse_scale = source.has_tensor(&inverse_scale_name);
        let has_weight = source.has_tensor(&weight_name);
        ensure!(
            !(has_scale && has_inverse_scale),
            "FP8 linear {prefix:?} has both weight_scale and weight_scale_inv; layout is ambiguous"
        );
        if !has_scale && !has_inverse_scale {
            let weight = source
                .weights
                .get(&weight_name)
                .ok_or_else(|| anyhow::anyhow!("FP8 linear {prefix:?} is missing weight"))?;
            ensure!(
                has_weight && matches!(weight.dtype(), DType::F16 | DType::BF16 | DType::F32),
                "FP8 E4M3 linear {prefix:?} is missing weight_scale (or weight_scale_inv)"
            );
            return Ok(Box::new(crate::unquant::UnquantizedLinear::new(
                source.remove_tensor(&weight_name)?,
            )));
        }
        let weight = source.remove_tensor(&weight_name)?;
        let scale =
            source.remove_tensor(if has_scale { &scale_name } else { &inverse_scale_name })?;
        Ok(Box::new(Fp8WeightOnlyLinear::new(weight, scale)?))
    }
}

pub struct Fp8WeightOnlyLinear {
    weight: Tensor,
    scale: Tensor,
    in_features: usize,
    out_features: usize,
    dequantized: OnceLock<Tensor>,
}

impl Fp8WeightOnlyLinear {
    pub fn new(weight: Tensor, scale: Tensor) -> Result<Self> {
        ensure!(
            weight.dtype() == DType::F8E4M3,
            "FP8 checkpoint weight must be E4M3, got {:?}",
            weight.dtype()
        );
        ensure!(
            matches!(scale.dtype(), DType::F16 | DType::BF16 | DType::F32),
            "FP8 scale must use F16, BF16, or F32, got {:?}",
            scale.dtype()
        );
        ensure!(
            weight.device().same_device(scale.device()),
            "FP8 weight and scale must be on the same device"
        );
        let (out_features, in_features) = weight
            .dims2()
            .context("FP8 linear weight must have shape [out_features, in_features]")?;
        ensure!(in_features > 0 && out_features > 0, "FP8 weight dimensions must be nonzero");
        ensure!(
            matches!(scale.dims(), [] | [1] | [1, 1])
                || scale.dims() == [out_features]
                || scale.dims() == [out_features, 1],
            "FP8 scale must be tensor-wise scalar or channel-wise [{out_features}] / [{out_features}, 1], got {:?}",
            scale.dims()
        );
        let values =
            scale.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        ensure!(
            values.iter().all(|value| value.is_finite() && *value >= 0.0),
            "FP8 scales must be finite and nonnegative"
        );
        Ok(Self { weight, scale, in_features, out_features, dequantized: OnceLock::new() })
    }

    fn dense_weight(&self) -> candle_core::Result<&Tensor> {
        if self.dequantized.get().is_none() {
            let weight = self.weight.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let scale = self.scale.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let scale = match scale.dims() {
                [] => scale,
                [1] => scale.reshape((1, 1))?,
                [1, 1] => scale,
                [out] => scale.reshape((*out, 1))?,
                [out, 1] if *out == self.out_features => scale,
                dims => {
                    return Err(candle_core::Error::Msg(format!(
                        "invalid FP8 scale shape {dims:?}"
                    )));
                }
            };
            let dense = weight.broadcast_mul(&scale)?.to_device(self.weight.device())?;
            let _ = self.dequantized.set(dense);
        }
        self.dequantized
            .get()
            .ok_or_else(|| candle_core::Error::Msg("FP8 dense weight cache unavailable".into()))
    }
}

impl LinearMethod for Fp8WeightOnlyLinear {
    fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if x.dims().last().copied() != Some(self.in_features) {
            return Err(candle_core::Error::Msg(format!(
                "FP8 linear input width {:?} does not match expected {}",
                x.dims().last(),
                self.in_features
            )));
        }
        let weight = self.dense_weight()?.to_dtype(x.dtype())?;
        let dims = x.dims();
        let trailing = dims.len().saturating_sub(1);
        let rows: usize = dims[..trailing].iter().product();
        let output = x.reshape((rows, self.in_features))?.matmul(&weight.t()?)?;
        let mut output_shape = dims[..trailing].to_vec();
        output_shape.push(self.out_features);
        output.reshape(output_shape)
    }

    fn in_features(&self) -> usize {
        self.in_features
    }

    fn out_features(&self) -> usize {
        self.out_features
    }

    fn is_quantized(&self) -> bool {
        true
    }
}

pub struct PackedLinear {
    kind: QuantizationKind,
    bits: usize,
    group_size: usize,
    in_features: usize,
    out_features: usize,
    qweight: Tensor,
    qzeros: Tensor,
    scales: Tensor,
    g_idx: Option<Tensor>,
    dense_weight: OnceLock<Tensor>,
}

impl PackedLinear {
    pub fn new(
        kind: QuantizationKind,
        bits: usize,
        group_size: usize,
        qweight: Tensor,
        qzeros: Tensor,
        scales: Tensor,
        g_idx: Option<Tensor>,
    ) -> Result<Self> {
        ensure!(
            matches!(kind, QuantizationKind::GPTQ | QuantizationKind::AWQ),
            "packed linear only supports GPTQ and AWQ, got {kind:?}"
        );
        ensure!(bits == 4, "only 4-bit GPTQ/AWQ packed weights are supported, got {bits}");
        ensure!(group_size > 0, "packed linear group_size must be greater than zero");
        ensure!(
            matches!(qweight.dtype(), DType::I32 | DType::U32)
                && matches!(qzeros.dtype(), DType::I32 | DType::U32),
            "packed qweight and qzeros must use I32 or U32 words, got {:?} and {:?}",
            qweight.dtype(),
            qzeros.dtype()
        );
        ensure!(
            matches!(scales.dtype(), DType::F16 | DType::BF16 | DType::F32),
            "packed scales must use F16, BF16, or F32, got {:?}",
            scales.dtype()
        );
        ensure!(
            qweight.device().same_device(qzeros.device())
                && qweight.device().same_device(scales.device())
                && g_idx.as_ref().is_none_or(|idx| idx.device().same_device(qweight.device())),
            "all packed linear tensors must be on the same device"
        );

        let (in_features, out_features, groups) = match kind {
            QuantizationKind::GPTQ => {
                let (packed_in, out) = qweight
                    .dims2()
                    .context("GPTQ qweight must have shape [packed_in, out_features]")?;
                let input = packed_in.checked_mul(8).context("GPTQ input width overflow")?;
                ensure!(input > 0 && out > 0, "GPTQ packed dimensions must be nonzero");
                ensure!(
                    input % group_size == 0,
                    "GPTQ input width {input} must be divisible by group_size {group_size}"
                );
                ensure!(
                    out % 8 == 0,
                    "GPTQ output width {out} must be divisible by 8 for packed qzeros"
                );
                let groups = input / group_size;
                ensure!(
                    qzeros.dims() == [groups, out / 8],
                    "GPTQ qzeros must have shape [{groups}, {}], got {:?}",
                    out / 8,
                    qzeros.dims()
                );
                ensure!(
                    scales.dims() == [groups, out],
                    "GPTQ scales must have shape [{groups}, {out}], got {:?}",
                    scales.dims()
                );
                if let Some(idx) = &g_idx {
                    ensure!(
                        idx.dims() == [input],
                        "GPTQ g_idx must have shape [{input}], got {:?}",
                        idx.dims()
                    );
                    ensure!(
                        matches!(idx.dtype(), DType::I32 | DType::U32),
                        "GPTQ g_idx must be I32 or U32, got {:?}",
                        idx.dtype()
                    );
                }
                (input, out, groups)
            }
            QuantizationKind::AWQ => {
                let (input, packed_out) = qweight
                    .dims2()
                    .context("AWQ qweight must have shape [in_features, packed_out]")?;
                let out = packed_out.checked_mul(8).context("AWQ output width overflow")?;
                ensure!(input > 0 && out > 0, "AWQ packed dimensions must be nonzero");
                ensure!(
                    input % group_size == 0,
                    "AWQ input width {input} must be divisible by group_size {group_size}"
                );
                let groups = input / group_size;
                ensure!(
                    qzeros.dims() == [groups, packed_out],
                    "AWQ qzeros must have shape [{groups}, {packed_out}], got {:?}",
                    qzeros.dims()
                );
                ensure!(
                    scales.dims() == [groups, out],
                    "AWQ scales must have shape [{groups}, {out}], got {:?}",
                    scales.dims()
                );
                (input, out, groups)
            }
            _ => unreachable!(),
        };
        // Checkpoints store g_idx as I32, but the CUDA kernel reads U32 and
        // Candle has no I32 cast on CUDA, so normalize once on the host.
        let g_idx = match g_idx {
            Some(idx) if kind == QuantizationKind::GPTQ => {
                let values = read_indices(&idx)?;
                ensure!(
                    values.len() == in_features
                        && values.iter().all(|&group| (group as usize) < groups),
                    "GPTQ g_idx values must contain {in_features} entries in 0..{groups}"
                );
                Some(Tensor::from_vec(values, in_features, idx.device())?)
            }
            other => other,
        };
        let scale_values = scales
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        ensure!(
            scale_values.iter().all(|scale| scale.is_finite() && *scale >= 0.0),
            "packed scales must be finite and nonnegative"
        );
        Ok(Self {
            kind,
            bits,
            group_size,
            in_features,
            out_features,
            qweight,
            qzeros,
            scales,
            g_idx,
            dense_weight: OnceLock::new(),
        })
    }

    fn dense_weight(&self) -> candle_core::Result<&Tensor> {
        if self.dense_weight.get().is_none() {
            let weight = match self.kind {
                QuantizationKind::GPTQ => dequantize_gptq(
                    &self.qweight,
                    &self.qzeros,
                    &self.scales,
                    self.g_idx.as_ref(),
                    self.bits,
                    self.group_size,
                )?,
                QuantizationKind::AWQ => dequantize_awq(
                    &self.qweight,
                    &self.qzeros,
                    &self.scales,
                    self.bits,
                    self.group_size,
                )?,
                _ => unreachable!(),
            };
            let _ = self.dense_weight.set(weight);
        }
        self.dense_weight
            .get()
            .ok_or_else(|| candle_core::Error::Msg("packed dense weight cache unavailable".into()))
    }

    #[cfg(feature = "cuda")]
    fn try_cuda_apply(&self, x: &Tensor) -> candle_core::Result<Option<Tensor>> {
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
        if self.bits != 4
            || !matches!(x.dtype(), DType::F16 | DType::BF16)
            || self.scales.dtype() != DType::F16
            || !matches!(x.device(), Device::Cuda(_))
            || !x.device().same_device(self.qweight.device())
            || !x.device().same_device(self.qzeros.device())
            || !x.device().same_device(self.scales.device())
            || self.qweight.dtype() != DType::I32
            || self.qzeros.dtype() != DType::I32
            || self.g_idx.as_ref().is_some_and(|idx| !x.device().same_device(idx.device()))
        {
            return Ok(None);
        }
        let x_shape = x.dims();
        let trailing = x_shape.len().saturating_sub(1);
        let Some(rows) =
            x_shape[..trailing].iter().try_fold(1usize, |rows, &dim| rows.checked_mul(dim))
        else {
            return Ok(None);
        };
        if x_shape.last().copied() != Some(self.in_features) || rows == 0 {
            return Ok(None);
        }
        // The kernels use a 16x16 block and pass block counts through CUDA's
        // grid dimensions. Fall back cleanly when a valid tensor is too large
        // for the kernel launch geometry on supported CUDA devices.
        if rows.div_ceil(16) > 65_535 || self.out_features.div_ceil(16) > i32::MAX as usize {
            return Ok(None);
        }
        // The kernels read F16. Convert BF16 activations around them instead of
        // falling back to dense weights, which would lose the memory saving.
        let input_dtype = x.dtype();
        let x = x.to_dtype(DType::F16)?.contiguous()?;
        let qweight = self.qweight.contiguous()?;
        let qzeros = self.qzeros.contiguous()?;
        let scales = self.scales.contiguous()?;
        let g_idx = match self.kind {
            QuantizationKind::GPTQ => Some(match &self.g_idx {
                Some(idx) => idx.contiguous()?,
                None => Tensor::from_vec(
                    (0..self.in_features).map(|i| (i / self.group_size) as u32).collect::<Vec<_>>(),
                    self.in_features,
                    x.device(),
                )?,
            }),
            _ => None,
        };

        let (x_storage, x_layout) = x.storage_and_layout();
        let (qw_storage, qw_layout) = qweight.storage_and_layout();
        let (qz_storage, qz_layout) = qzeros.storage_and_layout();
        let (sc_storage, sc_layout) = scales.storage_and_layout();
        let candle_core::Storage::Cuda(xs) = &*x_storage else { return Ok(None) };
        let candle_core::Storage::Cuda(qws) = &*qw_storage else { return Ok(None) };
        let candle_core::Storage::Cuda(qzs) = &*qz_storage else { return Ok(None) };
        let candle_core::Storage::Cuda(ss) = &*sc_storage else { return Ok(None) };
        if !x_layout.is_contiguous()
            || !qw_layout.is_contiguous()
            || !qz_layout.is_contiguous()
            || !sc_layout.is_contiguous()
        {
            return Ok(None);
        }
        let device = xs.device.clone();
        let stream = device.cuda_stream();
        let x_slice = xs.as_cuda_slice::<half::f16>()?;
        let qw_slice = qws.as_cuda_slice::<i32>()?;
        let qz_slice = qzs.as_cuda_slice::<i32>()?;
        let s_slice = ss.as_cuda_slice::<half::f16>()?;
        let out_len = rows.checked_mul(self.out_features).ok_or_else(|| {
            candle_core::Error::Msg("packed CUDA output element count overflow".into())
        })?;
        let mut out_slice = unsafe { device.alloc::<half::f16>(out_len)? };
        let stream_ptr = stream.cu_stream() as usize;
        let rows_i64 = i64::try_from(rows)
            .map_err(|_| candle_core::Error::Msg("packed CUDA row count exceeds i64".into()))?;
        let in_i64 = i64::try_from(self.in_features)
            .map_err(|_| candle_core::Error::Msg("packed CUDA input width exceeds i64".into()))?;
        let out_i64 = i64::try_from(self.out_features)
            .map_err(|_| candle_core::Error::Msg("packed CUDA output width exceeds i64".into()))?;
        let groups_i64 = i64::try_from(self.in_features / self.group_size)
            .map_err(|_| candle_core::Error::Msg("packed CUDA group count exceeds i64".into()))?;
        let group_size_i64 = i64::try_from(self.group_size)
            .map_err(|_| candle_core::Error::Msg("packed CUDA group size exceeds i64".into()))?;
        {
            let (px, _gx) = x_slice.device_ptr(&stream);
            let (pqw, _gqw) = qw_slice.device_ptr(&stream);
            let (pqz, _gqz) = qz_slice.device_ptr(&stream);
            let (ps, _gs) = s_slice.device_ptr(&stream);
            let (out_ptr, _out_guard) = out_slice.device_ptr_mut(&stream);
            let px = unsafe { (px as *const half::f16).add(x_layout.start_offset()) };
            let pqw = unsafe { (pqw as *const i32).add(qw_layout.start_offset()) };
            let pqz = unsafe { (pqz as *const i32).add(qz_layout.start_offset()) };
            let ps = unsafe { (ps as *const half::f16).add(sc_layout.start_offset()) };

            unsafe {
                match self.kind {
                    QuantizationKind::GPTQ => {
                        let g_idx = g_idx.as_ref().expect("GPTQ g_idx prepared");
                        let (storage, g_layout) = g_idx.storage_and_layout();
                        let candle_core::Storage::Cuda(gs) = &*storage else {
                            return Ok(None);
                        };
                        let g_slice = gs.as_cuda_slice::<u32>()?;
                        let (pg, _gg) = g_slice.device_ptr(&stream);
                        let pg = (pg as *const u32).add(g_layout.start_offset());
                        rllm_kernels::cuda::gptq_gemm_f16(
                            px as *const u16,
                            pqw,
                            pqz,
                            ps as *const u16,
                            pg,
                            out_ptr as *mut u16,
                            rows_i64,
                            in_i64,
                            out_i64,
                            groups_i64,
                            group_size_i64,
                            stream_ptr,
                        )
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    }
                    QuantizationKind::AWQ => rllm_kernels::cuda::awq_gemm_f16(
                        px as *const u16,
                        pqw,
                        pqz,
                        ps as *const u16,
                        out_ptr as *mut u16,
                        rows_i64,
                        in_i64,
                        out_i64,
                        groups_i64,
                        group_size_i64,
                        stream_ptr,
                    )
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
                    _ => unreachable!(),
                }
            }
        }
        let output = Tensor::from_storage(
            candle_core::Storage::Cuda(candle_core::cuda_backend::CudaStorage::wrap_cuda_slice(
                out_slice, device,
            )),
            (rows, self.out_features),
            candle_core::op::BackpropOp::none(),
            false,
        );
        let mut shape = x_shape[..trailing].to_vec();
        shape.push(self.out_features);
        output.reshape(shape)?.to_dtype(input_dtype).map(Some)
    }
}

impl LinearMethod for PackedLinear {
    fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if x.dims().last().copied() != Some(self.in_features) {
            return Err(candle_core::Error::Msg(format!(
                "packed linear input width {:?} does not match expected {}",
                x.dims().last(),
                self.in_features
            )));
        }
        #[cfg(feature = "cuda")]
        if let Some(output) = self.try_cuda_apply(x)? {
            return Ok(output);
        }
        let weight = self.dense_weight()?.to_dtype(x.dtype())?;
        let dims = x.dims();
        let trailing = dims.len().saturating_sub(1);
        let rows: usize = dims[..trailing].iter().product();
        let output = x.reshape((rows, self.in_features))?.matmul(&weight.t()?)?;
        let mut out_shape = dims[..trailing].to_vec();
        out_shape.push(self.out_features);
        output.reshape(out_shape)
    }

    fn in_features(&self) -> usize {
        self.in_features
    }

    fn out_features(&self) -> usize {
        self.out_features
    }

    fn is_quantized(&self) -> bool {
        true
    }
}

pub fn dequantize_gptq(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    g_idx: Option<&Tensor>,
    bits: usize,
    group_size: usize,
) -> candle_core::Result<Tensor> {
    let linear = PackedLinear::new(
        QuantizationKind::GPTQ,
        bits,
        group_size,
        qweight.clone(),
        qzeros.clone(),
        scales.clone(),
        g_idx.cloned(),
    )
    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    dequantize_validated(&linear)
}

pub fn dequantize_awq(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    bits: usize,
    group_size: usize,
) -> candle_core::Result<Tensor> {
    let linear = PackedLinear::new(
        QuantizationKind::AWQ,
        bits,
        group_size,
        qweight.clone(),
        qzeros.clone(),
        scales.clone(),
        None,
    )
    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    dequantize_validated(&linear)
}

fn dequantize_validated(linear: &PackedLinear) -> candle_core::Result<Tensor> {
    let qweight = words_2d(&linear.qweight)?;
    let qzeros = words_2d(&linear.qzeros)?;
    let scales = linear.scales.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let g_idx = if linear.kind == QuantizationKind::GPTQ {
        Some(linear.g_idx.as_ref().map(read_indices).transpose()?.unwrap_or_else(|| {
            (0..linear.in_features).map(|i| (i / linear.group_size) as u32).collect()
        }))
    } else {
        None
    };
    let mut dense = vec![0f32; linear.out_features * linear.in_features];
    for input in 0..linear.in_features {
        for output in 0..linear.out_features {
            let (q, zero, group) = match linear.kind {
                QuantizationKind::GPTQ => {
                    let word = qweight[input / 8][output];
                    let q = ((word >> ((input % 8) * 4)) & 0xf) as i32;
                    let z_word =
                        qzeros[g_idx.as_ref().expect("GPTQ indices")[input] as usize][output / 8];
                    let zero = (((z_word >> ((output % 8) * 4)) & 0xf) as i32) + 1;
                    (q, zero, g_idx.as_ref().expect("GPTQ indices")[input] as usize)
                }
                QuantizationKind::AWQ => {
                    const AWQ_NIBBLE_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
                    let nibble = AWQ_NIBBLE_ORDER[output % 8];
                    let word = qweight[input][output / 8];
                    let q = ((word >> (nibble * 4)) & 0xf) as i32;
                    let z_word = qzeros[input / linear.group_size][output / 8];
                    let zero = ((z_word >> (nibble * 4)) & 0xf) as i32;
                    (q, zero, input / linear.group_size)
                }
                _ => unreachable!(),
            };
            dense[output * linear.in_features + input] = (q - zero) as f32 * scales[group][output];
        }
    }
    let target_device = linear.qweight.device();
    let target_dtype = linear.scales.dtype();
    Tensor::from_vec(dense, (linear.out_features, linear.in_features), &Device::Cpu)?
        .to_dtype(target_dtype)?
        .to_device(target_device)
}

fn words_2d(tensor: &Tensor) -> candle_core::Result<Vec<Vec<u32>>> {
    let tensor = tensor.to_device(&Device::Cpu)?.contiguous()?;
    match tensor.dtype() {
        DType::I32 => Ok(tensor
            .to_vec2::<i32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|word| word as u32).collect())
            .collect()),
        DType::U32 => tensor.to_vec2::<u32>(),
        dtype => Err(candle_core::Error::Msg(format!(
            "packed word tensor must be I32 or U32, got {dtype:?}"
        ))),
    }
}

fn read_indices(tensor: &Tensor) -> candle_core::Result<Vec<u32>> {
    let tensor = tensor.to_device(&Device::Cpu)?.contiguous()?;
    match tensor.dtype() {
        DType::I32 => Ok(tensor.to_vec1::<i32>()?.into_iter().map(|idx| idx as u32).collect()),
        DType::U32 => tensor.to_vec1::<u32>(),
        dtype => {
            Err(candle_core::Error::Msg(format!("GPTQ g_idx must be I32 or U32, got {dtype:?}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor_i32(values: Vec<i32>, shape: (usize, usize)) -> Tensor {
        Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn gptq_nibbles_and_plus_one_zero_decode() -> Result<()> {
        // in=8, out=8, one group. Each packed word has input nibbles 0..7.
        let qweight = tensor_i32(vec![0x7654_3210; 8], (1, 8));
        let qzeros = tensor_i32(vec![0x0000_0000], (1, 1));
        let scales = Tensor::from_vec(vec![2.0f32; 8], (1, 8), &Device::Cpu)?;
        let weight = dequantize_gptq(&qweight, &qzeros, &scales, None, 4, 8)?;
        let values = weight.to_vec2::<f32>()?;
        let expected = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
        for row in values {
            assert_eq!(row, expected);
        }
        Ok(())
    }

    #[test]
    fn awq_nibble_order_and_zero_decode() -> Result<()> {
        let qweight = tensor_i32(vec![0x7654_3210; 8], (8, 1));
        let qzeros = tensor_i32(vec![0], (1, 1));
        let scales = Tensor::from_vec(vec![1.0f32; 8], (1, 8), &Device::Cpu)?;
        let weight = dequantize_awq(&qweight, &qzeros, &scales, 4, 8)?;
        let values = weight.to_vec2::<f32>()?;
        let expected = [0., 4., 1., 5., 2., 6., 3., 7.];
        for (output, row) in values.iter().enumerate() {
            for value in row {
                assert_eq!(*value, expected[output]);
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_incomplete_qzero_geometry() {
        let qweight = tensor_i32(vec![0; 8], (1, 8));
        let qzeros = tensor_i32(vec![0; 2], (1, 2));
        let scales = Tensor::from_vec(vec![1.0f32; 8], (1, 8), &Device::Cpu).unwrap();
        let error =
            match PackedLinear::new(QuantizationKind::GPTQ, 4, 8, qweight, qzeros, scales, None) {
                Ok(_) => panic!("incorrect GPTQ qzeros geometry must fail"),
                Err(error) => error,
            };
        assert!(error.to_string().contains("qzeros"));
    }

    #[test]
    fn fp8_channel_scales_dequantize_once_and_apply() -> Result<()> {
        let values =
            [1.0f32, 2.0, 3.0, 4.0].into_iter().map(float8::F8E4M3::from_f32).collect::<Vec<_>>();
        let weight = Tensor::from_vec(values, (2, 2), &Device::Cpu)?;
        let scale = Tensor::from_vec(vec![2.0f32, 0.5], (2,), &Device::Cpu)?;
        let linear = Fp8WeightOnlyLinear::new(weight, scale)?;
        let input = Tensor::from_vec(vec![1.0f32, 1.0], (1, 2), &Device::Cpu)?;
        let output = linear.apply(&input)?.to_vec2::<f32>()?;
        assert!((output[0][0] - 6.0).abs() < 1e-5);
        assert!((output[0][1] - 3.5).abs() < 1e-5);
        assert!(linear.is_quantized());
        Ok(())
    }

    #[test]
    fn fp8_rejects_block_scales_in_generic_linear() {
        let weight = Tensor::zeros((8, 8), DType::F8E4M3, &Device::Cpu).unwrap();
        let block_scales = Tensor::ones((2, 2), DType::F32, &Device::Cpu).unwrap();
        let error = match Fp8WeightOnlyLinear::new(weight, block_scales) {
            Ok(_) => panic!("generic FP8 linear must reject block scale geometry"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("scale must be tensor-wise scalar or channel-wise"));
    }

    #[test]
    fn accepts_qwen_awq_checkpoint_geometry_and_f16_scales() -> Result<()> {
        let device = Device::Cpu;
        let mut weights = std::collections::HashMap::from([
            ("proj.qweight".to_string(), Tensor::zeros((896, 112), DType::I32, &device)?),
            ("proj.qzeros".to_string(), Tensor::zeros((7, 112), DType::I32, &device)?),
            ("proj.scales".to_string(), Tensor::ones((7, 896), DType::F16, &device)?),
        ]);
        let mut quantized = std::collections::HashMap::new();
        let factory = PackedLinearFactory::new(QuantizationKind::AWQ, 4, 128);
        let linear =
            factory.build_linear("proj", &mut WeightSource::new(&mut weights, &mut quantized))?;
        assert_eq!(linear.in_features(), 896);
        assert_eq!(linear.out_features(), 896);
        let input = Tensor::ones((1, 896), DType::F32, &device)?;
        let output = linear.apply(&input)?.to_vec2::<f32>()?;
        assert!(output[0].iter().all(|value| value.abs() < 1e-6));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gptq_awq_match_cpu_reference_for_packing_and_group_indices() -> Result<()> {
        let Some(device) = crate::cuda_test_device() else { return Ok(()) };
        let input_values = (0..16).map(|i| (i as f32 - 5.0) / 7.0).collect::<Vec<_>>();
        let input_cpu = Tensor::from_vec(input_values.clone(), (2, 8), &Device::Cpu)?;
        let input_gpu = input_cpu.to_dtype(DType::F16)?.to_device(&device)?;

        // Give each group different zeros and scales, and permute GPTQ's
        // g_idx so a kernel that assumes contiguous groups produces a mismatch.
        let gptq_qweight = tensor_i32(vec![0x7654_3210; 8], (1, 8));
        let gptq_qzeros = tensor_i32(vec![0x1111_1111, 0x2222_2222], (2, 1));
        let gptq_scales = Tensor::from_vec(
            (0..16).map(|i| (i + 1) as f32 / 8.0).collect::<Vec<_>>(),
            (2, 8),
            &Device::Cpu,
        )?
        .to_dtype(DType::F16)?;
        // Real checkpoints store g_idx as I32.
        let g_idx = tensor_i32(vec![1, 0, 1, 0, 1, 0, 1, 0], (1, 8)).flatten_all()?;
        let gptq_cpu = PackedLinear::new(
            QuantizationKind::GPTQ,
            4,
            4,
            gptq_qweight.clone(),
            gptq_qzeros.clone(),
            gptq_scales.clone(),
            Some(g_idx.clone()),
        )?;
        let expected_gptq = gptq_cpu.apply(&input_cpu)?.to_vec2::<f32>()?;
        let gptq_gpu = PackedLinear::new(
            QuantizationKind::GPTQ,
            4,
            4,
            gptq_qweight.to_device(&device)?,
            gptq_qzeros.to_device(&device)?,
            gptq_scales.to_device(&device)?,
            Some(g_idx.to_device(&device)?),
        )?;
        let direct_gptq = gptq_gpu
            .try_cuda_apply(&input_gpu)?
            .expect("eligible GPTQ input must select the packed CUDA kernel");
        assert!(matches!(direct_gptq.device(), Device::Cuda(_)));
        let actual_gptq =
            direct_gptq.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (actual_row, expected_row) in actual_gptq.iter().zip(&expected_gptq) {
            for (actual, expected) in actual_row.iter().zip(expected_row) {
                assert!((actual - expected).abs() < 0.15, "GPTQ CUDA {actual} != CPU {expected}");
            }
        }

        // BF16 models must also use the packed kernel, not the dense fallback.
        let bf16_gptq = gptq_gpu
            .try_cuda_apply(&input_cpu.to_dtype(DType::BF16)?.to_device(&device)?)?
            .expect("BF16 input must select the packed CUDA kernel");
        assert_eq!(bf16_gptq.dtype(), DType::BF16);
        let bf16_gptq =
            bf16_gptq.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (actual, expected) in bf16_gptq.iter().flatten().zip(expected_gptq.iter().flatten()) {
            let tolerance = 0.15 + expected.abs() * 0.01;
            assert!((actual - expected).abs() < tolerance, "BF16 {actual} != CPU {expected}");
        }

        // AWQ stores each output's nibble in the interleaved order
        // [0, 4, 1, 5, 2, 6, 3, 7]. Distinct zeros/scales make that mapping
        // observable across output channels.
        let awq_qweight = tensor_i32(vec![0x7654_3210; 8], (8, 1));
        let awq_qzeros = tensor_i32(vec![0x1111_1111, 0x2222_2222], (2, 1));
        let awq_scales = Tensor::from_vec(
            (0..16).map(|i| (i + 1) as f32 / 8.0).collect::<Vec<_>>(),
            (2, 8),
            &Device::Cpu,
        )?
        .to_dtype(DType::F16)?;
        let awq_cpu = PackedLinear::new(
            QuantizationKind::AWQ,
            4,
            4,
            awq_qweight.clone(),
            awq_qzeros.clone(),
            awq_scales.clone(),
            None,
        )?;
        let expected_awq = awq_cpu.apply(&input_cpu)?.to_vec2::<f32>()?;
        let awq_gpu = PackedLinear::new(
            QuantizationKind::AWQ,
            4,
            4,
            awq_qweight.to_device(&device)?,
            awq_qzeros.to_device(&device)?,
            awq_scales.to_device(&device)?,
            None,
        )?;
        let direct_awq = awq_gpu
            .try_cuda_apply(&input_gpu)?
            .expect("eligible AWQ input must select the packed CUDA kernel");
        assert!(matches!(direct_awq.device(), Device::Cuda(_)));
        let actual_awq =
            direct_awq.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (actual_row, expected_row) in actual_awq.iter().zip(&expected_awq) {
            for (actual, expected) in actual_row.iter().zip(expected_row) {
                assert!((actual - expected).abs() < 0.15, "AWQ CUDA {actual} != CPU {expected}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fp8_e4m3_tensor_and_channel_scales_match_cpu_matmul() -> Result<()> {
        let Some(device) = crate::cuda_test_device() else { return Ok(()) };
        let weights = [1.0f32, -2.0, 3.0, 0.5, -1.5, 2.5];
        let fp8 = weights.iter().copied().map(float8::F8E4M3::from_f32).collect::<Vec<_>>();
        let cpu_weight = Tensor::from_vec(fp8, (2, 3), &Device::Cpu)?;
        let input_values = [0.5f32, -1.0, 2.0, 1.5, 0.25, -0.5];
        let input_cpu = Tensor::from_vec(input_values.to_vec(), (2, 3), &Device::Cpu)?;
        let input_gpu = input_cpu.to_device(&device)?;

        for scales in [
            Tensor::from_vec(vec![0.75f32], (1,), &Device::Cpu)?,
            Tensor::from_vec(vec![0.5f32, 1.25], (2,), &Device::Cpu)?,
        ] {
            let cpu = Fp8WeightOnlyLinear::new(cpu_weight.clone(), scales.clone())?;
            let gpu = Fp8WeightOnlyLinear::new(
                cpu_weight.to_device(&device)?,
                scales.to_device(&device)?,
            )?;
            let expected = cpu.apply(&input_cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            let actual_tensor = gpu.apply(&input_gpu)?;
            assert!(matches!(actual_tensor.device(), Device::Cuda(_)));
            let actual =
                actual_tensor.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            for (row, (actual_row, expected_row)) in actual.iter().zip(&expected).enumerate() {
                for (column, (actual, expected)) in actual_row.iter().zip(expected_row).enumerate()
                {
                    assert!(
                        (actual - expected).abs() <= 0.01 * expected.abs().max(1.0),
                        "FP8 E4M3 mismatch at ({row}, {column}): CPU {expected}, CUDA {actual}"
                    );
                }
            }
        }
        Ok(())
    }
}
