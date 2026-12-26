use std::collections::HashMap;

use anyhow::{Result, bail};
use candle_core::Tensor;
use rllm_core::{
    config::{QuantizationConfig, QuantizationKind},
    dtype::DType as RllmDType,
};

use crate::{
    int8::Int8WeightOnlyFactory,
    packed::{Fp8WeightOnlyFactory, PackedLinearFactory},
    qtensor::QuantTensor,
    schema::QuantSchema,
    unquant::UnquantizedFactory,
};

pub trait LinearMethod: Send + Sync {
    fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor>;
    fn in_features(&self) -> usize;
    fn out_features(&self) -> usize;

    fn weight(&self) -> Option<&Tensor> {
        None
    }

    fn is_quantized(&self) -> bool {
        false
    }
}

pub trait QuantMethodFactory: Send + Sync {
    fn build_linear(
        &self,
        prefix: &str,
        source: &mut WeightSource<'_>,
    ) -> Result<Box<dyn LinearMethod>>;

    fn kv_cache_dtype(&self) -> RllmDType {
        RllmDType::F16
    }
}

pub struct WeightSource<'a> {
    pub weights: &'a mut HashMap<String, Tensor>,
    pub quantized: &'a mut HashMap<String, QuantTensor>,
    pub gguf_weights:
        Option<&'a mut HashMap<String, std::sync::Arc<candle_core::quantized::QTensor>>>,
}

impl<'a> WeightSource<'a> {
    pub fn new(
        weights: &'a mut HashMap<String, Tensor>,
        quantized: &'a mut HashMap<String, QuantTensor>,
    ) -> Self {
        Self { weights, quantized, gguf_weights: None }
    }

    pub fn with_gguf(
        mut self,
        gguf_weights: &'a mut HashMap<String, std::sync::Arc<candle_core::quantized::QTensor>>,
    ) -> Self {
        self.gguf_weights = Some(gguf_weights);
        self
    }

    pub fn remove_tensor(&mut self, name: &str) -> Result<Tensor> {
        self.weights.remove(name).ok_or_else(|| anyhow::anyhow!("missing {name}"))
    }

    pub fn remove_quant_tensor(&mut self, name: &str) -> Result<QuantTensor> {
        self.quantized.remove(name).ok_or_else(|| anyhow::anyhow!("missing quantized {name}"))
    }

    pub fn has_quant_tensor(&self, name: &str) -> bool {
        self.quantized.contains_key(name)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    pub fn remove_gguf_tensor(
        &mut self,
        name: &str,
    ) -> Result<std::sync::Arc<candle_core::quantized::QTensor>> {
        self.gguf_weights
            .as_mut()
            .and_then(|w| w.remove(name))
            .ok_or_else(|| anyhow::anyhow!("missing GGUF tensor {name}"))
    }

    pub fn has_gguf_tensor(&self, name: &str) -> bool {
        self.gguf_weights.as_ref().is_some_and(|w| w.contains_key(name))
    }
}

pub fn factory_from_config(
    config: Option<&QuantizationConfig>,
    checkpoint_schema: Option<&QuantSchema>,
) -> Result<Box<dyn QuantMethodFactory>> {
    if let Some(schema) = checkpoint_schema {
        if schema.is_int8_weight_only() {
            let symmetric = schema.weight_symmetric.unwrap_or(true);
            let strategy = schema.weight_strategy.clone().unwrap_or_else(|| "channel".to_string());
            return Ok(Box::new(Int8WeightOnlyFactory::new(
                schema.ignore.clone(),
                true,
                symmetric,
                strategy,
            )));
        }
        if let Some(strategy) = schema.unsupported_int8_strategy() {
            bail!(
                "unsupported INT8 checkpoint weight strategy {strategy:?}; only per-channel and per-tensor INT8 weights are supported"
            );
        }
        if schema.is_compressed_tensors_int8() {
            bail!(
                "unsupported compressed-tensors checkpoint: only 8-bit per-channel or per-tensor weights are supported (format={:?}, bits={:?}, strategy={:?})",
                schema.format,
                schema.weight_num_bits,
                schema.weight_strategy
            );
        }
    }

    let Some(config) = config else {
        return Ok(Box::new(UnquantizedFactory));
    };

    match config.kind {
        QuantizationKind::None => Ok(Box::new(UnquantizedFactory)),
        QuantizationKind::GPTQ => Ok(Box::new(PackedLinearFactory::new(
            QuantizationKind::GPTQ,
            config.bits.unwrap_or(4),
            config.group_size.unwrap_or(128),
        ))),
        QuantizationKind::AWQ => Ok(Box::new(PackedLinearFactory::new(
            QuantizationKind::AWQ,
            config.bits.unwrap_or(4),
            config.group_size.unwrap_or(128),
        ))),
        QuantizationKind::FP8 => {
            if config.bits.is_some_and(|bits| bits != 8) {
                bail!("FP8 quantization requires 8 bits")
            }
            Ok(Box::new(Fp8WeightOnlyFactory))
        }
        QuantizationKind::Int8 | QuantizationKind::CompressedTensors => {
            Ok(Box::new(Int8WeightOnlyFactory::new(Vec::new(), false, true, "channel".to_string())))
        }
        QuantizationKind::MXFP8 | QuantizationKind::MXFP4 => {
            let bits = if config.kind == QuantizationKind::MXFP8 { 8 } else { 4 };
            let group_size = config.group_size.unwrap_or(32);
            Ok(Box::new(crate::mxfp::MxfpWeightOnlyFactory::new(bits, group_size)))
        }
        QuantizationKind::NVFP4 => {
            let group_size = config.group_size.unwrap_or(16);
            Ok(Box::new(crate::nvfp::NvfpWeightOnlyFactory::new(group_size)))
        }
        QuantizationKind::Gguf => Ok(Box::new(crate::gguf::GgufMethodFactory)),
        other => bail!("quantization kind {other:?} is not implemented by rllm-quant yet"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::{DType, Device, Tensor};

    use super::*;
    use crate::method::WeightSource;

    #[test]
    fn schema_factory_uses_unquantized_for_ignored_linear() -> Result<()> {
        let schema = QuantSchema {
            quant_method: Some("compressed-tensors".into()),
            format: Some("int-quantized".into()),
            weight_num_bits: Some(8),
            weight_strategy: Some("channel".into()),
            weight_symmetric: Some(true),
            ignore: vec!["lm_head".into()],
        };
        let factory = factory_from_config(None, Some(&schema))?;
        let device = Device::Cpu;
        let mut weights = HashMap::from([(
            "lm_head.weight".to_string(),
            Tensor::zeros((2, 2), DType::F32, &device)?,
        )]);
        let mut quantized = HashMap::new();
        let mut source = WeightSource::new(&mut weights, &mut quantized);

        let linear = factory.build_linear("lm_head", &mut source)?;

        assert!(linear.weight().is_some());
        assert_eq!(linear.in_features(), 2);
        assert_eq!(linear.out_features(), 2);
        Ok(())
    }

    #[test]
    fn schema_factory_accepts_tensor_strategy_int8() -> Result<()> {
        let schema = QuantSchema {
            quant_method: Some("compressed-tensors".into()),
            format: Some("int-quantized".into()),
            weight_num_bits: Some(8),
            weight_strategy: Some("tensor".into()),
            weight_symmetric: Some(true),
            ignore: Vec::new(),
        };

        let factory = factory_from_config(None, Some(&schema))?;
        assert!(factory.kv_cache_dtype() == rllm_core::dtype::DType::INT8);
        Ok(())
    }

    #[test]
    fn unsupported_compressed_tensor_bits_fail_explicitly() {
        let schema = QuantSchema {
            quant_method: Some("compressed-tensors".into()),
            format: Some("int-quantized".into()),
            weight_num_bits: Some(4),
            weight_strategy: Some("channel".into()),
            weight_symmetric: Some(true),
            ignore: Vec::new(),
        };
        let error = match factory_from_config(None, Some(&schema)) {
            Ok(_) => panic!("4-bit compressed-tensors checkpoint must be rejected"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("unsupported compressed-tensors checkpoint"));
    }

    #[test]
    fn generic_gptq_and_awq_paths_require_packed_tensors() -> Result<()> {
        for (kind, format) in [(QuantizationKind::GPTQ, "GPTQ"), (QuantizationKind::AWQ, "AWQ")] {
            let config = QuantizationConfig { kind, group_size: Some(128), bits: Some(4) };
            let factory = factory_from_config(Some(&config), None)?;
            let mut weights = HashMap::new();
            let mut quantized = HashMap::new();
            let mut source = WeightSource::new(&mut weights, &mut quantized);
            let error = match factory.build_linear("model.layers.0.proj", &mut source) {
                Ok(_) => panic!("generic {format} path must not use the unquantized factory"),
                Err(error) => error,
            };
            assert!(error.to_string().contains(format));
            assert!(error.to_string().contains("incomplete"));
        }
        Ok(())
    }

    #[test]
    fn generic_fp8_factory_requires_e4m3_weight_and_scale() -> Result<()> {
        let config =
            QuantizationConfig { kind: QuantizationKind::FP8, group_size: None, bits: Some(8) };
        let factory = factory_from_config(Some(&config), None)?;
        let device = Device::Cpu;
        let mut weights = HashMap::from([
            (
                "proj.weight".to_string(),
                Tensor::from_vec(vec![float8::F8E4M3::from_f32(1.0); 4], (2, 2), &device)?,
            ),
            ("proj.weight_scale".to_string(), Tensor::from_vec(vec![2.0f32], (1,), &device)?),
        ]);
        let mut quantized = HashMap::new();
        let mut source = WeightSource::new(&mut weights, &mut quantized);
        let linear = factory.build_linear("proj", &mut source)?;
        let input = Tensor::from_vec(vec![1.0f32, 1.0], (1, 2), &device)?;
        assert_eq!(linear.apply(&input)?.to_vec2::<f32>()?, vec![vec![4.0, 4.0]]);

        let mut missing_scale = HashMap::from([(
            "proj.weight".to_string(),
            Tensor::from_vec(vec![float8::F8E4M3::from_f32(1.0); 4], (2, 2), &device)?,
        )]);
        let mut missing_quantized = HashMap::new();
        let mut source = WeightSource::new(&mut missing_scale, &mut missing_quantized);
        let error = match factory.build_linear("proj", &mut source) {
            Ok(_) => panic!("FP8 factory must reject a missing scale"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("missing weight_scale"));

        let mut dense_weights = HashMap::from([(
            "proj.weight".to_string(),
            Tensor::from_vec(vec![1.0f32; 4], (2, 2), &device)?,
        )]);
        let mut dense_quantized = HashMap::new();
        let mut dense_source = WeightSource::new(&mut dense_weights, &mut dense_quantized);
        let dense = factory.build_linear("proj", &mut dense_source)?;
        assert!(!dense.is_quantized());
        Ok(())
    }
}
