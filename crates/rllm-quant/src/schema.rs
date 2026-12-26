use anyhow::{Result, bail};
use rllm_core::config::{QuantizationConfig, QuantizationKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSchema {
    pub quant_method: Option<String>,
    pub format: Option<String>,
    pub weight_num_bits: Option<usize>,
    pub weight_strategy: Option<String>,
    pub weight_symmetric: Option<bool>,
    pub ignore: Vec<String>,
}

impl QuantSchema {
    /// Parse a Hugging Face quantization config without discarding ambiguous
    /// compressed-tensors layouts.  `from_hf_value` remains as a compatibility
    /// adapter for callers that only need best-effort schema discovery; model
    /// loading paths should use this strict entry point.
    pub fn parse_hf_value(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("quantization_config must be an object"))?;
        let quant_method =
            object.get("quant_method").and_then(Value::as_str).map(ToOwned::to_owned);
        let format =
            object.get("format").and_then(Value::as_str).map(|format| format.to_ascii_lowercase());
        let ignore = match object.get("ignore") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(values)) => values
                .iter()
                .map(|value| {
                    value.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                        anyhow::anyhow!("quantization_config.ignore entries must be strings")
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            Some(_) => bail!("quantization_config.ignore must be an array of strings"),
        };

        if let Some(value) = object.get("input_activations") {
            if !value.is_null() {
                bail!(
                    "unsupported quantization_config.input_activations: rLLM supports weight-only compressed-tensors layouts only"
                )
            }
        }

        let top_weights = object.get("weights");
        let groups = object.get("config_groups").and_then(Value::as_object);
        if object.contains_key("config_groups") && groups.is_none() {
            bail!("quantization_config.config_groups must be an object")
        }
        if top_weights.is_some() && groups.is_some() {
            bail!("quantization_config cannot specify both top-level weights and config_groups")
        }

        let mut weight_configs = Vec::new();
        if let Some(weights) = top_weights {
            weight_configs.push(parse_weights_config(weights, "weights")?);
        }
        if let Some(groups) = groups {
            if groups.is_empty() {
                bail!("quantization_config.config_groups must not be empty")
            }
            for (name, group) in groups {
                let group = group.as_object().ok_or_else(|| {
                    anyhow::anyhow!("quantization config group {name:?} must be an object")
                })?;
                if let Some(value) = group.get("input_activations") {
                    if !value.is_null() {
                        bail!(
                            "unsupported input_activations in quantization config group {name:?}: rLLM supports weight-only layouts only"
                        )
                    }
                }
                let weights = group.get("weights").ok_or_else(|| {
                    anyhow::anyhow!(
                        "quantization config group {name:?} is missing its weights layout"
                    )
                })?;
                weight_configs
                    .push(parse_weights_config(weights, &format!("config_groups.{name}.weights"))?);
            }
        }

        let first = weight_configs.first().cloned();
        if weight_configs.iter().skip(1).any(|config| Some(config) != first.as_ref()) {
            bail!(
                "quantization config groups have mixed or ambiguous weight layouts; rLLM requires one shared bits/strategy/symmetric layout"
            )
        }
        let (weight_num_bits, weight_strategy, weight_symmetric) = first
            .map(|config| (config.num_bits, config.strategy, config.symmetric))
            .unwrap_or((None, None, None));

        Ok(Self {
            quant_method,
            format,
            weight_num_bits,
            weight_strategy,
            weight_symmetric,
            ignore,
        })
    }

    pub fn from_hf_value(value: &Value) -> Option<Self> {
        Self::parse_hf_value(value).ok()
    }

    pub fn is_int8_weight_only(&self) -> bool {
        self.is_compressed_tensors_int8()
            && self.weight_num_bits.unwrap_or(8) == 8
            && self
                .weight_strategy
                .as_deref()
                .map(|strategy| strategy == "channel" || strategy == "tensor")
                .unwrap_or(true)
    }

    pub fn is_compressed_tensors_int8(&self) -> bool {
        self.quant_method
            .as_deref()
            .is_some_and(|method| method.eq_ignore_ascii_case("compressed-tensors"))
            || self.format.as_deref().is_some_and(|format| format == "int-quantized")
    }

    pub fn unsupported_int8_strategy(&self) -> Option<&str> {
        if !self.is_compressed_tensors_int8() || self.weight_num_bits.unwrap_or(8) != 8 {
            return None;
        }
        self.weight_strategy
            .as_deref()
            .filter(|strategy| *strategy != "channel" && *strategy != "tensor")
    }

    pub fn to_core_config(&self) -> Option<QuantizationConfig> {
        if self.is_int8_weight_only() {
            return Some(QuantizationConfig {
                kind: QuantizationKind::Int8,
                group_size: None,
                bits: Some(8),
            });
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WeightLayout {
    num_bits: Option<usize>,
    strategy: Option<String>,
    symmetric: Option<bool>,
}

fn parse_weights_config(value: &Value, path: &str) -> Result<WeightLayout> {
    let object = value.as_object().ok_or_else(|| anyhow::anyhow!("{path} must be an object"))?;
    let num_bits = match object.get("num_bits") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value.as_u64().ok_or_else(|| anyhow::anyhow!("{path}.num_bits must be an integer"))?
                as usize,
        ),
    };
    let strategy = match object.get("strategy") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("{path}.strategy must be a string"))?
                .to_ascii_lowercase(),
        ),
    };
    let symmetric = match object.get("symmetric") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value.as_bool().ok_or_else(|| anyhow::anyhow!("{path}.symmetric must be a boolean"))?,
        ),
    };
    Ok(WeightLayout { num_bits, strategy, symmetric })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compressed_tensors_int_quantized() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "weights": {
                        "num_bits": 8,
                        "strategy": "channel",
                        "symmetric": true
                    }
                }
            }
        });
        let schema = QuantSchema::from_hf_value(&value).unwrap();
        assert!(schema.is_int8_weight_only());
        assert_eq!(schema.ignore, vec!["lm_head"]);
        assert_eq!(schema.to_core_config().unwrap().kind, QuantizationKind::Int8);
    }

    #[test]
    fn accepts_asymmetric_int8() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "weights": {
                "num_bits": 8,
                "strategy": "channel",
                "symmetric": false
            }
        });
        let schema = QuantSchema::from_hf_value(&value).unwrap();
        assert!(schema.is_int8_weight_only());
    }

    #[test]
    fn accepts_tensor_strategy_int8() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "weights": {
                "num_bits": 8,
                "strategy": "tensor",
                "symmetric": true
            }
        });
        let schema = QuantSchema::from_hf_value(&value).unwrap();
        assert!(schema.is_int8_weight_only());
    }

    #[test]
    fn rejects_mixed_config_group_layouts() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "dense": {"weights": {"num_bits": 8, "strategy": "channel"}},
                "attention": {"weights": {"num_bits": 4, "strategy": "channel"}}
            }
        });
        let error = QuantSchema::parse_hf_value(&value).unwrap_err().to_string();
        assert!(error.contains("mixed or ambiguous"));
    }

    #[test]
    fn rejects_input_activation_quantization() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "weights": {"num_bits": 8, "strategy": "channel"},
            "input_activations": {"num_bits": 8, "strategy": "tensor"}
        });
        let error = QuantSchema::parse_hf_value(&value).unwrap_err().to_string();
        assert!(error.contains("input_activations"));
    }

    #[test]
    fn rejects_top_level_and_group_weight_layouts_together() {
        let value = serde_json::json!({
            "quant_method": "compressed-tensors",
            "weights": {"num_bits": 8, "strategy": "channel"},
            "config_groups": {
                "dense": {"weights": {"num_bits": 8, "strategy": "channel"}}
            }
        });
        assert!(QuantSchema::parse_hf_value(&value).is_err());
    }
}
