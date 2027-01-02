#[cfg(feature = "candle-backend")]
use std::io::{self, IsTerminal, Write};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
#[cfg(feature = "candle-backend")]
use candle_core::Device;
#[cfg(feature = "candle-backend")]
use rllm_quant::{QuantSchema, QuantTensor};
#[cfg(feature = "candle-backend")]
use safetensors::tensor::{Dtype as SafeTensorDtype, SafeTensors, TensorView};

#[cfg(feature = "candle-backend")]
#[derive(Clone)]
pub struct WeightMap {
    pub weights: HashMap<String, candle_core::Tensor>,
    pub quantized: HashMap<String, QuantTensor>,
    pub gguf_weights: HashMap<String, std::sync::Arc<candle_core::quantized::QTensor>>,
    pub quant_schema: Option<QuantSchema>,
    pub device: Device,
}

/// Reject quantization configurations that silently loaded no quantized
/// projections, and catch quantization tensors that model construction did
/// not consume (usually a malformed or out-of-range projection name).
#[cfg(feature = "candle-backend")]
pub(crate) fn validate_quantized_checkpoint(
    config: &rllm_core::config::ModelConfig,
    quantized_linears: usize,
    weights: &WeightMap,
) -> Result<()> {
    use rllm_core::config::QuantizationKind;

    let Some(quantization) = config.quantization.as_ref() else { return Ok(()) };
    if !matches!(
        quantization.kind,
        QuantizationKind::GPTQ | QuantizationKind::AWQ | QuantizationKind::FP8
    ) {
        return Ok(());
    }
    anyhow::ensure!(
        quantized_linears > 0,
        "{} checkpoint declares {:?} quantization but loaded zero quantized projections",
        config.architecture,
        quantization.kind
    );

    let names = weights.unconsumed_names();
    let orphaned = names
        .iter()
        .filter(|name| match quantization.kind {
            QuantizationKind::GPTQ | QuantizationKind::AWQ => {
                [".qweight", ".qzeros", ".scales", ".g_idx"]
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
            }
            QuantizationKind::FP8 => {
                [".weight_scale", ".weight_scale_inv"].iter().any(|suffix| name.ends_with(suffix))
            }
            _ => false,
        })
        .cloned()
        .chain(if matches!(quantization.kind, QuantizationKind::GPTQ | QuantizationKind::AWQ) {
            weights
                .quantized
                .keys()
                .filter(|name| name.ends_with(".weight"))
                .cloned()
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        })
        .collect::<Vec<_>>();
    anyhow::ensure!(
        orphaned.is_empty(),
        "{} checkpoint has unconsumed {:?} quantization tensors: {}",
        config.architecture,
        quantization.kind,
        orphaned.join(", ")
    );
    Ok(())
}

#[cfg(feature = "candle-backend")]
impl WeightMap {
    /// Returns true when all weights have been consumed.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty() && self.quantized.is_empty() && self.gguf_weights.is_empty()
    }

    /// Shrink HashMap capacity to match length, releasing excess allocation.
    pub fn shrink_to_fit(&mut self) {
        self.weights.shrink_to_fit();
        self.quantized.shrink_to_fit();
        self.gguf_weights.shrink_to_fit();
    }

    /// Drain and return any unconsumed tensor names (for diagnostic logging).
    pub fn unconsumed_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.weights.keys().cloned().collect();
        names.extend(self.quantized.keys().cloned());
        names.extend(self.gguf_weights.keys().cloned());
        names.sort();
        names
    }
}

/// Convert every floating-point weight to `dtype`. Returns how many changed.
#[cfg(feature = "candle-backend")]
pub fn convert_float_weights(weights: &mut WeightMap, dtype: candle_core::DType) -> Result<usize> {
    use candle_core::DType;
    let mut converted = 0;
    for tensor in weights.weights.values_mut() {
        if matches!(tensor.dtype(), DType::F16 | DType::BF16 | DType::F32)
            && tensor.dtype() != dtype
        {
            *tensor = tensor.to_dtype(dtype)?;
            converted += 1;
        }
    }
    Ok(converted)
}

/// Candle's CPU matmul currently accepts F32 but not F16/BF16. Promote the
/// floating checkpoint weights when the inference backend is CPU (including
/// native macOS builds) so standard Hugging Face BF16 checkpoints can run.
#[cfg(feature = "candle-backend")]
pub fn promote_cpu_weights_to_f32(weights: &mut WeightMap) -> Result<usize> {
    convert_float_weights(weights, candle_core::DType::F32)
}

/// Load weights from a local directory containing SafeTensors files.
///
/// When `load_device` is `Some`, tensors are loaded onto that device instead of
/// `serve_device`.  Used by the INT8 path to load weights to CPU first, avoiding
/// a full-size BF16 allocation on the GPU.
#[cfg(feature = "candle-backend")]
pub fn load_weights_from_dir(
    model_dir: &Path,
    serve_device: &Device,
    load_device: Option<&Device>,
) -> Result<WeightMap> {
    let effective_device = load_device.unwrap_or(serve_device);
    let shard_paths = find_safetensor_shards(model_dir)?;
    let mut weights = HashMap::new();
    let mut quantized = HashMap::new();
    let quant_schema = load_checkpoint_quant_schema(model_dir)?;

    tracing::debug!(
        model_dir = %model_dir.display(),
        num_shards = shard_paths.len(),
        "loading SafeTensors shards"
    );
    for shard_path in &shard_paths {
        tracing::debug!(shard = %shard_path.display(), "loading SafeTensors shard");
        let (shard_weights, shard_quantized) = load_safetensors_shard(shard_path, effective_device)
            .with_context(|| format!("loading shard {}", shard_path.display()))?;
        tracing::debug!(
            shard = %shard_path.display(),
            tensors = shard_weights.len(),
            quantized_tensors = shard_quantized.len(),
            "SafeTensors shard loaded"
        );
        weights.extend(shard_weights);
        quantized.extend(shard_quantized);
    }

    tracing::info!(
        "loaded {} candle tensors and {} raw INT8 tensors from {} shard(s)",
        weights.len(),
        quantized.len(),
        shard_paths.len()
    );

    Ok(WeightMap {
        weights,
        quantized,
        gguf_weights: HashMap::new(),
        quant_schema,
        device: serve_device.clone(),
    })
}

#[cfg(feature = "candle-backend")]
pub(crate) fn load_safetensors_shard(
    shard_path: &Path,
    device: &Device,
) -> Result<(HashMap<String, candle_core::Tensor>, HashMap<String, QuantTensor>)> {
    let data =
        std::fs::read(shard_path).with_context(|| format!("reading {}", shard_path.display()))?;
    let safetensors = SafeTensors::deserialize(&data)
        .with_context(|| format!("parsing SafeTensors header {}", shard_path.display()))?;
    let mut weights = HashMap::new();
    let mut quantized = HashMap::new();

    for (name, view) in safetensors.tensors() {
        if view.dtype() == SafeTensorDtype::I8 {
            let q = QuantTensor::from_i8_bytes(view.data(), view.shape().to_vec(), device)
                .with_context(|| format!("loading raw INT8 tensor {name}"))?;
            quantized.insert(name, q);
        } else {
            let tensor = load_non_i8_view(&view, device)
                .with_context(|| format!("loading tensor {name}"))?;
            weights.insert(name, tensor);
        }
    }

    Ok((weights, quantized))
}

#[cfg(feature = "candle-backend")]
pub(crate) fn load_non_i8_view(
    view: &TensorView<'_>,
    device: &Device,
) -> candle_core::Result<candle_core::Tensor> {
    let dtype = match view.dtype() {
        SafeTensorDtype::U8 => candle_core::DType::U8,
        SafeTensorDtype::U32 => candle_core::DType::U32,
        SafeTensorDtype::I16 => candle_core::DType::I16,
        SafeTensorDtype::I32 => candle_core::DType::I32,
        SafeTensorDtype::I64 => candle_core::DType::I64,
        SafeTensorDtype::BF16 => candle_core::DType::BF16,
        SafeTensorDtype::F16 => candle_core::DType::F16,
        SafeTensorDtype::F32 => candle_core::DType::F32,
        SafeTensorDtype::F64 => candle_core::DType::F64,
        SafeTensorDtype::F8_E4M3 => candle_core::DType::F8E4M3,
        SafeTensorDtype::F6_E2M3 => candle_core::DType::F6E2M3,
        SafeTensorDtype::F6_E3M2 => candle_core::DType::F6E3M2,
        SafeTensorDtype::F4 => candle_core::DType::F4,
        SafeTensorDtype::F8_E8M0 => candle_core::DType::F8E8M0,
        SafeTensorDtype::U16 => {
            let values = view
                .data()
                .chunks_exact(2)
                .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]) as u32)
                .collect::<Vec<_>>();
            return candle_core::Tensor::from_vec(values, view.shape(), device);
        }
        dtype => {
            return Err(candle_core::Error::Msg(format!(
                "unsupported SafeTensors dtype {dtype:?}"
            )));
        }
    };
    candle_core::Tensor::from_raw_buffer(view.data(), dtype, view.shape(), device)
}

#[cfg(feature = "candle-backend")]
fn load_checkpoint_quant_schema(model_dir: &Path) -> Result<Option<QuantSchema>> {
    let config_path = model_dir.join("config.json");
    if !config_path.exists() {
        return Ok(None);
    }
    let content = std::fs::read_to_string(&config_path)
        .with_context(|| format!("reading config from {}", config_path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&content)
        .with_context(|| format!("parsing config from {}", config_path.display()))?;
    Ok(value.get("quantization_config").and_then(QuantSchema::from_hf_value))
}

/// Load weights from a Hugging Face model ID (downloads via hf-hub).
#[cfg(feature = "candle-backend")]
pub async fn load_weights_from_hub(model_id: &str, device: &Device) -> Result<WeightMap> {
    let model_id_owned = model_id.to_string();
    let device = device.clone();
    tokio::task::spawn_blocking(move || {
        let model_dir = download_model_from_hub(&model_id_owned)?;
        load_weights_from_dir(&model_dir, &device, None)
    })
    .await?
}

/// Resolve a local path or Hugging Face model ID to a local model directory, or
/// to the file itself for a local `.gguf` path.
///
/// Remote models are downloaded into the standard Hugging Face cache. If a
/// gated/private repo rejects unauthenticated access, this prompts for a token
/// on interactive terminals and retries with that token.
pub fn resolve_model_dir(model_ref: &str) -> Result<PathBuf> {
    let path = Path::new(model_ref);
    if path.is_dir() {
        tracing::debug!(model = %model_ref, "resolved model as local directory");
        return Ok(path.to_path_buf());
    }
    if path.is_file() && path.extension().is_some_and(|ext| ext == "gguf") {
        tracing::debug!(model = %model_ref, "resolved model as local GGUF file");
        return Ok(path.to_path_buf());
    }

    #[cfg(feature = "candle-backend")]
    {
        download_model_from_hub(model_ref)
    }
    #[cfg(not(feature = "candle-backend"))]
    {
        anyhow::bail!(
            "remote Hugging Face model resolution requires the candle-backend feature: {model_ref}"
        );
    }
}

#[cfg(feature = "candle-backend")]
pub fn download_model_from_hub(model_id: &str) -> Result<PathBuf> {
    tracing::info!(model = %model_id, "resolving Hugging Face model");
    let token = token_from_env();
    match download_model_from_hub_with_token(model_id, token.clone()) {
        Ok(path) => Ok(path),
        Err(err) if is_auth_error(&err) && token.is_none() => {
            let Some(token) = prompt_for_hf_token(model_id)? else {
                anyhow::bail!(
                    "Hugging Face model '{model_id}' requires authentication. Set HF_TOKEN or run on an interactive terminal to enter a token."
                );
            };
            unsafe {
                std::env::set_var("HF_TOKEN", &token);
            }
            download_model_from_hub_with_token(model_id, Some(token))
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "candle-backend")]
fn download_model_from_hub_with_token(model_id: &str, token: Option<String>) -> Result<PathBuf> {
    use hf_hub::api::sync::ApiBuilder;

    let mut builder = ApiBuilder::from_env().with_retries(3);
    if token.is_some() {
        builder = builder.with_token(token.clone());
    }
    let api = builder.build().with_context(|| format!("creating HF API client for {model_id}"))?;
    let repo = api.model(model_id.to_string());

    tracing::debug!(model = %model_id, "fetching Hugging Face repo info");
    let info =
        repo.info().with_context(|| format!("fetching Hugging Face repo info for {model_id}"))?;
    tracing::debug!(
        model = %model_id,
        sha = %info.sha,
        files = info.siblings.len(),
        "Hugging Face repo info fetched"
    );

    let files = files_to_download(&repo, &info)?;

    // Determine the cache directory.  Prefer config.json (present in most
    // repos), but fall back to the first file-to-download when it is absent
    // (e.g. some GGUF-only repos).
    let model_dir = resolve_hf_cache_dir(&repo, &info, &files, model_id)?;

    tracing::info!(
        model = %model_id,
        files = files.len(),
        cache_dir = %model_dir.display(),
        concurrency = hf_download_concurrency(),
        "downloading Hugging Face model files"
    );
    download_hf_files_concurrently(model_id, files, token)?;

    Ok(model_dir)
}

#[cfg(feature = "candle-backend")]
fn download_hf_files_concurrently(
    model_id: &str,
    files: Vec<String>,
    token: Option<String>,
) -> Result<()> {
    if files.is_empty() {
        return Ok(());
    }

    let concurrency = hf_download_concurrency().min(files.len()).max(1);
    for (batch_idx, batch) in files.chunks(concurrency).enumerate() {
        tracing::info!(
            model = %model_id,
            batch = batch_idx + 1,
            batch_size = batch.len(),
            concurrency,
            "starting concurrent Hugging Face download batch"
        );

        let handles = batch
            .iter()
            .map(|file| {
                let file = file.clone();
                let model_id = model_id.to_string();
                let token = token.clone();
                std::thread::spawn(move || download_one_hf_file(&model_id, &file, token))
            })
            .collect::<Vec<_>>();

        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("Hugging Face download worker panicked"))??;
        }
    }

    Ok(())
}

#[cfg(feature = "candle-backend")]
fn download_one_hf_file(model_id: &str, file: &str, token: Option<String>) -> Result<()> {
    use hf_hub::api::sync::ApiBuilder;

    tracing::debug!(model = %model_id, file = %file, "downloading Hugging Face file");
    let mut builder = ApiBuilder::from_env().with_retries(3).with_progress(false);
    if token.is_some() {
        builder = builder.with_token(token);
    }
    let api = builder.build().with_context(|| format!("creating HF API client for {model_id}"))?;
    let repo = api.model(model_id.to_string());
    repo.get(file).with_context(|| format!("downloading {file} for {model_id}"))?;
    tracing::debug!(model = %model_id, file = %file, "downloaded Hugging Face file");
    Ok(())
}

#[cfg(feature = "candle-backend")]
fn hf_download_concurrency() -> usize {
    std::env::var("RLLM_HF_DOWNLOAD_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(4)
}

/// Resolve the Hugging Face cache directory for a model.
///
/// Tries `config.json` first (present in most repos, including GGUF).  When
/// that file is absent we download the first entry from `files` so that
/// `hf-hub` materialises the snapshot path, then return its parent.
#[cfg(feature = "candle-backend")]
fn resolve_hf_cache_dir(
    repo: &hf_hub::api::sync::ApiRepo,
    info: &hf_hub::api::RepoInfo,
    files: &[String],
    model_id: &str,
) -> Result<PathBuf> {
    let has_config = info.siblings.iter().any(|s| s.rfilename == "config.json");
    if has_config {
        let config_path = repo
            .get("config.json")
            .with_context(|| format!("downloading config.json for {model_id}"))?;
        return config_path
            .parent()
            .context("HF cache path for config.json has no parent")
            .map(ToOwned::to_owned);
    }

    // GGUF-only repos may omit config.json; download one file to materialise
    // the snapshot directory.
    let fallback =
        files.first().ok_or_else(|| anyhow::anyhow!("no files to download for {model_id}"))?;
    let path = repo
        .get(fallback)
        .with_context(|| format!("determining HF cache directory for {model_id}"))?;
    path.parent().context("HF cache path has no parent").map(ToOwned::to_owned)
}

#[cfg(feature = "candle-backend")]
fn files_to_download(
    repo: &hf_hub::api::sync::ApiRepo,
    info: &hf_hub::api::RepoInfo,
) -> Result<Vec<String>> {
    let has_file = |name: &str| info.siblings.iter().any(|s| s.rfilename == name);

    if has_file("model.safetensors.index.json") {
        let index_path = repo.get("model.safetensors.index.json")?;
        let shard_paths = load_shard_index(&index_path, Path::new("."))?;
        let files =
            shard_paths.into_iter().map(|p| p.to_string_lossy().to_string()).collect::<Vec<_>>();
        tracing::debug!(files = files.len(), "planned sharded SafeTensors download");
        return Ok(files);
    }

    if has_file("model.safetensors") {
        tracing::debug!("planned single SafeTensors download");
        return Ok(vec!["model.safetensors".to_string()]);
    }

    let safetensors: Vec<String> = info
        .siblings
        .iter()
        .map(|s| s.rfilename.clone())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    if !safetensors.is_empty() {
        tracing::debug!(
            files = safetensors.len(),
            "planned SafeTensors download from repo listing"
        );
        return Ok(safetensors);
    }

    // GGUF repos – pick a single .gguf file rather than downloading every
    // variant.  Prefer Q4_K_M (best quality/size trade-off), then fall back
    // through common quantisation levels, then the first file.
    let gguf: Vec<&str> = info
        .siblings
        .iter()
        .map(|s| s.rfilename.as_str())
        .filter(|name| name.ends_with(".gguf"))
        .collect();
    if !gguf.is_empty() {
        let preferred = ["Q4_K_M", "Q4_0", "Q5_K_M", "Q3_K_M", "Q6_K", "Q8_0", "Q2_K"];
        let chosen = preferred
            .iter()
            .find_map(|pat| gguf.iter().find(|name| name.to_ascii_uppercase().contains(pat)))
            .unwrap_or(&gguf[0]);
        tracing::debug!(file = %chosen, "planned single GGUF download");
        return Ok(vec![chosen.to_string()]);
    }

    anyhow::bail!("no SafeTensors or GGUF files found in Hugging Face repo listing");
}

#[cfg(feature = "candle-backend")]
fn token_from_env() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"]
        .iter()
        .find_map(|key| std::env::var(key).ok())
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

#[cfg(feature = "candle-backend")]
fn prompt_for_hf_token(model_id: &str) -> Result<Option<String>> {
    if !io::stdin().is_terminal() {
        return Ok(None);
    }

    eprintln!("Hugging Face model '{model_id}' requires a token.");
    eprint!("Enter HF token: ");
    io::stderr().flush().ok();

    let mut token = String::new();
    io::stdin().read_line(&mut token)?;
    let token = token.trim().to_string();
    if token.is_empty() { Ok(None) } else { Ok(Some(token)) }
}

#[cfg(feature = "candle-backend")]
fn is_auth_error(err: &anyhow::Error) -> bool {
    let text = format!("{err:#}");
    text.contains("401")
        || text.contains("403")
        || text.contains("Unauthorized")
        || text.contains("Forbidden")
}

/// Load weights with auto-detection of tied lm_head.
///
/// When `load_device` is `Some`, tensors are loaded onto that device instead of
/// `serve_device` (used for INT8 CPU-first loading).
#[cfg(feature = "candle-backend")]
pub fn load_weights_with_tied_detection(
    model_dir: &Path,
    serve_device: &Device,
    load_device: Option<&Device>,
) -> Result<(WeightMap, bool)> {
    let weight_map = load_weights_from_dir(model_dir, serve_device, load_device)?;
    let has_lm_head = weight_map.weights.contains_key("lm_head.weight")
        || weight_map.gguf_weights.contains_key("lm_head.weight");
    let has_embed = weight_map.weights.contains_key("model.embed_tokens.weight")
        || weight_map.gguf_weights.contains_key("model.embed_tokens.weight");
    let tied = !has_lm_head && has_embed;
    Ok((weight_map, tied))
}

fn find_safetensor_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        anyhow::bail!("model directory does not exist: {}", dir.display());
    }

    // Check for an index file first (sharded models)
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        tracing::debug!(index = %index_path.display(), "using SafeTensors index");
        return load_shard_index(&index_path, dir);
    }

    // Single-file model
    let single = dir.join("model.safetensors");
    if single.exists() {
        tracing::debug!(file = %single.display(), "using single SafeTensors file");
        return Ok(vec![single]);
    }

    // Try numbered shards without index
    let mut shards = Vec::new();
    for i in 0..1000usize {
        match find_shard_by_index(dir, i) {
            Some(p) => shards.push(p),
            None => break,
        }
    }

    if shards.is_empty() {
        anyhow::bail!("no SafeTensors files found in {}", dir.display());
    }

    Ok(shards)
}

fn find_shard_by_index(dir: &Path, index: usize) -> Option<PathBuf> {
    let prefix = format!("model-{index:05}-of-");
    for entry in std::fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with(&prefix) && name_str.ends_with(".safetensors") {
            return Some(entry.path());
        }
    }
    None
}

#[derive(serde::Deserialize)]
struct ShardIndex {
    weight_map: HashMap<String, String>,
}

fn load_shard_index(index_path: &Path, dir: &Path) -> Result<Vec<PathBuf>> {
    let content = std::fs::read_to_string(index_path)
        .with_context(|| format!("reading SafeTensors index {}", index_path.display()))?;
    let index: ShardIndex = serde_json::from_str(&content)
        .with_context(|| format!("parsing SafeTensors index {}", index_path.display()))?;

    let mut shard_files: Vec<String> = index
        .weight_map
        .values()
        .cloned()
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    shard_files.sort();

    let paths: Vec<PathBuf> = shard_files
        .iter()
        .map(|f| {
            // Sanitize: reject absolute paths and paths containing traversal components (e.g. "..")
            let p = Path::new(f);
            let has_traversal = p.components().any(|c| {
                !matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)
            });
            if has_traversal {
                anyhow::bail!("path traversal detected in shard filename: {}", p.display());
            }
            Ok(dir.join(f))
        })
        .collect::<Result<Vec<_>>>()?;

    for p in &paths {
        if dir != Path::new(".") && !p.exists() {
            anyhow::bail!("shard file not found: {}", p.display());
        }
    }

    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_weights_convert_to_the_requested_dtype() {
        use candle_core::{DType, Tensor};
        let tensor = |dtype| Tensor::zeros(2, dtype, &Device::Cpu).unwrap();
        let mut weights = WeightMap {
            weights: HashMap::from([
                ("bf16".to_string(), tensor(DType::BF16)),
                ("f16".to_string(), tensor(DType::F16)),
                ("ids".to_string(), tensor(DType::U32)),
            ]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device: Device::Cpu,
        };
        assert_eq!(convert_float_weights(&mut weights, DType::F16).unwrap(), 1);
        assert_eq!(weights.weights["bf16"].dtype(), DType::F16);
        assert_eq!(weights.weights["f16"].dtype(), DType::F16);
        assert_eq!(weights.weights["ids"].dtype(), DType::U32);
    }

    #[test]
    fn find_shards_in_missing_dir() {
        let result = find_safetensor_shards(Path::new("/nonexistent"));
        assert!(result.is_err());
    }

    #[test]
    fn local_gguf_file_resolves_to_itself() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.gguf");
        std::fs::write(&file, b"GGUF").unwrap();
        assert_eq!(resolve_model_dir(file.to_str().unwrap()).unwrap(), file);
    }

    #[cfg(feature = "candle-backend")]
    #[test]
    fn packed_gptq_safetensors_dtypes_and_shapes_are_preserved() {
        use safetensors::tensor::{Dtype, TensorView, serialize_to_file};

        let dir = tempfile::tempdir().unwrap();
        let qweight = [0x7654_3210i32; 8];
        let qzeros = [0x1111_1111i32; 1];
        let g_idx = (0..8i32).collect::<Vec<_>>();
        let scales = [half::f16::from_f32(0.5).to_bits(); 8];
        let qweight_bytes = qweight.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let qzeros_bytes = qzeros.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let g_idx_bytes = g_idx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let scales_bytes = scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let qweight = TensorView::new(Dtype::I32, vec![1, 8], &qweight_bytes).unwrap();
        let qzeros = TensorView::new(Dtype::I32, vec![1, 1], &qzeros_bytes).unwrap();
        let g_idx = TensorView::new(Dtype::I32, vec![8], &g_idx_bytes).unwrap();
        let scales = TensorView::new(Dtype::F16, vec![1, 8], &scales_bytes).unwrap();
        let metadata: Option<HashMap<String, String>> = None;
        let path = dir.path().join("model.safetensors");
        serialize_to_file(
            vec![
                ("model.layers.0.q_proj.qweight".to_string(), qweight),
                ("model.layers.0.q_proj.qzeros".to_string(), qzeros),
                ("model.layers.0.q_proj.g_idx".to_string(), g_idx),
                ("model.layers.0.q_proj.scales".to_string(), scales),
            ],
            metadata,
            &path,
        )
        .unwrap();

        let (loaded, raw_quantized) = load_safetensors_shard(&path, &Device::Cpu).unwrap();
        assert!(raw_quantized.is_empty());
        for name in [
            "model.layers.0.q_proj.qweight",
            "model.layers.0.q_proj.qzeros",
            "model.layers.0.q_proj.g_idx",
        ] {
            assert_eq!(loaded[name].dtype(), candle_core::DType::I32, "{name}");
        }
        assert_eq!(loaded["model.layers.0.q_proj.scales"].dtype(), candle_core::DType::F16);
        assert_eq!(loaded["model.layers.0.q_proj.qweight"].dims(), &[1, 8]);
        assert_eq!(loaded["model.layers.0.q_proj.qzeros"].dims(), &[1, 1]);
        assert_eq!(loaded["model.layers.0.q_proj.g_idx"].dims(), &[8]);
        assert_eq!(loaded["model.layers.0.q_proj.scales"].dims(), &[1, 8]);
    }

    #[cfg(feature = "candle-backend")]
    #[test]
    fn quantized_checkpoint_validation_rejects_unconsumed_scale_metadata() {
        let device = Device::Cpu;
        let config = rllm_core::config::ModelConfig {
            model_id: "test".into(),
            architecture: "LlamaForCausalLM".into(),
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_attention_heads: 1,
            num_kv_heads: 1,
            head_dim: 8,
            max_model_len: 16,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: rllm_core::dtype::DType::F32,
            quantization: Some(rllm_core::config::QuantizationConfig {
                kind: rllm_core::config::QuantizationKind::AWQ,
                bits: Some(4),
                group_size: Some(8),
            }),
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        };
        let weights = WeightMap {
            weights: HashMap::from([(
                "model.layers.9.mlp.down_proj.scales".into(),
                candle_core::Tensor::ones((1, 8), candle_core::DType::F32, &device).unwrap(),
            )]),
            quantized: HashMap::new(),
            gguf_weights: HashMap::new(),
            quant_schema: None,
            device,
        };
        let error = validate_quantized_checkpoint(&config, 1, &weights).unwrap_err();
        assert!(error.to_string().contains("unconsumed AWQ quantization tensors"));
        assert!(error.to_string().contains("model.layers.9.mlp.down_proj.scales"));
    }

    #[test]
    fn test_load_shard_index_nonexistent_shards() {
        let temp_dir = tempfile::tempdir().unwrap();
        let index_path = temp_dir.path().join("model.safetensors.index.json");

        let index_content = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        });

        std::fs::write(&index_path, serde_json::to_string(&index_content).unwrap()).unwrap();

        // When dir is Path::new("."), the shards don't exist and we should successfully get their paths
        // without getting an OS error 2 due to canonicalization of non-existent files.
        let paths = load_shard_index(&index_path, Path::new(".")).unwrap();
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], Path::new(".").join("model-00001-of-00002.safetensors"));
        assert_eq!(paths[1], Path::new(".").join("model-00002-of-00002.safetensors"));

        // When dir is not Path::new(".") and files don't exist, load_shard_index should error
        let result = load_shard_index(&index_path, temp_dir.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("shard file not found"));
    }

    #[test]
    fn test_load_shard_index_path_traversal() {
        let temp_dir = tempfile::tempdir().unwrap();
        let index_path = temp_dir.path().join("model.safetensors.index.json");

        // Test relative path traversal (..)
        let index_content_rel = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "../escaped.safetensors"
            }
        });
        std::fs::write(&index_path, serde_json::to_string(&index_content_rel).unwrap()).unwrap();
        let result = load_shard_index(&index_path, temp_dir.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("path traversal detected"));

        // Test absolute path
        let index_content_abs = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "/absolute/path.safetensors"
            }
        });
        std::fs::write(&index_path, serde_json::to_string(&index_content_abs).unwrap()).unwrap();
        let result = load_shard_index(&index_path, temp_dir.path());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("path traversal detected"));
    }

    #[cfg(feature = "candle-backend")]
    #[test]
    #[ignore = "downloads from Hugging Face; set RLLM_REMOTE_HF_TEST_MODEL to override"]
    fn downloads_remote_hf_llama_model_files() {
        let model_id = std::env::var("RLLM_REMOTE_HF_TEST_MODEL")
            .unwrap_or_else(|_| "hf-internal-testing/tiny-random-LlamaForCausalLM".to_string());
        let model_dir = download_model_from_hub(&model_id).unwrap();
        assert!(model_dir.join("config.json").exists());
        assert!(!find_safetensor_shards(&model_dir).unwrap().is_empty());

        let local_runner =
            crate::runner::ModelRunner::from_dir(model_dir.to_str().unwrap()).unwrap();
        assert_eq!(local_runner.config().architecture, "LlamaForCausalLM");
        assert!(local_runner.generate(&[1, 2], 3).unwrap().len() > 2);

        let remote_runner = crate::runner::ModelRunner::from_model_ref(&model_id).unwrap();
        assert_eq!(remote_runner.config().architecture, "LlamaForCausalLM");
    }
}
