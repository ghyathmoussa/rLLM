use std::{path::Path, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderValue, Method, header},
    middleware::from_fn_with_state,
    response::{Html, IntoResponse, sse::Event},
    routing::{get, post},
};
use metrics_exporter_prometheus::PrometheusHandle;
use rllm_cache::spec::{KVCacheConfig, KVCacheSpec};
use rllm_core::{
    config::{CacheConfig, ModelConfig, PrefixHashAlgorithm, SchedulerConfig, SchedulingPolicy},
    dtype::DType,
    ids::RequestId,
    optimizations::LoraConfig,
    output::FinishReason,
    request::InferenceRequest,
};
use rllm_engine::{AsyncLLMEngine, EngineCore};
use rllm_executor::{Executor, UniProcExecutor};
use rllm_model::{hf_config, loader};
use rllm_scheduler::Scheduler;
use rllm_tokenizer::{pool::AsyncTokenizerPool, tokenizer::Tokenizer};
use rllm_worker::Worker;
use serde::Serialize;
use tokio::net::TcpListener;
use tonic::transport::Server as GrpcServer;
use tower::limit::ConcurrencyLimitLayer;
use tower_http::{cors::CorsLayer, trace::TraceLayer};

use crate::{auth, cli::ServeArgs, grpc, openai::*};

const BLOCK_SIZE: usize = 16;

fn default_worker_device() -> rllm_tensor::Device {
    #[cfg(feature = "cuda")]
    {
        rllm_tensor::Device::cuda(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        rllm_tensor::Device::cpu()
    }
}

#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct ModelRuntime {
    pub(crate) adapter: Option<String>,
    lora_enabled: bool,
    adapter_paths: Arc<std::collections::HashMap<String, String>>,
    pub(crate) engine: Arc<AsyncLLMEngine>,
    pub(crate) tokenizer: Arc<AsyncTokenizerPool>,
    model_dir: String,
    architecture: String,
    device: String,
    pub(crate) quantization: Option<String>,
    pub(crate) quant_bits: Option<usize>,
    pub(crate) quant_group_size: Option<usize>,
    pub(crate) kv_cache_dtype: String,
    pub(crate) transformer_layer_count: usize,
    pub(crate) quantized_layer_count: usize,
    pub(crate) packed_layer_count: usize,
}

/// Application state shared across handlers.
#[derive(Clone)]
pub struct AppState {
    model_name: String,
    runtime: Option<ModelRuntime>,
    /// Prometheus metrics handle for the `/metrics` endpoint.
    metrics_handle: PrometheusHandle,
    /// Optional API key for authenticated endpoints.
    pub api_key: Option<String>,
    /// CORS allowed origins configuration.
    cors_allowed_origins: String,
    /// Enable debug endpoints.
    enable_debug_endpoints: bool,
    /// Maximum concurrent requests.
    max_concurrent_requests: usize,
    /// Request timeout in seconds.
    request_timeout_secs: u64,
    /// Maximum messages allowed in chat completion request.
    max_input_messages: usize,
    /// Reasoning-content parser, when `--reasoning-parser` is set.
    reasoning_parser: Option<Arc<dyn crate::reasoning::ReasoningParser>>,
}

impl AppState {
    /// Test/placeholder state. The real server path uses `with_runtime`.
    pub fn new(model_name: String, metrics_handle: PrometheusHandle) -> Self {
        Self {
            model_name,
            runtime: None,
            metrics_handle,
            api_key: None,
            cors_allowed_origins: "*".to_string(),
            enable_debug_endpoints: false,
            max_concurrent_requests: 64,
            request_timeout_secs: 120,
            max_input_messages: 256,
            reasoning_parser: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn with_runtime(
        model_name: String,
        metrics_handle: PrometheusHandle,
        runtime: ModelRuntime,
        api_key: Option<String>,
        cors_allowed_origins: String,
        enable_debug_endpoints: bool,
        max_concurrent_requests: usize,
        request_timeout_secs: u64,
        max_input_messages: usize,
        reasoning_parser: Option<Arc<dyn crate::reasoning::ReasoningParser>>,
    ) -> Self {
        Self {
            model_name,
            runtime: Some(runtime),
            metrics_handle,
            api_key,
            cors_allowed_origins,
            enable_debug_endpoints,
            max_concurrent_requests,
            request_timeout_secs,
            max_input_messages,
            reasoning_parser,
        }
    }

    pub(crate) fn model_name(&self) -> &str {
        &self.model_name
    }

    pub(crate) fn resolve_model(
        &self,
        name: &str,
    ) -> std::result::Result<Option<ModelRuntime>, String> {
        let Some(mut rt) = self.runtime() else { return Ok(None) };
        if rt.lora_enabled && name != self.model_name && !name.is_empty() {
            if !rt.engine.loaded_lora_adapter_ids().iter().any(|id| id == name) {
                return Err(format!("Unknown model {name}"));
            }
            rt.adapter = Some(name.to_owned());
        }
        Ok(Some(rt))
    }
    pub(crate) fn runtime(&self) -> Option<ModelRuntime> {
        self.runtime.clone()
    }

    pub(crate) fn max_input_messages(&self) -> usize {
        self.max_input_messages
    }

    pub(crate) fn request_timeout_secs(&self) -> u64 {
        self.request_timeout_secs
    }

    pub(crate) fn reasoning_parser(&self) -> Option<&Arc<dyn crate::reasoning::ReasoningParser>> {
        self.reasoning_parser.as_ref()
    }
}

#[derive(serde::Deserialize)]
struct AdapterSelection {
    lora_name: String,
    lora_path: Option<String>,
}

// Only operator-declared paths may be opened on behalf of HTTP clients.
async fn load_adapter(
    State(state): State<AppState>,
    Json(req): Json<AdapterSelection>,
) -> axum::http::StatusCode {
    use axum::http::StatusCode;
    let Some(rt) = state.runtime() else { return StatusCode::SERVICE_UNAVAILABLE };
    let Some(path) = rt.adapter_paths.get(&req.lora_name).cloned() else {
        return StatusCode::NOT_FOUND;
    };
    if req.lora_path.is_some_and(|p| p != path) {
        return StatusCode::BAD_REQUEST;
    }
    match tokio::task::spawn_blocking(move || {
        rt.engine.load_lora_adapter(&req.lora_name, std::path::Path::new(&path))
    })
    .await
    {
        Ok(Ok(())) => StatusCode::OK,
        Ok(Err(_)) => StatusCode::CONFLICT,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}
async fn unload_adapter(
    State(state): State<AppState>,
    Json(req): Json<AdapterSelection>,
) -> axum::http::StatusCode {
    use axum::http::StatusCode;
    let Some(rt) = state.runtime() else { return StatusCode::SERVICE_UNAVAILABLE };
    if !rt.adapter_paths.contains_key(&req.lora_name) {
        return StatusCode::NOT_FOUND;
    }
    if rt.engine.unload_lora_adapter(&req.lora_name) {
        StatusCode::OK
    } else {
        StatusCode::CONFLICT
    }
}

fn guided_request<T: serde::de::DeserializeOwned>(mut value: serde_json::Value) -> Result<T> {
    let mut formats = serde_json::Map::new();
    if let Some(obj) = value.as_object_mut() {
        for (alias, key) in [
            ("guided_json", "json"),
            ("guided_regex", "regex"),
            ("guided_choice", "choice"),
            ("guided_grammar", "grammar"),
        ] {
            if let Some(mut v) = obj.remove(alias).filter(|v| !v.is_null()) {
                if key == "json"
                    && let Some(text) = v.as_str()
                {
                    v = serde_json::from_str(text)?;
                }
                formats.insert(key.to_owned(), v);
            }
        }
        if !formats.is_empty() {
            anyhow::ensure!(
                formats.len() == 1 && obj.get("structured_outputs").is_none_or(|v| v.is_null()),
                "provide one guided constraint or structured_outputs"
            );
            obj.insert("structured_outputs".into(), formats.into());
        }
    }
    Ok(serde_json::from_value(value)?)
}
#[test]
fn aliases_are_exclusive() {
    let mut value = serde_json::json!({"model":"m","prompt":"p","guided_choice":["a","b"]});
    let req = guided_request::<CompletionRequest>(value.clone()).unwrap();
    assert_eq!(req.structured_outputs.unwrap().choice.unwrap().len(), 2);
    value["guided_regex"] = ".*".into();
    assert!(guided_request::<CompletionRequest>(value).is_err());
}

/// Build the router with all routes and middleware.
pub fn build_router(state: AppState) -> Router {
    let cors = build_cors_layer(&state.cors_allowed_origins);

    let v1_router = Router::new()
        .route("/models", get(list_models_handler))
        .route("/load_lora_adapter", post(load_adapter))
        .route("/unload_lora_adapter", post(unload_adapter))
        .route("/chat/completions", post(chat_completions_handler))
        .route("/completions", post(completions_handler))
        .route("/messages", post(crate::anthropic::messages_handler))
        .route("/messages/count_tokens", post(crate::anthropic::count_tokens_handler))
        .layer(ConcurrencyLimitLayer::new(state.max_concurrent_requests))
        .route_layer(from_fn_with_state(state.clone(), auth::auth_middleware));

    let mut router = Router::new()
        .route("/", get(docs_handler))
        .route("/docs", get(docs_handler))
        .route("/doc", get(docs_handler))
        .route("/openapi.yaml", get(openapi_handler))
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .nest("/v1", v1_router)
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .layer(cors);

    if state.enable_debug_endpoints {
        router = router.route("/debug/model", get(debug_model_handler));
    }

    router.with_state(state)
}

fn build_cors_layer(origins: &str) -> CorsLayer {
    if origins == "*" {
        return CorsLayer::permissive();
    }
    let origins: Vec<HeaderValue> =
        origins.split(',').map(|s| s.trim().parse().expect("invalid CORS origin")).collect();
    CorsLayer::new()
        .allow_origin(origins)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION])
}

/// Build and run the HTTP server.
pub async fn serve(args: ServeArgs) -> anyhow::Result<()> {
    let metrics_handle = rllm_metrics::install_recorder();
    rllm_metrics::describe_metrics();

    let runtime = build_runtime(&args).await?;
    let reasoning_parser = args
        .reasoning_parser
        .as_deref()
        .map(|name| {
            crate::reasoning::parser_by_name(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown --reasoning-parser {name:?} (expected one of: {})",
                    crate::reasoning::PARSER_NAMES.join(", ")
                )
            })
        })
        .transpose()?
        .map(Arc::<dyn crate::reasoning::ReasoningParser>::from);
    if let Some(name) = args.tool_call_parser.as_deref()
        && crate::tool_parser::parser_by_name(name).is_none()
    {
        anyhow::bail!(
            "unknown --tool-call-parser {name:?} (expected one of: {})",
            crate::tool_parser::PARSER_NAMES.join(", ")
        );
    }
    crate::set_tool_call_parser_name(args.tool_call_parser.clone());
    crate::openai::set_enable_auto_tool_choice(args.enable_auto_tool_choice);
    let state = AppState::with_runtime(
        args.model.clone(),
        metrics_handle,
        runtime,
        args.api_key.clone(),
        args.cors_allowed_origins.clone(),
        args.enable_debug_endpoints,
        args.max_concurrent_requests,
        args.request_timeout_secs,
        args.max_input_messages,
        reasoning_parser,
    );
    let app = build_router(state.clone());

    let addr = format!("{}:{}", args.host, args.port);
    tracing::info!("Listening on {}", addr);
    tracing::info!("OpenAI-compatible docs available at http://{}/docs", addr);

    let listener = TcpListener::bind(&addr).await?;
    let http_server = axum::serve(listener, app);

    if args.enable_grpc {
        let grpc_host = args.grpc_host.as_deref().unwrap_or(&args.host);
        let grpc_addr = format!("{}:{}", grpc_host, args.grpc_port).parse()?;
        let grpc_service = grpc::pb::inference_service_server::InferenceServiceServer::new(
            grpc::GrpcInferenceService::new(state),
        );
        tracing::info!("gRPC inference API listening on {}", grpc_addr);

        tokio::select! {
            result = http_server => result?,
            result = GrpcServer::builder().add_service(grpc_service).serve(grpc_addr) => result?,
        }
    } else {
        http_server.await?;
    }

    Ok(())
}

async fn build_runtime(args: &ServeArgs) -> Result<ModelRuntime> {
    let model_ref = args.model.clone();
    let args = args.clone();
    tokio::task::spawn_blocking(move || build_runtime_blocking(&model_ref, &args))
        .await
        .context("joining model initialization task")?
}

fn build_runtime_blocking(model_ref: &str, args: &ServeArgs) -> Result<ModelRuntime> {
    tracing::info!(model = %model_ref, "initializing real inference runtime");

    let model_dir = loader::resolve_model_dir(model_ref)
        .with_context(|| format!("resolving model reference {model_ref}"))?;

    let is_gguf = model_dir.is_file() && model_dir.extension().is_some_and(|ext| ext == "gguf");
    let gguf_file_path = if is_gguf {
        Some(model_dir.clone())
    } else if model_dir.is_dir() {
        let mut gguf_path = None;
        if let Ok(entries) = std::fs::read_dir(&model_dir) {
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

    let mut model_config = if let Some(ref path) = gguf_file_path {
        rllm_model::gguf_loader::parse_gguf_config(path)
            .with_context(|| format!("parsing GGUF config from {}", path.display()))?
    } else {
        hf_config::parse_hf_config(&model_dir.join("config.json"))
            .with_context(|| format!("parsing model config from {}", model_dir.display()))?
    };
    model_config.model_id = model_dir.to_string_lossy().to_string();
    if let Some(max_len) = args.max_model_len {
        model_config.max_model_len = max_len;
    }
    model_config.dtype = parse_dtype(&args.dtype).unwrap_or(model_config.dtype);
    let detected_quantization = model_config.quantization.clone();
    if !args.quantization.eq_ignore_ascii_case("auto") {
        let requested_quantization =
            parse_quantization(&args.quantization, args.quant_bits, args.quant_group_size)?;
        validate_quantization_override(
            detected_quantization.as_ref(),
            requested_quantization.as_ref(),
            &model_dir,
        )?;
        model_config.quantization = requested_quantization;
    }
    let tokenizer_ref = args.tokenizer.as_deref().unwrap_or(model_ref);
    let tokenizer = load_tokenizer(tokenizer_ref, &model_dir)?;
    let eos_token_id = tokenizer.eos_token_id().unwrap_or(model_config.vocab_size as u32);
    let mut stop_token_ids = tokenizer.stop_token_ids().to_vec();
    if !stop_token_ids.contains(&eos_token_id) {
        stop_token_ids.insert(0, eos_token_id);
    }
    #[cfg(feature = "structured")]
    let tokenizer_backend =
        tokenizer.backend_json().context("serializing tokenizer for structured outputs")?;
    #[cfg(feature = "structured")]
    let tokenizer_vocab_size = tokenizer.vocab_size();
    let tokenizer = Arc::new(AsyncTokenizerPool::new(tokenizer, 4));

    // Worst-case block count (max_num_seqs * full context); used only as an
    // upper bound. The executor profiles real GPU memory after loading weights
    // and returns the actual number of blocks it could allocate.
    let kv_config = kv_cache_config(&model_config, args)?;
    let mut cache_config = cache_config(args, &model_config)?;
    let scheduler_config = scheduler_config(args);

    // The CUDA feature is not available on macOS (and is optional on Linux).
    // Keep the scheduler/executor usable with Candle's CPU backend rather than
    // constructing a logical CUDA worker that cannot load its model.
    let worker_device = default_worker_device();
    if !worker_device.is_cuda() {
        // The legacy CPU executor owns per-request KV tensors and does not
        // read shared prefix-cache blocks. Keep cache hits disabled there.
        cache_config.enable_prefix_caching = false;
    }

    let worker = Worker::new(0, model_config.clone(), worker_device.clone(), BLOCK_SIZE);
    if worker_device.is_cuda() && !worker.uses_paged_attention() {
        tracing::warn!(
            "RLLM_PAGED_ATTENTION=0: using the eager per-request forward; \
             --kv-cache-dtype and --enable-prefix-caching have no effect"
        );
        cache_config.enable_prefix_caching = false;
    }
    let mut executor = UniProcExecutor::new(worker);
    if let Some(path) = args.int8_calibration_tokens.as_deref() {
        anyhow::ensure!(
            cache_config.cache_dtype == DType::INT8,
            "--int8-calibration-tokens requires --kv-cache-dtype int8"
        );
        let tokens = rllm_worker::calibration::load_calibration_tokens(path)?;
        executor.worker_mut().set_int8_calibration_tokens(tokens)?;
        tracing::info!(path = %path.display(), "using custom INT8 KV calibration tokens");
    } else {
        anyhow::ensure!(
            cache_config.cache_dtype != DType::INT8,
            "--kv-cache-dtype int8 requires --int8-calibration-tokens with representative token IDs"
        );
    }
    let lora_config = LoraConfig {
        max_loras: args.max_loras,
        max_lora_rank: args.max_lora_rank,
        max_cpu_loras: args.max_cpu_loras,
    };
    lora_config.validate().map_err(anyhow::Error::msg)?;
    if args.enable_lora {
        executor.worker_mut().set_lora_limits(
            lora_config.max_loras,
            lora_config.max_lora_rank,
            lora_config.max_cpu_loras,
        )?;
    }
    executor.set_eos_token_id(eos_token_id);
    set_structured_outputs_backend(args.structured_outputs_backend);
    #[cfg(feature = "structured")]
    executor
        .configure_structured_outputs(
            args.structured_outputs_backend,
            &tokenizer_backend,
            tokenizer_vocab_size,
            &stop_token_ids,
        )
        .context("initializing structured outputs")?;
    executor.worker_mut().initialize_rng_seed(0).context("initializing worker RNG")?;
    let num_gpu_blocks = executor
        .initialize(&[kv_config], args.gpu_memory_utilization)
        .context("initializing executor and loading model weights")?;
    tracing::info!(num_gpu_blocks, "KV cache allocated; sizing scheduler to match");

    // Read metadata after initialization: the loader may normalize or reject
    // checkpoint quantization, and this is the actual model that is serving.
    let actual_model_config = executor.worker().model_config().clone();
    let quantized_layer_count = executor.worker().quantized_layer_count();
    let packed_layer_count = executor.worker().packed_layer_count();
    let quantization = actual_model_config.quantization.as_ref().map(|q| q.kind.to_string());
    let quant_bits = actual_model_config.quantization.as_ref().and_then(|q| q.bits);
    let quant_group_size = actual_model_config.quantization.as_ref().and_then(|q| q.group_size);
    // Report what is in use: the eager forward keeps K/V in the model dtype.
    let kv_cache_dtype = if executor.worker().uses_paged_attention() {
        format!("{:?}", cache_config.cache_dtype)
    } else {
        format!("{:?}", actual_model_config.dtype)
    };
    let transformer_layer_count = actual_model_config.num_layers;

    let mut scheduler =
        Scheduler::new(scheduler_config, &cache_config, num_gpu_blocks, model_config.max_model_len);

    scheduler.set_max_loras(args.max_loras);
    let device = worker_device.to_string();
    let architecture = actual_model_config.architecture.clone();
    let core = EngineCore::new(Box::new(executor), scheduler, eos_token_id)
        .with_stop_token_ids(stop_token_ids);
    let engine = Arc::new(AsyncLLMEngine::new(core));

    tracing::info!(
        model = %model_ref,
        model_dir = %model_dir.display(),
        architecture = %architecture,
        device = %device,
        quantization = quantization.as_deref().unwrap_or("none"),
        quant_bits = ?quant_bits,
        quant_group_size = ?quant_group_size,
        transformer_layer_count,
        quantized_layer_count,
        packed_layer_count,
        eos_token_id,
        "real inference runtime initialized"
    );

    let mut adapter_paths = std::collections::HashMap::new();
    for spec in &args.lora_modules {
        let (name, path) = spec.split_once('=').context("expected name=path for --lora-modules")?;
        anyhow::ensure!(
            !name.is_empty() && name != model_ref && !path.is_empty(),
            "invalid adapter specification"
        );
        adapter_paths.insert(name.to_owned(), path.to_owned());
        engine.load_lora_adapter(name, std::path::Path::new(path))?;
    }
    Ok(ModelRuntime {
        adapter: None,
        lora_enabled: args.enable_lora,
        adapter_paths: Arc::new(adapter_paths),
        engine,
        tokenizer,
        model_dir: model_dir.to_string_lossy().to_string(),
        architecture,
        device,
        quantization,
        quant_bits,
        quant_group_size,
        kv_cache_dtype,
        transformer_layer_count,
        quantized_layer_count,
        packed_layer_count,
    })
}

fn load_tokenizer(model_ref: &str, model_dir: &Path) -> Result<Tokenizer> {
    let tokenizer_json = model_dir.join("tokenizer.json");
    if tokenizer_json.exists() {
        tracing::info!(path = %tokenizer_json.display(), "loading tokenizer from local model dir");
        return Tokenizer::from_file(&tokenizer_json.to_string_lossy());
    }

    if Path::new(model_ref).is_dir() {
        anyhow::bail!("tokenizer.json not found in local model directory {}", model_dir.display());
    }

    tracing::info!(model = %model_ref, "loading tokenizer from Hugging Face");
    Tokenizer::from_model_id(model_ref)
}

fn parse_dtype(dtype: &str) -> Option<DType> {
    match dtype {
        "auto" => None,
        "float16" | "fp16" | "f16" => Some(DType::F16),
        "bfloat16" | "bf16" => Some(DType::BF16),
        "float32" | "fp32" | "f32" => Some(DType::F32),
        _ => None,
    }
}

fn parse_quantization(
    quant_str: &str,
    bits: Option<usize>,
    group_size: Option<usize>,
) -> Result<Option<rllm_core::config::QuantizationConfig>> {
    use rllm_core::config::{QuantizationConfig, QuantizationKind};
    let kind = match quant_str.to_lowercase().as_str() {
        "none" => {
            anyhow::ensure!(
                bits.is_none() && group_size.is_none(),
                "--quantization none cannot be combined with --quant-bits or --quant-group-size"
            );
            return Ok(None);
        }
        "fp8" | "fp8-e4m3" | "fp8_e4m3" => QuantizationKind::FP8,
        "mxfp8" => QuantizationKind::MXFP8,
        "mxfp4" => QuantizationKind::MXFP4,
        "nvfp4" => QuantizationKind::NVFP4,
        "int8" => QuantizationKind::Int8,
        "int4" => QuantizationKind::Int4,
        "gptq" => QuantizationKind::GPTQ,
        "awq" => QuantizationKind::AWQ,
        "gguf" => QuantizationKind::Gguf,
        "compressed-tensors" | "compressed_tensors" => QuantizationKind::CompressedTensors,
        "modelopt" => QuantizationKind::ModelOpt,
        "torchao" => QuantizationKind::TorchAO,
        _ => anyhow::bail!("unsupported quantization format: {quant_str}"),
    };
    let (bits, group_size) = match kind {
        QuantizationKind::GPTQ | QuantizationKind::AWQ => {
            (Some(bits.unwrap_or(4)), Some(group_size.unwrap_or(128)))
        }
        QuantizationKind::FP8 => (Some(bits.unwrap_or(8)), group_size),
        QuantizationKind::MXFP8 => (Some(bits.unwrap_or(8)), Some(group_size.unwrap_or(32))),
        QuantizationKind::MXFP4 => (Some(bits.unwrap_or(4)), Some(group_size.unwrap_or(32))),
        QuantizationKind::NVFP4 => (Some(bits.unwrap_or(4)), Some(group_size.unwrap_or(16))),
        QuantizationKind::Int4 => (Some(bits.unwrap_or(4)), group_size),
        QuantizationKind::CompressedTensors => (Some(bits.unwrap_or(8)), group_size),
        _ => (bits, group_size),
    };
    if kind == QuantizationKind::Int8 && bits != Some(8) {
        anyhow::bail!("INT8 quantization requires --quant-bits 8");
    }
    let config = QuantizationConfig { kind, group_size, bits };
    config.validate().map_err(anyhow::Error::msg)?;
    Ok(Some(config))
}

fn validate_quantization_override(
    detected: Option<&rllm_core::config::QuantizationConfig>,
    requested: Option<&rllm_core::config::QuantizationConfig>,
    model_dir: &Path,
) -> Result<()> {
    let Some(detected) = detected else { return Ok(()) };
    let equivalent_kind = |left: rllm_core::config::QuantizationKind,
                           right: rllm_core::config::QuantizationKind| {
        left == right
            || matches!(
                (left, right),
                (
                    rllm_core::config::QuantizationKind::Int8
                        | rllm_core::config::QuantizationKind::CompressedTensors,
                    rllm_core::config::QuantizationKind::Int8
                        | rllm_core::config::QuantizationKind::CompressedTensors
                )
            )
    };
    let Some(requested) = requested else {
        anyhow::bail!(
            "cannot disable detected {} quantization from {} with --quantization none",
            detected.kind,
            model_dir.display()
        );
    };
    if !equivalent_kind(detected.kind, requested.kind) {
        anyhow::bail!(
            "incompatible quantization override for {}: checkpoint uses {}, but --quantization requests {}; refusing to reinterpret the packed layout",
            model_dir.display(),
            detected.kind,
            requested.kind
        );
    }
    if matches!(
        detected.kind,
        rllm_core::config::QuantizationKind::GPTQ
            | rllm_core::config::QuantizationKind::AWQ
            | rllm_core::config::QuantizationKind::FP8
    ) && (detected.bits != requested.bits || detected.group_size != requested.group_size)
    {
        anyhow::bail!(
            "incompatible {} layout override for {}: checkpoint uses bits={:?}, group_size={:?}, but --quantization requests bits={:?}, group_size={:?}",
            detected.kind,
            model_dir.display(),
            detected.bits,
            detected.group_size,
            requested.bits,
            requested.group_size
        );
    }
    Ok(())
}

fn resolve_cache_dtype(kv_cache_dtype: &str, model_config: &ModelConfig) -> Result<DType> {
    Ok(match kv_cache_dtype.to_lowercase().as_str() {
        "f16" => rllm_core::dtype::DType::F16,
        "bf16" => rllm_core::dtype::DType::BF16,
        "fp8_e4m3" | "fp8-e4m3" | "e4m3" => rllm_core::dtype::DType::FP8E4M3,
        "fp8_e5m2" | "fp8-e5m2" | "e5m2" => rllm_core::dtype::DType::FP8E5M2,
        "int8" | "i8" => rllm_core::dtype::DType::INT8,
        _ => {
            let inferred = if let Some(ref q) = model_config.quantization {
                // FP8 weight metadata describes the weight representation, not
                // the KV cache. Never infer an FP8 cache from FP8 weights.
                if q.kind == rllm_core::config::QuantizationKind::FP8 {
                    model_config.dtype
                } else {
                    rllm_core::optimizations::QuantizationPlan::from_config(q)
                        .map_err(anyhow::Error::msg)?
                        .kv_cache_dtype
                }
            } else {
                model_config.dtype
            };
            match inferred {
                // INT8 needs calibration tokens, so it is never chosen implicitly,
                // and the paged kernels have no F32 cache.
                DType::INT8 | DType::F32 => DType::F16,
                other => other,
            }
        }
    })
}

fn cache_config(args: &ServeArgs, model_config: &ModelConfig) -> Result<CacheConfig> {
    let cache_dtype = resolve_cache_dtype(&args.kv_cache_dtype, model_config)?;

    Ok(CacheConfig {
        block_size: BLOCK_SIZE,
        hash_block_size: BLOCK_SIZE,
        gpu_memory_utilization: args.gpu_memory_utilization,
        cpu_swap_bytes: 0,
        cache_dtype,
        num_gpu_blocks: num_cache_blocks(args, model_config.max_model_len),
        enable_prefix_caching: args.enable_prefix_caching,
        prefix_hash_algorithm: PrefixHashAlgorithm::Sha256Cbor,
        sliding_window: None,
    })
}

#[cfg(test)]
mod tests {
    use rllm_core::config::QuantizationKind;

    use super::*;

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_build_uses_a_cpu_worker() {
        assert!(default_worker_device().is_cpu());
    }

    #[test]
    fn parse_int8_quantization_requires_eight_bits() {
        let missing_bits = parse_quantization("int8", None, None).unwrap_err().to_string();
        assert!(missing_bits.contains("INT8 quantization requires --quant-bits 8"));

        let wrong_bits = parse_quantization("int8", Some(4), None).unwrap_err().to_string();
        assert!(wrong_bits.contains("INT8 quantization requires --quant-bits 8"));

        let config = parse_quantization("int8", Some(8), None).unwrap().unwrap();
        assert_eq!(config.kind, QuantizationKind::Int8);
        assert_eq!(config.bits, Some(8));
    }

    #[test]
    fn parse_unknown_quantization_fails() {
        for name in ["fp8", "fp8-e4m3", "fp8_e4m3"] {
            let config = parse_quantization(name, None, None).unwrap().unwrap();
            assert_eq!(config.kind, rllm_core::config::QuantizationKind::FP8);
        }
        let err = parse_quantization("made-up-format", None, None).unwrap_err().to_string();
        assert!(err.contains("unsupported quantization format"));
    }

    #[test]
    fn parse_packed_quantization_applies_safe_defaults() {
        let config = parse_quantization("gptq", None, None).unwrap().unwrap();
        assert_eq!(config.bits, Some(4));
        assert_eq!(config.group_size, Some(128));
        assert!(parse_quantization("modelopt", None, None).is_err());
        assert!(parse_quantization("torchao", None, None).is_err());
    }

    #[test]
    fn packed_checkpoint_override_cannot_change_awq_to_gptq() {
        let detected = parse_quantization("awq", Some(4), Some(128)).unwrap();
        let requested = parse_quantization("gptq", Some(4), Some(128)).unwrap();
        let error = validate_quantization_override(
            detected.as_ref(),
            requested.as_ref(),
            Path::new("/models/awq"),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("checkpoint uses awq"));
        assert!(error.contains("requests gptq"));
    }

    #[test]
    fn packed_checkpoint_override_requires_matching_geometry() {
        let detected = parse_quantization("gptq", Some(4), Some(128)).unwrap();
        let requested = parse_quantization("gptq", Some(4), Some(64)).unwrap();
        let error = validate_quantization_override(
            detected.as_ref(),
            requested.as_ref(),
            Path::new("/models/gptq"),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("incompatible gptq layout override"));
    }

    #[test]
    fn fp8_weight_quantization_does_not_imply_fp8_kv_cache() {
        let mut config = ModelConfig {
            model_id: "test".into(),
            architecture: "LlamaForCausalLM".into(),
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            num_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            max_model_len: 32,
            rope_theta: 10000.0,
            rope_scaling: None,
            dtype: DType::F16,
            quantization: Some(rllm_core::config::QuantizationConfig {
                kind: QuantizationKind::FP8,
                bits: Some(8),
                group_size: None,
            }),
            tokenizer_mode: rllm_core::config::TokenizerMode::Auto,
        };
        assert_eq!(resolve_cache_dtype("auto", &config).unwrap(), DType::F16);

        // INT8 weights must not silently select an uncalibrated INT8 cache.
        config.quantization = parse_quantization("int8", Some(8), None).unwrap();
        assert_eq!(resolve_cache_dtype("auto", &config).unwrap(), DType::F16);
        assert_eq!(resolve_cache_dtype("int8", &config).unwrap(), DType::INT8);
    }
}

fn scheduler_config(args: &ServeArgs) -> SchedulerConfig {
    SchedulerConfig {
        max_num_seqs: args.max_num_seqs,
        max_num_batched_tokens: args.max_num_batched_tokens,
        max_num_scheduled_tokens: args.max_num_batched_tokens,
        long_prefill_token_threshold: 2048,
        enable_chunked_prefill: true,
        scheduling_policy: SchedulingPolicy::FCFS,
        stream_interval: 1,
        async_scheduling: false,
    }
}

fn kv_cache_config(model_config: &ModelConfig, args: &ServeArgs) -> Result<KVCacheConfig> {
    let cache_dtype = resolve_cache_dtype(&args.kv_cache_dtype, model_config)?;
    Ok(KVCacheConfig {
        num_blocks: num_cache_blocks(args, model_config.max_model_len),
        spec: KVCacheSpec {
            block_size: BLOCK_SIZE,
            num_layers: model_config.num_layers,
            num_kv_heads: model_config.num_kv_heads,
            head_dim: model_config.head_dim,
            dtype: cache_dtype,
            sliding_window: None,
        },
    })
}

fn num_cache_blocks(args: &ServeArgs, max_model_len: usize) -> usize {
    let blocks_per_seq = max_model_len.div_ceil(BLOCK_SIZE).max(1);
    args.max_num_seqs.saturating_mul(blocks_per_seq).max(1)
}

// ── Handlers ───────────────────────────────────────────────────────────────

async fn docs_handler() -> Html<&'static str> {
    Html(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>rLLM API Documentation</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
  <link rel="icon" type="image/png" href="https://unpkg.com/swagger-ui-dist@5/favicon-32x32.png" sizes="32x32" />
  <link rel="icon" type="image/png" href="https://unpkg.com/swagger-ui-dist@5/favicon-16x16.png" sizes="16x16" />
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js" charset="UTF-8"></script>
  <script>
    window.onload = () => {
      window.ui = SwaggerUIBundle({
        url: '/openapi.yaml',
        dom_id: '#swagger-ui',
        deepLinking: true,
        presets: [
          SwaggerUIBundle.presets.apis,
        ],
        layout: "BaseLayout"
      });
    };
  </script>
</body>
</html>"#,
    )
}

async fn openapi_handler() -> impl axum::response::IntoResponse {
    ([(axum::http::header::CONTENT_TYPE, "text/yaml")], include_str!("../openapi.yaml"))
}

async fn health_handler() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok".to_string() })
}

/// Prometheus metrics endpoint.
async fn metrics_handler(State(state): State<AppState>) -> String {
    let rendered = state.metrics_handle.render();
    if rendered.is_empty() { "# no metrics recorded yet\n".to_string() } else { rendered }
}

#[derive(Serialize)]
struct DebugModelResponse {
    model: String,
    loaded: bool,
    model_dir: Option<String>,
    architecture: Option<String>,
    device: Option<String>,
    quantization: Option<String>,
    bits: Option<usize>,
    group_size: Option<usize>,
    kv_cache_dtype: Option<String>,
    transformer_layer_count: Option<usize>,
    quantized_layer_count: Option<usize>,
    packed_layer_count: Option<usize>,
}

async fn debug_model_handler(State(state): State<AppState>) -> Json<DebugModelResponse> {
    let runtime = state.runtime.as_ref();
    Json(DebugModelResponse {
        model: state.model_name.clone(),
        loaded: runtime.is_some(),
        model_dir: runtime.map(|rt| rt.model_dir.clone()),
        architecture: runtime.map(|rt| rt.architecture.clone()),
        device: runtime.map(|rt| rt.device.clone()),
        quantization: runtime.and_then(|rt| rt.quantization.clone()),
        bits: runtime.and_then(|rt| rt.quant_bits),
        group_size: runtime.and_then(|rt| rt.quant_group_size),
        kv_cache_dtype: runtime.map(|rt| rt.kv_cache_dtype.clone()),
        transformer_layer_count: runtime.map(|rt| rt.transformer_layer_count),
        quantized_layer_count: runtime.map(|rt| rt.quantized_layer_count),
        packed_layer_count: runtime.map(|rt| rt.packed_layer_count),
    })
}

#[tracing::instrument(skip(state), name = "http_list_models")]
async fn list_models_handler(State(state): State<AppState>) -> Json<ModelListResponse> {
    let now = now_timestamp();
    Json(ModelListResponse {
        object: "list".to_string(),
        data: std::iter::once(state.model_name.clone())
            .chain(
                state.runtime().map(|rt| rt.engine.loaded_lora_adapter_ids()).unwrap_or_default(),
            )
            .map(|id| ModelInfo {
                parent: (id != state.model_name).then(|| state.model_name.clone()),
                id,
                object: "model".to_string(),
                created: now,
                owned_by: "rllm".to_string(),
                quantization: state.runtime().and_then(|rt| rt.quantization.clone()),
                quant_bits: state.runtime().and_then(|rt| rt.quant_bits),
                transformer_layer_count: state.runtime().map(|rt| rt.transformer_layer_count),
                quantized_layer_count: state.runtime().map(|rt| rt.quantized_layer_count),
                packed_layer_count: state.runtime().map(|rt| rt.packed_layer_count),
            })
            .collect(),
    })
}

#[tracing::instrument(skip(state, req), name = "http_chat_completions")]
async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<serde_json::Value>,
) -> impl IntoResponse {
    let started = std::time::Instant::now();
    let req = match guided_request::<ChatCompletionRequest>(req) {
        Ok(req) => req,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                &e.to_string(),
                "invalid_request_error",
                started,
            );
        }
    };
    rllm_metrics::counter!("rllm_http_requests_total").increment(1);

    if let Err(error) =
        validate_structured_output_request(&req.structured_outputs, &req.response_format)
    {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error,
            "invalid_request_error",
            started,
        );
    }
    if let Err(error) = validate_tool_call_request(&req) {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error,
            "invalid_request_error",
            started,
        );
    }

    let request_sampling_params = chat_request_to_sampling_params(&req);
    if let Err(error) = validate_request_sampling_params(&request_sampling_params) {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error,
            "invalid_request_error",
            started,
        );
    }

    if req.messages.is_empty() {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            "messages must not be empty",
            "invalid_request_error",
            started,
        );
    }

    if req.messages.len() > state.max_input_messages {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &format!("too many messages: max is {}", state.max_input_messages),
            "invalid_request_error",
            started,
        );
    }

    let is_stream = req.stream.unwrap_or(false);
    let model = req.model.clone();
    let Some(runtime) = (match state.resolve_model(&req.model) {
        Ok(rt) => rt,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::NOT_FOUND,
                &e,
                "model_not_found",
                started,
            );
        }
    }) else {
        if is_stream {
            return placeholder_chat_stream_response(model, started);
        }
        return placeholder_chat_response(&state.model_name, started);
    };

    let messages = match messages_for_chat_template(&req) {
        Ok(messages) => messages,
        Err(error) => {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error,
                "invalid_request_error",
                started,
            );
        }
    };
    let tools = match tools_for_chat_template(&req) {
        Ok(tools) => tools,
        Err(error) => {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error,
                "invalid_request_error",
                started,
            );
        }
    };
    let tool_choice = match tool_choice_for_chat_template(&req) {
        Ok(tool_choice) => tool_choice,
        Err(error) => {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error,
                "invalid_request_error",
                started,
            );
        }
    };
    let prompt = match runtime
        .tokenizer
        .render_chat_with_tools_and_kwargs(
            messages,
            tools,
            tool_choice,
            req.parallel_tool_calls.unwrap_or(true),
            true,
            req.chat_template_kwargs.clone(),
        )
        .await
    {
        Ok(p) => p,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to render chat template: {e}"),
                "internal_error",
                started,
            );
        }
    };
    let token_ids = match runtime.tokenizer.encode(prompt.clone(), false).await {
        Ok(ids) => ids,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to tokenize chat prompt: {e}"),
                "internal_error",
                started,
            );
        }
    };
    let sampling_params = chat_request_to_sampling_params(&req);
    if let Err(e) = sampling_params.validate() {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &format!("invalid sampling params: {e}"),
            "invalid_request_error",
            started,
        );
    }

    let response_tools =
        if matches!(req.tool_choice.as_ref(), Some(ToolChoice::Mode(ToolChoiceMode::None))) {
            None
        } else {
            req.tools.clone()
        };
    let response_tool_choice = req.tool_choice.clone();
    let include_stream_usage =
        req.stream_options.as_ref().is_some_and(|options| options.include_usage);
    let reasoning_parser = state.reasoning_parser().cloned();

    if is_stream {
        let mut decoder = crate::server::StreamText::new(sampling_params.stop.clone());
        let inference_req = InferenceRequest {
            request_id: RequestId::new(),
            prompt: Some(prompt.clone()),
            token_ids: Some(token_ids),
            messages: None,
            sampling_params,
            arrival_time: std::time::Instant::now(),
            priority: 0,
            stream: true,
            cache_salt: None,
            lora_adapter_id: runtime.adapter.clone(),
        };
        let request_id = inference_req.request_id;
        let mut receiver = match runtime.engine.add_request_stream(inference_req) {
            Ok(rx) => rx,
            Err(e) => {
                return typed_error_response(
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    &format!("failed to submit stream request: {e}"),
                    "internal_error",
                    started,
                );
            }
        };

        let sse_stream = async_stream::stream! {
            let id = generate_completion_id("chatcmpl");
            let created = now_timestamp();
            let role_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![ChunkChoice {
                    index: 0,
                    delta: ChunkDelta {
                        role: Some("assistant".into()),
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                generation_time: None,
            };
            yield Ok::<_, std::convert::Infallible>(Event::default().data(serialize_sse(&role_chunk)));

            let elapsed_start = std::time::Instant::now();
            let mut tool_text = String::new();
            let mut arguments = crate::tool_parser::ArgumentStream::default();
            let mut reasoning_state = reasoning_parser.as_ref().map(|p| p.new_stream_state());
            let mut reasoning_text_so_far = String::new();
            while let Some(output) = receiver.recv().await {
                let Ok(chunk_text) = decoder.push(&runtime, &output).await else {
                    let _ = runtime.engine.abort_request(request_id);
                    yield Ok(Event::default().data(r#"{"error":{"message":"decode failed"}}"#));
                    return;
                };
                if response_tools.is_some() {
                    tool_text.push_str(&chunk_text);
                    if let Some(delta) = arguments.update(
                        &tool_text,
                        response_tools.as_deref().unwrap_or_default(),
                        crate::tool_call_parser_name(),
                        response_tool_choice.as_ref(),
                    ) {
                        let delta = ChunkDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: Some(vec![delta]),
                        };
                        yield Ok(Event::default().data(serialize_sse(&ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk".into(),
                            created,
                            model: model.clone(),
                            choices: vec![ChunkChoice { index: 0, delta, finish_reason: None }],
                            usage: None,
                            generation_time: None,
                        })));
                    }
                }
                let finished = output.finished || decoder.matched.is_some();
                if finished && !output.finished {
                    let _ = runtime.engine.abort_request(request_id);
                }
                let engine_finish_reason =
                    decoder.matched.as_ref().map(|_| "stop".to_owned()).or_else(|| {
                        output
                            .outputs
                            .first()
                            .and_then(|completion| completion.finish_reason)
                            .map(finish_reason_to_openai)
                    });

                if response_tools.is_some() {
                    if finished {
                        let buffered_tool_text = std::mem::take(&mut tool_text);
                        // Reasoning, if any, always precedes the tool call in
                        // the model's output; strip it before tool parsing
                        // sees the text, same as the non-streaming path.
                        let (reasoning_content, tool_source) = match &reasoning_parser {
                            Some(p) => {
                                let parsed = p.parse(&buffered_tool_text);
                                (parsed.reasoning_content, parsed.content.unwrap_or_default())
                            }
                            None => (None, buffered_tool_text),
                        };
                        let parsed = parse_chat_output_with_parser(
                            &tool_source,
                            response_tools.as_deref(),
                            crate::tool_call_parser_name(),
                            response_tool_choice.as_ref(),
                        );
                        let has_tool_calls = arguments.started() || parsed.tool_calls.is_some();
                        let delta = ChunkDelta {
                            role: None,
                            content: if arguments.started() && parsed.tool_calls.is_none() {
                                None
                            } else {
                                parsed.content
                            },
                            reasoning_content,
                            tool_calls: parsed.tool_calls.as_deref().and_then(|calls| {
                                let mut deltas = tool_calls_to_deltas(calls);
                                let emitted = arguments.emitted_call_count() as u32;
                                deltas.retain(|d| d.index >= emitted);
                                (!deltas.is_empty()).then_some(deltas)
                            }),
                        };
                        let finish_reason = if has_tool_calls {
                            Some("tool_calls".to_string())
                        } else {
                            engine_finish_reason
                        };
                        let content_chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChunkChoice { index: 0, delta, finish_reason }],
                            usage: include_stream_usage.then_some(UsageInfo {
                                prompt_tokens: output.usage.prompt_tokens,
                                completion_tokens: output.usage.completion_tokens,
                                total_tokens: output.usage.total_tokens,
                            }),
                            generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                        };
                        yield Ok(Event::default().data(serialize_sse(&content_chunk)));
                    }
                } else if !chunk_text.is_empty() || engine_finish_reason.is_some() {
                    let delta = match &mut reasoning_state {
                        Some(state) if !chunk_text.is_empty() => {
                            reasoning_text_so_far.push_str(&chunk_text);
                            let d = state.push(&chunk_text, &reasoning_text_so_far);
                            ChunkDelta {
                                role: None,
                                content: d.content,
                                reasoning_content: d.reasoning_content,
                                tool_calls: None,
                            }
                        }
                        _ => ChunkDelta {
                            role: None,
                            content: (!chunk_text.is_empty()).then_some(chunk_text),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                    };
                    if delta.content.is_some()
                        || delta.reasoning_content.is_some()
                        || engine_finish_reason.is_some()
                    {
                        let content_chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            usage: (include_stream_usage && engine_finish_reason.is_some()).then_some(
                                UsageInfo {
                                    prompt_tokens: output.usage.prompt_tokens,
                                    completion_tokens: output.usage.completion_tokens,
                                    total_tokens: output.usage.total_tokens,
                                },
                            ),
                            choices: vec![ChunkChoice {
                                index: 0,
                                delta,
                                finish_reason: engine_finish_reason,
                            }],
                            generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                        };
                        yield Ok(Event::default().data(serialize_sse(&content_chunk)));
                    }
                }

                if finished {
                    break;
                }
            }

            yield Ok(Event::default().data("[DONE]"));
        };

        rllm_metrics::histogram!("rllm_http_request_duration_seconds")
            .record(started.elapsed().as_secs_f64());
        return axum::response::Sse::new(sse_stream)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response();
    }

    let result = submit_and_collect(
        runtime,
        Some(prompt),
        token_ids,
        sampling_params,
        Duration::from_secs(state.request_timeout_secs),
    )
    .await;

    match result {
        Ok(completion) => {
            // Reasoning always precedes the answer/tool call in the model's
            // output, so it is stripped out before tool-call parsing sees
            // the text.
            let (reasoning_content, tool_source) = match &reasoning_parser {
                Some(p) => {
                    let parsed = p.parse(&completion.text);
                    (parsed.reasoning_content, parsed.content.unwrap_or_default())
                }
                None => (None, completion.text.clone()),
            };
            let parsed = parse_chat_output_with_parser(
                &tool_source,
                response_tools.as_deref(),
                crate::tool_call_parser_name(),
                response_tool_choice.as_ref(),
            );
            let finish_reason = if parsed.tool_calls.is_some() {
                "tool_calls".to_string()
            } else {
                completion.finish_reason
            };
            let response = ChatCompletionResponse {
                id: generate_completion_id("chatcmpl"),
                object: "chat.completion".to_string(),
                created: now_timestamp(),
                model,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatResponseMessage {
                        role: "assistant".into(),
                        content: parsed.content,
                        reasoning_content,
                        tool_calls: parsed.tool_calls,
                    },
                    finish_reason: Some(finish_reason),
                }],
                usage: completion.usage,
                generation_time: Some(completion.generation_time),
            };
            rllm_metrics::histogram!("rllm_http_request_duration_seconds")
                .record(started.elapsed().as_secs_f64());
            Json(response).into_response()
        }
        Err(err) => {
            tracing::error!("chat completion error: {:?}", err);
            error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred while processing your request.",
                started,
            )
        }
    }
}

#[tracing::instrument(skip(state, req), name = "http_completions")]
async fn completions_handler(
    State(state): State<AppState>,
    Json(req): Json<serde_json::Value>,
) -> impl IntoResponse {
    let started = std::time::Instant::now();
    let req = match guided_request::<CompletionRequest>(req) {
        Ok(req) => req,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                &e.to_string(),
                "invalid_request_error",
                started,
            );
        }
    };
    rllm_metrics::counter!("rllm_http_requests_total").increment(1);

    if let Err(error) =
        validate_structured_output_request(&req.structured_outputs, &req.response_format)
    {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error,
            "invalid_request_error",
            started,
        );
    }

    let request_sampling_params = completion_request_to_sampling_params(&req);
    if let Err(error) = validate_request_sampling_params(&request_sampling_params) {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error,
            "invalid_request_error",
            started,
        );
    }

    if let PromptInput::Multiple(items) = &req.prompt {
        if items.len() > 16 {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                "too many prompt variants: max is 16",
                "invalid_request_error",
                started,
            );
        }
    }

    let Some(runtime) = (match state.resolve_model(&req.model) {
        Ok(rt) => rt,
        Err(e) => {
            return typed_error_response(
                axum::http::StatusCode::NOT_FOUND,
                &e,
                "model_not_found",
                started,
            );
        }
    }) else {
        return placeholder_completion_response(&state.model_name, started);
    };

    let model = req.model.clone();
    match run_text_completion(runtime, req, Duration::from_secs(state.request_timeout_secs)).await {
        Ok(completion) => {
            let response = CompletionResponse {
                id: generate_completion_id("cmpl"),
                object: "text_completion".to_string(),
                created: now_timestamp(),
                model,
                choices: vec![CompletionChoice {
                    index: 0,
                    text: completion.text,
                    finish_reason: Some(completion.finish_reason),
                }],
                usage: completion.usage,
                generation_time: Some(completion.generation_time),
            };
            rllm_metrics::histogram!("rllm_http_request_duration_seconds")
                .record(started.elapsed().as_secs_f64());
            Json(response).into_response()
        }
        Err(err) => {
            tracing::error!("completion error: {:?}", err);
            error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred while processing your request.",
                started,
            )
        }
    }
}

/// Decode cumulative IDs so a byte-fallback token split across chunks
/// cannot turn into a permanent replacement character in the output.
pub(crate) struct StreamText {
    ids: Vec<u32>,
    stops: Vec<String>,
    emitted: usize,
    pub(crate) matched: Option<String>,
}
impl StreamText {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        Self { ids: vec![], stops, emitted: 0, matched: None }
    }
    pub(crate) async fn push(
        &mut self,
        rt: &ModelRuntime,
        output: &rllm_core::output::RequestOutput,
    ) -> Result<String> {
        for c in &output.outputs {
            self.ids.extend_from_slice(&c.token_ids);
        }
        let text = rt.tokenizer.decode(self.ids.clone(), true).await?;
        Ok(self.delta(&text, output.finished))
    }
    fn delta(&mut self, text: &str, finished: bool) -> String {
        let mut end = text.len();
        if let Some((pos, stop)) = first_stop(text, &self.stops) {
            self.matched = Some(stop.to_owned());
            end = pos;
        } else if !finished {
            end = text.trim_end_matches('�').len();
            let safe = end;
            for stop in &self.stops {
                for (i, _) in stop.char_indices().skip(1) {
                    if text[..safe].ends_with(&stop[..i]) {
                        end = end.min(safe - i);
                    }
                }
            }
        }
        let delta = text.get(self.emitted..end).unwrap_or_default().to_owned();
        self.emitted = self.emitted.max(end);
        delta
    }
}
fn first_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s).map(|i| (i, s.as_str())))
        .min_by_key(|v| v.0)
}
#[test]
fn split_unicode_stop() {
    let mut d = StreamText::new(vec!["終止".into()]);
    assert_eq!(d.delta("hi�", false), "hi");
    assert_eq!(d.delta("hi終", false), "");
    assert_eq!(d.delta("hi終止more", true), "");
    assert_eq!(d.matched.as_deref(), Some("終止"));
}
pub(crate) struct EngineCompletion {
    pub(crate) matched_stop: Option<String>,
    pub(crate) text: String,
    pub(crate) usage: UsageInfo,
    pub(crate) finish_reason: String,
    pub(crate) generation_time: f64,
}

pub(crate) async fn run_text_completion(
    runtime: ModelRuntime,
    req: CompletionRequest,
    timeout: Duration,
) -> Result<EngineCompletion> {
    let prompt = match &req.prompt {
        PromptInput::Single(text) => text.clone(),
        PromptInput::Multiple(items) => items.join("\n"),
    };
    let token_ids = runtime
        .tokenizer
        .encode(prompt.clone(), true)
        .await
        .context("tokenizing completion prompt")?;
    let sampling_params = completion_request_to_sampling_params(&req);
    sampling_params.validate().context("invalid sampling params")?;

    submit_and_collect(runtime, Some(prompt), token_ids, sampling_params, timeout).await
}

pub(crate) async fn submit_and_collect(
    runtime: ModelRuntime,
    prompt: Option<String>,
    token_ids: Vec<u32>,
    sampling_params: rllm_core::request::SamplingParams,
    timeout: Duration,
) -> Result<EngineCompletion> {
    let start_time = std::time::Instant::now();
    let request_id = RequestId::new();
    let max_tokens = sampling_params.max_tokens.unwrap_or(16);
    tracing::info!(
        request_id = ?request_id,
        prompt_tokens = token_ids.len(),
        max_tokens,
        "submitting request to inference engine"
    );

    let stops = sampling_params.stop.clone();
    let mut matched_stop = None;
    let mut receiver = runtime.engine.add_request_stream(InferenceRequest {
        request_id,
        prompt,
        token_ids: Some(token_ids.clone()),
        messages: None,
        sampling_params,
        arrival_time: std::time::Instant::now(),
        priority: 0,
        stream: false,
        cache_salt: None,
        lora_adapter_id: runtime.adapter.clone(),
    })?;

    let mut generated_ids = Vec::new();
    let mut finish_reason = "length".to_string();

    let collect = async {
        while let Some(output) = receiver.recv().await {
            for completion in &output.outputs {
                generated_ids.extend_from_slice(&completion.token_ids);
                if let Some(reason) = completion.finish_reason {
                    if reason == FinishReason::Error {
                        anyhow::bail!("inference executor failed while generating the request");
                    }
                    finish_reason = finish_reason_to_openai(reason);
                }
            }
            if !stops.is_empty() {
                let decoded = runtime.tokenizer.decode(generated_ids.clone(), true).await?;
                if let Some((_, stop)) = first_stop(&decoded, &stops) {
                    matched_stop = Some(stop.to_owned());
                    finish_reason = "stop".into();
                    if !output.finished {
                        let _ = runtime.engine.abort_request(request_id);
                    }
                    return Ok(());
                }
            }
            if output.finished {
                return Ok::<(), anyhow::Error>(());
            }
        }
        anyhow::bail!("Engine closed output stream before finishing request")
    };
    tokio::time::timeout(timeout, collect)
        .await
        .context("request timed out waiting for model output")??;

    let mut text = runtime
        .tokenizer
        .decode(generated_ids.clone(), true)
        .await
        .context("decoding generated tokens")?;
    let duration = start_time.elapsed();
    tracing::info!(
        request_id = ?request_id,
        completion_tokens = generated_ids.len(),
        finish_reason = %finish_reason,
        duration = ?duration,
        "request completed"
    );

    if let Some((pos, _)) = first_stop(&text, &stops) {
        text.truncate(pos);
    }
    Ok(EngineCompletion {
        matched_stop,
        text,
        usage: UsageInfo {
            prompt_tokens: u32::try_from(token_ids.len()).unwrap_or(u32::MAX),
            completion_tokens: u32::try_from(generated_ids.len()).unwrap_or(u32::MAX),
            total_tokens: u32::try_from(token_ids.len())
                .unwrap_or(u32::MAX)
                .saturating_add(u32::try_from(generated_ids.len()).unwrap_or(u32::MAX)),
        },
        finish_reason,
        generation_time: duration.as_secs_f64(),
    })
}

pub(crate) fn serialize_sse<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_else(|e| {
        tracing::error!("SSE serialization failed: {}", e);
        r#"{"error":"internal serialization error"}"#.to_string()
    })
}

pub(crate) fn finish_reason_to_openai(reason: FinishReason) -> String {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Aborted => "stop",
        FinishReason::Error => "error",
    }
    .to_string()
}

fn error_response(
    status: axum::http::StatusCode,
    message: &str,
    started: std::time::Instant,
) -> axum::response::Response {
    typed_error_response(status, message, "server_error", started)
}

fn typed_error_response(
    status: axum::http::StatusCode,
    message: &str,
    error_type: &str,
    started: std::time::Instant,
) -> axum::response::Response {
    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: message.to_string(),
                error_type: error_type.into(),
                code: None,
            },
        }),
    )
        .into_response()
}

fn placeholder_chat_stream_response(
    model: String,
    started: std::time::Instant,
) -> axum::response::Response {
    let sse_stream = async_stream::stream! {
        let done_chunk = ChatCompletionChunk {
            id: generate_completion_id("chatcmpl"),
            object: "chat.completion.chunk".to_string(),
            created: now_timestamp(),
            model,
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant".into()),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some("stop".into()),
            }],
            usage: None,
            generation_time: Some(started.elapsed().as_secs_f64()),
        };
        yield Ok::<_, std::convert::Infallible>(
            Event::default().data(serialize_sse(&done_chunk))
        );
        yield Ok(Event::default().data("[DONE]"));
    };

    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    axum::response::Sse::new(sse_stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

fn placeholder_chat_response(model: &str, started: std::time::Instant) -> axum::response::Response {
    let response = ChatCompletionResponse {
        id: generate_completion_id("chatcmpl"),
        object: "chat.completion".to_string(),
        created: now_timestamp(),
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant".into(),
                content: Some(String::new()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: Some("stop".into()),
        }],
        usage: UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        generation_time: Some(started.elapsed().as_secs_f64()),
    };
    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    Json(response).into_response()
}

fn placeholder_completion_response(
    model: &str,
    started: std::time::Instant,
) -> axum::response::Response {
    let response = CompletionResponse {
        id: generate_completion_id("cmpl"),
        object: "text_completion".to_string(),
        created: now_timestamp(),
        model: model.to_string(),
        choices: vec![CompletionChoice {
            index: 0,
            text: String::new(),
            finish_reason: Some("stop".into()),
        }],
        usage: UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        generation_time: Some(started.elapsed().as_secs_f64()),
    };
    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    Json(response).into_response()
}
