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
    pub(crate) speculative_decoding: Option<rllm_core::request::SpeculativeDecodingConfig>,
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

impl ModelRuntime {
    /// Apply the server's default speculative decoding configuration when the
    /// request did not specify one.
    ///
    /// Structured-output and multi-choice (`n > 1`) requests are left without
    /// speculative decoding so `SamplingParams::validate()` does not reject
    /// structured-output requests and per-choice `n = 1` fan-out cannot enable
    /// speculative decode on multi-choice requests. Stochastic single-choice
    /// requests safely fall back to normal decode via
    /// `SamplingParams::speculative_ngram_config()`.
    pub(crate) fn apply_default_speculative_decoding(
        &self,
        sampling_params: &mut rllm_core::request::SamplingParams,
    ) {
        if sampling_params.speculative_decoding.is_none()
            && sampling_params.structured_outputs.is_none()
            && sampling_params.beam_search.is_none()
            && sampling_params.n == 1
        {
            sampling_params.speculative_decoding = self.speculative_decoding.clone();
        }
    }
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
    let _ = args.speculative_decoding_config().map_err(anyhow::Error::msg)?;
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
    let speculative_decoding = args.speculative_decoding_config().map_err(anyhow::Error::msg)?;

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

    let max_model_len = servable_model_len(model_config.max_model_len, num_gpu_blocks);
    if max_model_len < model_config.max_model_len {
        tracing::warn!(
            requested = model_config.max_model_len,
            max_model_len,
            num_gpu_blocks,
            "the KV cache is smaller than one full-length sequence; limiting the context length. \
             Raise --gpu-memory-utilization or use a smaller --kv-cache-dtype for longer contexts"
        );
    }
    let mut scheduler =
        Scheduler::new(scheduler_config, &cache_config, num_gpu_blocks, max_model_len);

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
        speculative_decoding,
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

    #[test]
    fn context_length_is_limited_to_what_the_cache_holds() {
        assert_eq!(servable_model_len(4096, 257), 4096);
        assert_eq!(servable_model_len(65536, 2628), 2627 * BLOCK_SIZE);
        assert_eq!(servable_model_len(4096, 0), 0);
    }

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

    struct RecordedSubmission {
        request_id: RequestId,
        sampling_params: rllm_core::request::SamplingParams,
        prompt_len: usize,
    }

    struct ScriptedExecutorState {
        scripts: std::collections::VecDeque<Vec<u32>>,
        active: std::collections::HashMap<RequestId, std::collections::VecDeque<u32>>,
        submissions: Vec<RecordedSubmission>,
        aborted: Vec<RequestId>,
        step_delay: Option<Duration>,
    }

    struct ScriptedExecutor {
        state: Arc<std::sync::Mutex<ScriptedExecutorState>>,
    }

    impl ScriptedExecutor {
        fn new(scripts: Vec<Vec<u32>>) -> (Self, Arc<std::sync::Mutex<ScriptedExecutorState>>) {
            let state = Arc::new(std::sync::Mutex::new(ScriptedExecutorState {
                scripts: scripts.into_iter().collect(),
                active: std::collections::HashMap::new(),
                submissions: Vec::new(),
                aborted: Vec::new(),
                step_delay: None,
            }));
            (Self { state: state.clone() }, state)
        }
    }

    impl Executor for ScriptedExecutor {
        fn initialize(
            &mut self,
            _kv_cache_configs: &[KVCacheConfig],
            _gpu_memory_utilization: f32,
        ) -> Result<usize> {
            Ok(64)
        }

        fn determine_available_memory(&self) -> Result<usize> {
            Ok(0)
        }

        fn execute_model(
            &mut self,
            scheduler_output: &rllm_scheduler::SchedulerOutput,
        ) -> Result<rllm_executor::executor::ExecutorOutput> {
            let step_delay = self.state.lock().unwrap().step_delay;
            if let Some(delay) = step_delay {
                std::thread::sleep(delay);
            }
            let mut state = self.state.lock().unwrap();
            let mut per_request_outputs = Vec::new();
            for request_id in scheduler_output
                .scheduled_new
                .iter()
                .chain(scheduler_output.scheduled_cached.iter())
                .chain(scheduler_output.scheduled_running.iter())
            {
                if scheduler_output.continuing_prefill.contains(request_id) {
                    continue;
                }
                let token_id = state
                    .active
                    .get_mut(request_id)
                    .and_then(std::collections::VecDeque::pop_front)
                    .unwrap_or(0);
                per_request_outputs.push(rllm_executor::executor::PerRequestOutput {
                    request_id: *request_id,
                    token_ids: vec![token_id],
                    logprobs: vec![None],
                });
            }
            Ok(rllm_executor::executor::ExecutorOutput { per_request_outputs })
        }

        fn add_request(
            &mut self,
            request_id: RequestId,
            prompt_token_ids: Vec<u32>,
            sampling_params: rllm_core::request::SamplingParams,
            _lora_adapter_id: Option<String>,
        ) -> Result<()> {
            let mut state = self.state.lock().unwrap();
            state.submissions.push(RecordedSubmission {
                request_id,
                sampling_params,
                prompt_len: prompt_token_ids.len(),
            });
            let script = state.scripts.pop_front().unwrap_or_else(|| vec![0]);
            state.active.insert(request_id, script.into_iter().collect());
            Ok(())
        }

        fn abort_request(&mut self, request_id: &RequestId) {
            let mut state = self.state.lock().unwrap();
            state.active.remove(request_id);
            state.aborted.push(*request_id);
        }

        fn shutdown(&mut self) {}
    }

    fn test_tokenizer_pool() -> Arc<AsyncTokenizerPool> {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 0,
                "content": "</s>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "</s>": 0,
                    "hello": 1,
                    "world": 2,
                    "alpha": 3,
                    "beta": 4,
                    "gamma": 5,
                    "more": 6,
                    "<think>": 7,
                    "plan": 8,
                    "</think>": 9,
                    "<unk>": 10
                },
                "unk_token": "<unk>"
            }
        });
        let path =
            std::env::temp_dir().join(format!("rllm-n-test-tok-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&path, json.to_string()).unwrap();
        let tokenizer = Tokenizer::from_file(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        Arc::new(AsyncTokenizerPool::new(tokenizer, 2))
    }

    fn test_state_with_scripts(
        scripts: Vec<Vec<u32>>,
        reasoning_parser: Option<Arc<dyn crate::reasoning::ReasoningParser>>,
    ) -> (AppState, Arc<std::sync::Mutex<ScriptedExecutorState>>) {
        test_state_with_scripts_and_speculative(scripts, reasoning_parser, None)
    }

    fn test_state_with_scripts_and_speculative(
        scripts: Vec<Vec<u32>>,
        reasoning_parser: Option<Arc<dyn crate::reasoning::ReasoningParser>>,
        speculative_decoding: Option<rllm_core::request::SpeculativeDecodingConfig>,
    ) -> (AppState, Arc<std::sync::Mutex<ScriptedExecutorState>>) {
        let (executor, exec_state) = ScriptedExecutor::new(scripts);
        let scheduler_config = SchedulerConfig {
            max_num_seqs: 16,
            max_num_batched_tokens: 256,
            max_num_scheduled_tokens: 256,
            long_prefill_token_threshold: 2048,
            enable_chunked_prefill: true,
            scheduling_policy: SchedulingPolicy::FCFS,
            stream_interval: 1,
            async_scheduling: false,
        };
        let cache_config = CacheConfig {
            block_size: BLOCK_SIZE,
            hash_block_size: BLOCK_SIZE,
            gpu_memory_utilization: 0.9,
            cpu_swap_bytes: 0,
            cache_dtype: DType::F16,
            num_gpu_blocks: 64,
            enable_prefix_caching: false,
            prefix_hash_algorithm: PrefixHashAlgorithm::Sha256Cbor,
            sliding_window: None,
        };
        let scheduler = Scheduler::new(scheduler_config, &cache_config, 64, 256);
        let core = EngineCore::new(Box::new(executor), scheduler, 0).with_stop_token_ids(vec![0]);
        let engine = Arc::new(AsyncLLMEngine::new(core));
        let runtime = ModelRuntime {
            adapter: None,
            lora_enabled: false,
            adapter_paths: Arc::new(std::collections::HashMap::new()),
            engine,
            tokenizer: test_tokenizer_pool(),
            speculative_decoding,
            model_dir: String::new(),
            architecture: "TestArch".to_string(),
            device: "cpu".to_string(),
            quantization: None,
            quant_bits: None,
            quant_group_size: None,
            kv_cache_dtype: "F16".to_string(),
            transformer_layer_count: 1,
            quantized_layer_count: 0,
            packed_layer_count: 0,
        };
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let state = AppState::with_runtime(
            "test-model".to_string(),
            recorder.handle(),
            runtime,
            None,
            "*".to_string(),
            false,
            64,
            30,
            256,
            reasoning_parser,
        );
        (state, exec_state)
    }

    fn placeholder_state() -> AppState {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        AppState::new("test-model".to_string(), recorder.handle())
    }

    async fn post_json(
        router: &mut Router,
        uri: &str,
        body: serde_json::Value,
    ) -> axum::response::Response {
        let req = axum::http::Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        std::future::poll_fn(|cx| {
            <Router as tower::Service<axum::http::Request<axum::body::Body>>>::poll_ready(
                router, cx,
            )
        })
        .await
        .expect("router ready");
        <Router as tower::Service<axum::http::Request<axum::body::Body>>>::call(router, req)
            .await
            .expect("router response")
    }

    #[tokio::test]
    async fn oversized_chat_is_rejected_before_streaming() {
        let (state, executor) = test_state_with_scripts(vec![], None);
        let mut router = build_router(state);
        for endpoint in ["/v1/chat/completions", "/v1/messages"] {
            for stream in [false, true] {
                let resp = post_json(
                    &mut router,
                    endpoint,
                    serde_json::json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hello ".repeat(257)}],
                        "max_tokens": 5,
                        "stream": stream
                    }),
                )
                .await;
                assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
                let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert!(body["error"]["message"].as_str().unwrap().contains("256-token"));
            }
        }
        assert!(executor.lock().unwrap().submissions.is_empty());
    }

    #[tokio::test]
    async fn prompts_must_leave_room_for_generation() {
        let (state, executor) = test_state_with_scripts(vec![vec![3]], None);
        let mut router = build_router(state);
        for stream in [false, true] {
            for len in [256, 257] {
                let resp = post_json(
                    &mut router,
                    "/v1/completions",
                    serde_json::json!({
                        "model": "test-model",
                        "prompt": ["hello", "world ".repeat(len)],
                        "stream": stream
                    }),
                )
                .await;
                assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
                let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(body["error"]["type"], "invalid_request_error");
            }
        }
        assert!(executor.lock().unwrap().submissions.is_empty());
        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello ".repeat(255),
                "max_tokens": 5
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: CompletionResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body.usage.total_tokens, 256);
        assert_eq!(body.choices[0].finish_reason.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn chat_completions_multi_choice_ordering_finish_usage_and_seeds() {
        // Choice 0: "alpha" + EOS (2 tokens, stop)
        // Choice 1: "beta gamma more" (3 tokens, length at max_tokens=3)
        // Choice 2: "gamma" + EOS (2 tokens, stop)
        let (state, exec_state) =
            test_state_with_scripts(vec![vec![3, 0], vec![4, 5, 6], vec![5, 0]], None);
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "n": 3,
                "max_tokens": 3,
                "temperature": 0.8,
                "seed": 42
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(body.choices.len(), 3);
        assert_eq!(body.choices[0].index, 0);
        assert_eq!(body.choices[1].index, 1);
        assert_eq!(body.choices[2].index, 2);
        assert_eq!(body.choices[0].message.content.as_deref(), Some("alpha"));
        assert_eq!(body.choices[1].message.content.as_deref(), Some("beta gamma more"));
        assert_eq!(body.choices[2].message.content.as_deref(), Some("gamma"));
        assert_eq!(body.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(body.choices[1].finish_reason.as_deref(), Some("length"));
        assert_eq!(body.choices[2].finish_reason.as_deref(), Some("stop"));

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 3);
        let prompt_len = guard.submissions[0].prompt_len as u32;
        assert!(prompt_len > 0);
        assert_eq!(body.usage.prompt_tokens, prompt_len);
        assert_eq!(body.usage.completion_tokens, 7);
        assert_eq!(body.usage.total_tokens, prompt_len + 7);

        let unique_ids: std::collections::HashSet<RequestId> =
            guard.submissions.iter().map(|s| s.request_id).collect();
        assert_eq!(unique_ids.len(), 3);
        assert!(guard.submissions.iter().all(|s| s.sampling_params.n == 1));
        let seeds: Vec<Option<u64>> =
            guard.submissions.iter().map(|s| s.sampling_params.seed).collect();
        assert_eq!(seeds, vec![Some(42), Some(43), Some(44)]);
    }

    #[tokio::test]
    async fn completions_multi_choice_ordering_finish_usage_and_seeds() {
        let (state, exec_state) =
            test_state_with_scripts(vec![vec![3, 0], vec![4, 5, 6], vec![5, 0]], None);
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello world",
                "n": 3,
                "max_tokens": 3,
                "temperature": 0.7,
                "seed": 100
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: CompletionResponse = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(body.choices.len(), 3);
        assert_eq!(body.choices[0].index, 0);
        assert_eq!(body.choices[1].index, 1);
        assert_eq!(body.choices[2].index, 2);
        assert_eq!(body.choices[0].text, "alpha");
        assert_eq!(body.choices[1].text, "beta gamma more");
        assert_eq!(body.choices[2].text, "gamma");
        assert_eq!(body.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(body.choices[1].finish_reason.as_deref(), Some("length"));
        assert_eq!(body.choices[2].finish_reason.as_deref(), Some("stop"));

        assert_eq!(body.usage.prompt_tokens, 2);
        assert_eq!(body.usage.completion_tokens, 7);
        assert_eq!(body.usage.total_tokens, 9);

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 3);
        assert!(guard.submissions.iter().all(|s| s.sampling_params.n == 1));
        let seeds: Vec<Option<u64>> =
            guard.submissions.iter().map(|s| s.sampling_params.seed).collect();
        assert_eq!(seeds, vec![Some(100), Some(101), Some(102)]);
    }

    #[tokio::test]
    async fn chat_completions_streaming_multi_choice_emits_indexed_finish_and_final_usage() {
        let (state, exec_state) =
            test_state_with_scripts(vec![vec![3, 0], vec![4, 5, 6], vec![5, 0]], None);
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "n": 3,
                "max_tokens": 3,
                "temperature": 0.8,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let sse = String::from_utf8(bytes.to_vec()).unwrap();
        let events: Vec<&str> =
            sse.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!(events.last().copied(), Some("[DONE]"));

        let chunks: Vec<ChatCompletionChunk> = events[..events.len() - 1]
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();

        let mut role_indices = Vec::new();
        let mut content_by_index: std::collections::HashMap<u32, String> =
            std::collections::HashMap::new();
        let mut finish_by_index: std::collections::HashMap<u32, String> =
            std::collections::HashMap::new();
        let mut usage_chunks = Vec::new();

        for chunk in &chunks {
            if let Some(usage) = &chunk.usage {
                assert!(chunk.choices.is_empty());
                usage_chunks.push(usage.clone());
            }
            for choice in &chunk.choices {
                if choice.delta.role.is_some() {
                    role_indices.push(choice.index);
                }
                if let Some(content) = &choice.delta.content {
                    content_by_index.entry(choice.index).or_default().push_str(content);
                }
                if let Some(reason) = &choice.finish_reason {
                    finish_by_index.insert(choice.index, reason.clone());
                }
            }
        }

        assert_eq!(role_indices, vec![0, 1, 2]);
        assert_eq!(content_by_index.get(&0).map(String::as_str), Some("alpha"));
        assert_eq!(content_by_index.get(&1).map(String::as_str), Some("beta gamma more"));
        assert_eq!(content_by_index.get(&2).map(String::as_str), Some("gamma"));
        assert_eq!(finish_by_index.get(&0).map(String::as_str), Some("stop"));
        assert_eq!(finish_by_index.get(&1).map(String::as_str), Some("length"));
        assert_eq!(finish_by_index.get(&2).map(String::as_str), Some("stop"));

        assert_eq!(usage_chunks.len(), 1);
        let prompt_len = exec_state.lock().unwrap().submissions[0].prompt_len as u32;
        assert_eq!(usage_chunks[0].prompt_tokens, prompt_len);
        assert_eq!(usage_chunks[0].completion_tokens, 7);
        assert_eq!(usage_chunks[0].total_tokens, prompt_len + 7);
        // Final chunk before [DONE] must be the usage chunk.
        assert!(chunks.last().unwrap().usage.is_some());
    }

    #[tokio::test]
    async fn chat_completions_multi_choice_parses_reasoning_per_choice() {
        let parser: Arc<dyn crate::reasoning::ReasoningParser> =
            Arc::from(crate::reasoning::parser_by_name("deepseek_r1").unwrap());
        let (state, _) =
            test_state_with_scripts(vec![vec![7, 8, 9, 3, 0], vec![4, 0]], Some(parser));
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "n": 2,
                "max_tokens": 8,
                "temperature": 0.7
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: ChatCompletionResponse = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(body.choices.len(), 2);
        assert_eq!(body.choices[0].message.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(body.choices[0].message.content.as_deref(), Some("alpha"));
        assert_eq!(body.choices[1].message.reasoning_content, None);
        assert_eq!(body.choices[1].message.content.as_deref(), Some("beta"));
    }

    #[tokio::test]
    async fn placeholders_match_requested_n_cardinality() {
        let mut router = build_router(placeholder_state());

        let chat_resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 3
            }),
        )
        .await;
        assert_eq!(chat_resp.status(), axum::http::StatusCode::OK);
        let chat_bytes = axum::body::to_bytes(chat_resp.into_body(), usize::MAX).await.unwrap();
        let chat: ChatCompletionResponse = serde_json::from_slice(&chat_bytes).unwrap();
        let chat_indices: Vec<u32> = chat.choices.iter().map(|c| c.index).collect();
        assert_eq!(chat_indices, vec![0, 1, 2]);

        let stream_resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 3,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        )
        .await;
        assert_eq!(stream_resp.status(), axum::http::StatusCode::OK);
        let stream_bytes = axum::body::to_bytes(stream_resp.into_body(), usize::MAX).await.unwrap();
        let sse = String::from_utf8(stream_bytes.to_vec()).unwrap();
        let events: Vec<&str> =
            sse.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!(events.len(), 5); // 3 indexed choice chunks + 1 usage chunk + [DONE]
        assert_eq!(events[4], "[DONE]");
        let usage_chunk: ChatCompletionChunk = serde_json::from_str(events[3]).unwrap();
        assert!(usage_chunk.choices.is_empty());
        assert!(usage_chunk.usage.is_some());

        let cmpl_resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "n": 3
            }),
        )
        .await;
        assert_eq!(cmpl_resp.status(), axum::http::StatusCode::OK);
        let cmpl_bytes = axum::body::to_bytes(cmpl_resp.into_body(), usize::MAX).await.unwrap();
        let cmpl: CompletionResponse = serde_json::from_slice(&cmpl_bytes).unwrap();
        let cmpl_indices: Vec<u32> = cmpl.choices.iter().map(|c| c.index).collect();
        assert_eq!(cmpl_indices, vec![0, 1, 2]);

        let cmpl_stream_resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": ["hi", "there"],
                "n": 2,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        )
        .await;
        assert_eq!(cmpl_stream_resp.status(), axum::http::StatusCode::OK);
        let cmpl_stream_bytes =
            axum::body::to_bytes(cmpl_stream_resp.into_body(), usize::MAX).await.unwrap();
        let cmpl_sse = String::from_utf8(cmpl_stream_bytes.to_vec()).unwrap();
        let cmpl_events: Vec<&str> =
            cmpl_sse.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!(cmpl_events.len(), 6); // 4 indexed choice chunks + 1 usage chunk + [DONE]
        assert_eq!(cmpl_events[5], "[DONE]");
        let cmpl_usage_chunk: CompletionChunk = serde_json::from_str(cmpl_events[4]).unwrap();
        assert_eq!(cmpl_usage_chunk.object, "text_completion");
        assert!(cmpl_usage_chunk.choices.is_empty());
        assert!(cmpl_usage_chunk.usage.is_some());
    }

    #[tokio::test]
    async fn completions_multi_prompt_cardinality_ordering_usage_and_seeds() {
        // Prompt 0 ("hello world", 2 tokens):
        //   choice 0 -> "alpha" + EOS (2 tokens, stop)
        //   choice 1 -> "beta gamma more" (3 tokens, length)
        // Prompt 1 ("alpha", 1 token):
        //   choice 2 -> "gamma" + EOS (2 tokens, stop)
        //   choice 3 -> "more alpha beta" (3 tokens, length)
        let (state, exec_state) = test_state_with_scripts(
            vec![vec![3, 0], vec![4, 5, 6], vec![5, 0], vec![6, 3, 4]],
            None,
        );
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": ["hello world", "alpha"],
                "n": 2,
                "max_tokens": 3,
                "temperature": 0.8,
                "seed": 200
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: CompletionResponse = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(body.choices.len(), 4);
        let indices: Vec<u32> = body.choices.iter().map(|c| c.index).collect();
        assert_eq!(indices, vec![0, 1, 2, 3]);
        assert_eq!(body.choices[0].text, "alpha");
        assert_eq!(body.choices[1].text, "beta gamma more");
        assert_eq!(body.choices[2].text, "gamma");
        assert_eq!(body.choices[3].text, "more alpha beta");
        assert_eq!(body.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(body.choices[1].finish_reason.as_deref(), Some("length"));
        assert_eq!(body.choices[2].finish_reason.as_deref(), Some("stop"));
        assert_eq!(body.choices[3].finish_reason.as_deref(), Some("length"));

        // Prompt tokens counted once per prompt (2 + 1 = 3); completion tokens summed across all 4 choices.
        assert_eq!(body.usage.prompt_tokens, 3);
        assert_eq!(body.usage.completion_tokens, 10);
        assert_eq!(body.usage.total_tokens, 13);

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 4);
        let prompt_lens: Vec<usize> = guard.submissions.iter().map(|s| s.prompt_len).collect();
        assert_eq!(prompt_lens, vec![2, 2, 1, 1]);
        let seeds: Vec<Option<u64>> =
            guard.submissions.iter().map(|s| s.sampling_params.seed).collect();
        assert_eq!(seeds, vec![Some(200), Some(201), Some(202), Some(203)]);
    }

    #[tokio::test]
    async fn completions_streaming_multi_choice_finish_reasons_stop_and_usage() {
        // Choice 0: "alpha" + EOS (2 tokens, stop)
        // Choice 1: "alpha beta gamma" -> hits stop string "beta" on token 4 (2 tokens, stop, early abort)
        // Choice 2: "gamma more alpha" (3 tokens, length at max_tokens=3)
        let (state, exec_state) =
            test_state_with_scripts(vec![vec![3, 0], vec![3, 4, 5], vec![5, 6, 3]], None);
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello world",
                "n": 3,
                "max_tokens": 3,
                "temperature": 0.8,
                "stop": ["beta"],
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let content_type =
            resp.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
        assert!(content_type.contains("text/event-stream"));

        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let sse = String::from_utf8(bytes.to_vec()).unwrap();
        let events: Vec<&str> =
            sse.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!(events.last().copied(), Some("[DONE]"));
        assert_eq!(events.iter().filter(|&&e| e == "[DONE]").count(), 1);

        let chunks: Vec<CompletionChunk> = events[..events.len() - 1]
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();

        let mut text_by_index: std::collections::HashMap<u32, String> =
            std::collections::HashMap::new();
        let mut finish_by_index: std::collections::HashMap<u32, Vec<String>> =
            std::collections::HashMap::new();
        let mut usage_chunks = Vec::new();

        for chunk in &chunks {
            assert_eq!(chunk.object, "text_completion");
            if let Some(usage) = &chunk.usage {
                assert!(chunk.choices.is_empty());
                usage_chunks.push(usage.clone());
            }
            for choice in &chunk.choices {
                text_by_index.entry(choice.index).or_default().push_str(&choice.text);
                if let Some(reason) = &choice.finish_reason {
                    finish_by_index.entry(choice.index).or_default().push(reason.clone());
                }
            }
        }

        assert_eq!(text_by_index.get(&0).map(String::as_str), Some("alpha"));
        assert_eq!(text_by_index.get(&1).map(String::as_str), Some("alpha "));
        assert_eq!(text_by_index.get(&2).map(String::as_str), Some("gamma more alpha"));

        // Each choice emits exactly one finish_reason.
        assert_eq!(finish_by_index.get(&0).map(Vec::as_slice), Some(&["stop".to_string()][..]));
        assert_eq!(finish_by_index.get(&1).map(Vec::as_slice), Some(&["stop".to_string()][..]));
        assert_eq!(finish_by_index.get(&2).map(Vec::as_slice), Some(&["length".to_string()][..]));

        assert_eq!(usage_chunks.len(), 1);
        assert!(chunks.last().unwrap().usage.is_some());
        assert_eq!(usage_chunks[0].prompt_tokens, 2);
        assert_eq!(usage_chunks[0].completion_tokens, 7);
        assert_eq!(usage_chunks[0].total_tokens, 9);

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 3);
    }

    #[tokio::test]
    async fn completions_streaming_multi_prompt_and_omits_usage_when_disabled() {
        let (state, exec_state) =
            test_state_with_scripts(vec![vec![3, 0], vec![4, 0], vec![5, 0], vec![6, 0]], None);
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": ["hello world", "alpha"],
                "n": 2,
                "max_tokens": 3,
                "temperature": 0.8,
                "seed": 300,
                "stream": true
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let sse = String::from_utf8(bytes.to_vec()).unwrap();
        let events: Vec<&str> =
            sse.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        assert_eq!(events.last().copied(), Some("[DONE]"));

        let chunks: Vec<CompletionChunk> = events[..events.len() - 1]
            .iter()
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();
        assert!(chunks.iter().all(|c| c.usage.is_none()));

        let mut text_by_index: std::collections::HashMap<u32, String> =
            std::collections::HashMap::new();
        for chunk in &chunks {
            for choice in &chunk.choices {
                text_by_index.entry(choice.index).or_default().push_str(&choice.text);
            }
        }
        assert_eq!(text_by_index.get(&0).map(String::as_str), Some("alpha"));
        assert_eq!(text_by_index.get(&1).map(String::as_str), Some("beta"));
        assert_eq!(text_by_index.get(&2).map(String::as_str), Some("gamma"));
        assert_eq!(text_by_index.get(&3).map(String::as_str), Some("more"));

        let guard = exec_state.lock().unwrap();
        let seeds: Vec<Option<u64>> =
            guard.submissions.iter().map(|s| s.sampling_params.seed).collect();
        assert_eq!(seeds, vec![Some(300), Some(301), Some(302), Some(303)]);
    }

    #[tokio::test]
    async fn completions_streaming_client_disconnect_aborts_outstanding_requests() {
        use tokio_stream::StreamExt;

        let (state, exec_state) = test_state_with_scripts(vec![vec![3; 200], vec![4; 200]], None);
        exec_state.lock().unwrap().step_delay = Some(Duration::from_millis(10));
        let mut router = build_router(state);

        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello world",
                "n": 2,
                "max_tokens": 200,
                "temperature": 0.8,
                "stream": true
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);

        let mut stream = resp.into_body().into_data_stream();
        let first_frame = stream.next().await;
        assert!(first_frame.is_some());
        drop(stream);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let (submitted_count, all_aborted) = {
                let guard = exec_state.lock().unwrap();
                let all_aborted = guard.submissions.len() == 2
                    && guard.submissions.iter().all(|s| guard.aborted.contains(&s.request_id));
                (guard.submissions.len(), all_aborted)
            };
            if all_aborted {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for engine requests to abort (submitted={submitted_count})"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn rejects_invalid_multi_choice_combinations_with_http_400() {
        let mut router = build_router(placeholder_state());

        let invalid_chat_bodies = [
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 0
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "n": MAX_COMPLETION_CHOICES + 1
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "n": 2
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
                "n": 2
            }),
        ];
        for body in invalid_chat_bodies {
            let resp = post_json(&mut router, "/v1/chat/completions", body).await;
            assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        }

        let invalid_completion_bodies = [
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "n": 0
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "n": MAX_COMPLETION_CHOICES + 1
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "temperature": 0.0,
                "n": 2
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": [],
                "n": 1
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": ["first", "second"],
                "temperature": 0.8,
                "n": MAX_COMPLETION_CHOICES / 2 + 1
            }),
        ];
        for body in invalid_completion_bodies {
            let resp = post_json(&mut router, "/v1/completions", body).await;
            assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn speculative_ngram_propagates_to_http_chat_completions_and_anthropic_paths() {
        let expected = rllm_core::request::SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 4,
            min_ngram: 2,
            max_ngram: 5,
        };
        let (state, exec_state) = test_state_with_scripts_and_speculative(
            vec![vec![3, 0], vec![4, 0], vec![5, 0], vec![3, 0], vec![4, 0]],
            None,
            Some(expected.clone()),
        );
        let mut router = build_router(state);

        // 1. HTTP OpenAI chat non-stream
        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "temperature": 0.0,
                "max_tokens": 4
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        // 2. HTTP OpenAI chat stream
        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "temperature": 0.0,
                "max_tokens": 4,
                "stream": true
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        // 3. HTTP OpenAI text completions
        let resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello world",
                "temperature": 0.0,
                "max_tokens": 4
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        // 4. HTTP Anthropic messages non-stream
        let resp = post_json(
            &mut router,
            "/v1/messages",
            serde_json::json!({
                "model": "test-model",
                "max_tokens": 4,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "hello world"}]
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        // 5. HTTP Anthropic messages stream
        let resp = post_json(
            &mut router,
            "/v1/messages",
            serde_json::json!({
                "model": "test-model",
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": true,
                "messages": [{"role": "user", "content": "hello world"}]
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 5);
        for submission in &guard.submissions {
            assert_eq!(submission.sampling_params.speculative_decoding.as_ref(), Some(&expected));
            assert_eq!(submission.sampling_params.speculative_ngram_config(), Some(&expected));
        }
    }

    #[tokio::test]
    async fn speculative_ngram_safely_gates_stochastic_multi_choice_and_disabled_requests() {
        let configured = rllm_core::request::SpeculativeDecodingConfig::default();
        let (state, exec_state) = test_state_with_scripts_and_speculative(
            vec![vec![3, 0], vec![4, 0], vec![5, 0]],
            None,
            Some(configured.clone()),
        );
        let mut router = build_router(state);

        // Stochastic single-choice request gets config attached but gated off by speculative_ngram_config.
        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.8,
                "max_tokens": 4
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        // Multi-choice (n > 1) request safely uses normal decode.
        let resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.8,
                "n": 2,
                "max_tokens": 4
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        {
            let guard = exec_state.lock().unwrap();
            assert_eq!(guard.submissions.len(), 3);
            assert_eq!(guard.submissions[0].sampling_params.speculative_decoding, Some(configured));
            assert!(guard.submissions[0].sampling_params.speculative_ngram_config().is_none());
            assert!(guard.submissions[1].sampling_params.speculative_ngram_config().is_none());
            assert!(guard.submissions[2].sampling_params.speculative_ngram_config().is_none());
        }

        // When disabled on the runtime, greedy requests leave speculative_decoding as None.
        let (disabled_state, disabled_exec_state) =
            test_state_with_scripts_and_speculative(vec![vec![3, 0]], None, None);
        let mut disabled_router = build_router(disabled_state);
        let resp = post_json(
            &mut disabled_router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello",
                "temperature": 0.0,
                "max_tokens": 4
            }),
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        let disabled_guard = disabled_exec_state.lock().unwrap();
        assert_eq!(disabled_guard.submissions.len(), 1);
        assert!(disabled_guard.submissions[0].sampling_params.speculative_decoding.is_none());
        assert!(disabled_guard.submissions[0].sampling_params.speculative_ngram_config().is_none());
    }

    #[tokio::test]
    async fn speculative_ngram_propagates_to_grpc_chat_and_completion_paths() {
        use tokio_stream::StreamExt;

        use crate::grpc::pb::{self, inference_service_server::InferenceService};

        let expected = rllm_core::request::SpeculativeDecodingConfig {
            enabled: true,
            proposer: "ngram".to_string(),
            num_speculative_tokens: 5,
            min_ngram: 2,
            max_ngram: 6,
        };
        let (state, exec_state) = test_state_with_scripts_and_speculative(
            vec![vec![3, 0], vec![4, 0], vec![5, 0], vec![3, 0]],
            None,
            Some(expected.clone()),
        );
        let service = grpc::GrpcInferenceService::new(state);

        let chat_req = || pb::ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![pb::ChatMessage {
                role: "user".to_string(),
                content: Some("hello world".to_string()),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }],
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(4),
            stop: vec![],
            n: None,
            logprobs: None,
            top_logprobs: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: None,
            structured_outputs_json: None,
            response_format_json: None,
            chat_template_kwargs_json: None,
        };
        let cmpl_req = || pb::CompletionRequest {
            model: "test-model".to_string(),
            prompt: "hello world".to_string(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(4),
            stop: vec![],
            n: None,
            logprobs: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            structured_outputs_json: None,
            response_format_json: None,
        };

        // 1. gRPC chat non-stream
        service.chat_completion(tonic::Request::new(chat_req())).await.unwrap();

        // 2. gRPC chat stream
        let mut chat_stream = service
            .stream_chat_completion(tonic::Request::new(chat_req()))
            .await
            .unwrap()
            .into_inner();
        while let Some(chunk) = chat_stream.next().await {
            chunk.unwrap();
        }

        // 3. gRPC text completion non-stream
        service.completion(tonic::Request::new(cmpl_req())).await.unwrap();

        // 4. gRPC text completion stream
        let mut cmpl_stream =
            service.stream_completion(tonic::Request::new(cmpl_req())).await.unwrap().into_inner();
        while let Some(chunk) = cmpl_stream.next().await {
            chunk.unwrap();
        }

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 4);
        for submission in &guard.submissions {
            assert_eq!(submission.sampling_params.speculative_decoding.as_ref(), Some(&expected));
            assert_eq!(submission.sampling_params.speculative_ngram_config(), Some(&expected));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn anthropic_stream_times_out_and_aborts_stalled_request() {
        use tokio_stream::StreamExt;

        let (mut state, exec_state) = test_state_with_scripts(vec![vec![3, 0]], None);
        state.request_timeout_secs = 1;
        exec_state.lock().unwrap().step_delay = Some(Duration::from_secs(3));
        let mut router = build_router(state);
        let response = post_json(
            &mut router,
            "/v1/messages",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": true
            }),
        )
        .await;
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        let events = tokio::time::timeout(Duration::from_millis(1800), async {
            let mut events = String::new();
            while let Some(frame) = body.next().await {
                events.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
                if events.contains("event: error") {
                    break;
                }
            }
            events
        })
        .await
        .expect("stalled Anthropic stream did not time out");
        assert!(events.contains("event: error"), "{events}");
        assert!(events.contains("request timed out"), "{events}");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        loop {
            let aborted = {
                let guard = exec_state.lock().unwrap();
                guard.submissions.len() == 1
                    && guard.aborted.contains(&guard.submissions[0].request_id)
            };
            if aborted {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "Anthropic request was not aborted");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grpc_chat_stream_times_out_and_aborts_stalled_request() {
        use tokio_stream::StreamExt;

        use crate::grpc::pb::{self, inference_service_server::InferenceService};

        let (mut state, exec_state) = test_state_with_scripts(vec![vec![3, 0]], None);
        state.request_timeout_secs = 1;
        exec_state.lock().unwrap().step_delay = Some(Duration::from_secs(3));
        let service = grpc::GrpcInferenceService::new(state);
        let request = pb::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![pb::ChatMessage {
                role: "user".into(),
                content: Some("hello".into()),
                ..Default::default()
            }],
            max_tokens: Some(4),
            ..Default::default()
        };
        let mut stream = service
            .stream_chat_completion(tonic::Request::new(request))
            .await
            .unwrap()
            .into_inner();
        assert!(stream.next().await.unwrap().is_ok());
        let error = tokio::time::timeout(Duration::from_millis(1800), stream.next())
            .await
            .expect("stalled gRPC chat stream did not time out")
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        loop {
            let aborted = {
                let guard = exec_state.lock().unwrap();
                guard.submissions.len() == 1
                    && guard.aborted.contains(&guard.submissions[0].request_id)
            };
            if aborted {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "gRPC chat request was not aborted");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grpc_completion_stream_times_out_and_aborts_stalled_request() {
        use tokio_stream::StreamExt;

        use crate::grpc::pb::{self, inference_service_server::InferenceService};

        let (mut state, exec_state) = test_state_with_scripts(vec![vec![3, 0]], None);
        state.request_timeout_secs = 1;
        exec_state.lock().unwrap().step_delay = Some(Duration::from_secs(3));
        let service = grpc::GrpcInferenceService::new(state);
        let request = pb::CompletionRequest {
            model: "test-model".into(),
            prompt: "hello".into(),
            max_tokens: Some(4),
            ..Default::default()
        };
        let mut stream =
            service.stream_completion(tonic::Request::new(request)).await.unwrap().into_inner();
        let error = tokio::time::timeout(Duration::from_millis(1800), stream.next())
            .await
            .expect("stalled gRPC completion stream did not time out")
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        loop {
            let aborted = {
                let guard = exec_state.lock().unwrap();
                guard.submissions.len() == 1
                    && guard.aborted.contains(&guard.submissions[0].request_id)
            };
            if aborted {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "gRPC completion request was not aborted"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn grpc_generation_methods_reject_context_limit_before_executor() {
        use tokio_stream::StreamExt;

        use crate::grpc::pb::{self, inference_service_server::InferenceService};

        let (state, exec_state) = test_state_with_scripts(vec![], None);
        let service = grpc::GrpcInferenceService::new(state);
        let prompt = "hello ".repeat(256);
        let chat = || pb::ChatCompletionRequest {
            model: "test-model".into(),
            messages: vec![pb::ChatMessage {
                role: "user".into(),
                content: Some(prompt.clone()),
                ..Default::default()
            }],
            max_tokens: Some(4),
            ..Default::default()
        };
        let completion = || pb::CompletionRequest {
            model: "test-model".into(),
            prompt: prompt.clone(),
            max_tokens: Some(4),
            ..Default::default()
        };

        let chat_error = service.chat_completion(tonic::Request::new(chat())).await.unwrap_err();
        assert_eq!(chat_error.code(), tonic::Code::InvalidArgument);
        assert!(chat_error.message().contains("256"));
        let text_error = service.completion(tonic::Request::new(completion())).await.unwrap_err();
        assert_eq!(text_error.code(), tonic::Code::InvalidArgument);
        assert!(text_error.message().contains("256"));

        let mut chat_stream =
            service.stream_chat_completion(tonic::Request::new(chat())).await.unwrap().into_inner();
        let chat_stream_error = chat_stream.next().await.unwrap().unwrap_err();
        assert_eq!(chat_stream_error.code(), tonic::Code::InvalidArgument);
        assert!(chat_stream_error.message().contains("256"));

        let mut text_stream = service
            .stream_completion(tonic::Request::new(completion()))
            .await
            .unwrap()
            .into_inner();
        let text_stream_error = text_stream.next().await.unwrap().unwrap_err();
        assert_eq!(text_stream_error.code(), tonic::Code::InvalidArgument);
        assert!(text_stream_error.message().contains("256"));
        assert!(exec_state.lock().unwrap().submissions.is_empty());
    }

    #[tokio::test]
    async fn beam_search_http_chat_and_completions_cardinality_finish_and_speculative_gating() {
        let default_spec = rllm_core::request::SpeculativeDecodingConfig::default();
        // Request 1 (chat): "alpha" + EOS -> stop
        // Request 2 (completions): "beta gamma" (2 tokens, max_tokens=2) -> length
        let (state, exec_state) = test_state_with_scripts_and_speculative(
            vec![vec![3, 0], vec![4, 5]],
            None,
            Some(default_spec),
        );
        let mut router = build_router(state);

        let chat_resp = post_json(
            &mut router,
            "/v1/chat/completions",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "beam_width": 3,
                "length_penalty": 1.2,
                "early_stopping": true
            }),
        )
        .await;
        assert_eq!(chat_resp.status(), axum::http::StatusCode::OK);
        let chat_bytes = axum::body::to_bytes(chat_resp.into_body(), usize::MAX).await.unwrap();
        let chat: ChatCompletionResponse = serde_json::from_slice(&chat_bytes).unwrap();
        assert_eq!(chat.choices.len(), 1);
        assert_eq!(chat.choices[0].index, 0);
        assert_eq!(chat.choices[0].message.content.as_deref(), Some("alpha"));
        assert_eq!(chat.choices[0].finish_reason.as_deref(), Some("stop"));

        let cmpl_resp = post_json(
            &mut router,
            "/v1/completions",
            serde_json::json!({
                "model": "test-model",
                "prompt": "hello world",
                "max_tokens": 2,
                "temperature": 0.0,
                "beam_width": 2
            }),
        )
        .await;
        assert_eq!(cmpl_resp.status(), axum::http::StatusCode::OK);
        let cmpl_bytes = axum::body::to_bytes(cmpl_resp.into_body(), usize::MAX).await.unwrap();
        let cmpl: CompletionResponse = serde_json::from_slice(&cmpl_bytes).unwrap();
        assert_eq!(cmpl.choices.len(), 1);
        assert_eq!(cmpl.choices[0].index, 0);
        assert_eq!(cmpl.choices[0].text, "beta gamma");
        assert_eq!(cmpl.choices[0].finish_reason.as_deref(), Some("length"));

        let guard = exec_state.lock().unwrap();
        assert_eq!(guard.submissions.len(), 2);
        assert_eq!(
            guard.submissions[0].sampling_params.beam_search,
            Some(rllm_core::request::BeamSearchParams {
                beam_width: 3,
                length_penalty: 1.2,
                early_stopping: true,
            })
        );
        assert!(guard.submissions[0].sampling_params.speculative_decoding.is_none());
        assert_eq!(
            guard.submissions[1].sampling_params.beam_search,
            Some(rllm_core::request::BeamSearchParams {
                beam_width: 2,
                length_penalty: 1.0,
                early_stopping: false,
            })
        );
        assert!(guard.submissions[1].sampling_params.speculative_decoding.is_none());
    }

    #[tokio::test]
    async fn beam_search_http_rejects_unsupported_and_invalid_modes_with_400() {
        let mut router = build_router(placeholder_state());

        let invalid_chat_bodies = [
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 1
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 9
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 2,
                "n": 2
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 2,
                "stop": ["END"]
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 2,
                "response_format": {"type": "json_object"}
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 2,
                "stream": true
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "beam_width": 2,
                "max_tokens": 0
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "length_penalty": 1.5
            }),
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "early_stopping": true
            }),
        ];
        for body in invalid_chat_bodies {
            let resp = post_json(&mut router, "/v1/chat/completions", body).await;
            assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        }

        let invalid_completion_bodies = [
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "beam_width": 0
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "beam_width": 9
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "beam_width": 2,
                "n": 2
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "beam_width": 2,
                "stop": ["END"]
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "beam_width": 2,
                "stream": true
            }),
            serde_json::json!({
                "model": "test-model",
                "prompt": "hi",
                "length_penalty": 1.5
            }),
        ];
        for body in invalid_completion_bodies {
            let resp = post_json(&mut router, "/v1/completions", body).await;
            assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        }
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
    // The block pool keeps one block back as its null block.
    args.max_num_seqs.saturating_mul(blocks_per_seq).saturating_add(1)
}

/// Longest sequence the KV cache can hold. A longer one could never finish: it
/// would be preempted and recomputed until the request times out.
fn servable_model_len(max_model_len: usize, num_blocks: usize) -> usize {
    max_model_len.min(num_blocks.saturating_sub(1).saturating_mul(BLOCK_SIZE))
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
    if let Err(error) = validate_beam_search_request(
        req.beam_width,
        req.length_penalty,
        req.early_stopping,
        req.stream,
    ) {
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
    let include_stream_usage =
        req.stream_options.as_ref().is_some_and(|options| options.include_usage);
    let n = request_sampling_params.n;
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
            return placeholder_chat_stream_response(model, n, include_stream_usage, started);
        }
        return placeholder_chat_response(&state.model_name, n, started);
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
            tracing::error!(error = ?e, "failed to render chat template");
            return typed_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred while processing your request.",
                "internal_error",
                started,
            );
        }
    };
    let token_ids = match runtime.tokenizer.encode(prompt.clone(), false).await {
        Ok(ids) => ids,
        Err(e) => {
            tracing::error!(error = ?e, "failed to tokenize chat prompt");
            return typed_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred while processing your request.",
                "internal_error",
                started,
            );
        }
    };
    if let Err(error) = runtime.engine.validate_prompt_len(token_ids.len()) {
        return typed_error_response(
            axum::http::StatusCode::BAD_REQUEST,
            &error.to_string(),
            "invalid_request_error",
            started,
        );
    }
    let mut sampling_params = request_sampling_params;
    runtime.apply_default_speculative_decoding(&mut sampling_params);
    let response_tools =
        if matches!(req.tool_choice.as_ref(), Some(ToolChoice::Mode(ToolChoiceMode::None))) {
            None
        } else {
            req.tools.clone()
        };
    let response_tool_choice = req.tool_choice.clone();
    let reasoning_parser = state.reasoning_parser().cloned();
    let request_timeout = Duration::from_secs(state.request_timeout_secs);

    if is_stream {
        let prompt_tokens = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
        let mut abort_guard = AbortOnDrop::new(runtime.engine.clone(), n as usize);
        let mut choice_states = Vec::with_capacity(n as usize);
        let mut receivers = Vec::with_capacity(n as usize);

        for choice_index in 0..n {
            let choice_params = choice_sampling_params(&sampling_params, choice_index);
            let request_id = RequestId::new();
            let stops = choice_params.stop.clone();
            let inference_req = InferenceRequest {
                request_id,
                prompt: Some(prompt.clone()),
                token_ids: Some(token_ids.clone()),
                messages: None,
                sampling_params: choice_params,
                arrival_time: std::time::Instant::now(),
                priority: 0,
                stream: true,
                cache_salt: None,
                lora_adapter_id: runtime.adapter.clone(),
            };
            let receiver = match runtime.engine.add_request_stream(inference_req) {
                Ok(rx) => rx,
                Err(e) => {
                    tracing::error!(error = ?e, "failed to submit chat stream request");
                    return typed_error_response(
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        "An internal error occurred while processing your request.",
                        "internal_error",
                        started,
                    );
                }
            };
            abort_guard.push(request_id);
            receivers.push(receiver);
            choice_states.push(ChatChoiceStreamState {
                request_id,
                decoder: crate::server::StreamText::new(stops),
                tool_text: String::new(),
                arguments: crate::tool_parser::ArgumentStream::default(),
                reasoning_state: reasoning_parser.as_ref().map(|p| p.new_stream_state()),
                reasoning_text_so_far: String::new(),
                finished: false,
                completion_tokens: 0,
            });
        }

        let (merged_tx, mut merged_rx) = tokio::sync::mpsc::unbounded_channel::<(
            usize,
            Option<rllm_core::output::RequestOutput>,
        )>();
        let mut forwarders = tokio::task::JoinSet::new();
        for (choice_index, mut rx) in receivers.into_iter().enumerate() {
            let tx = merged_tx.clone();
            forwarders.spawn(async move {
                while let Some(output) = rx.recv().await {
                    if tx.send((choice_index, Some(output))).is_err() {
                        return;
                    }
                }
                let _ = tx.send((choice_index, None));
            });
        }
        drop(merged_tx);

        let sse_stream = async_stream::stream! {
            let _forwarders = forwarders;
            let mut abort_guard = abort_guard;
            let mut choice_states = choice_states;
            let id = generate_completion_id("chatcmpl");
            let created = now_timestamp();

            for choice_index in 0..n {
                let role_chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![ChunkChoice {
                        index: choice_index,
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
                yield Ok::<_, std::convert::Infallible>(
                    Event::default().data(serialize_sse(&role_chunk))
                );
            }

            let elapsed_start = std::time::Instant::now();
            let deadline = tokio::time::Instant::now() + request_timeout;
            let mut remaining = n as usize;

            while remaining > 0 {
                let next = tokio::time::timeout_at(deadline, merged_rx.recv()).await;
                let Some((choice_index, maybe_output)) = (match next {
                    Ok(item) => item,
                    Err(_) => {
                        abort_guard.abort_all_unfinished();
                        yield Ok(Event::default().data(r#"{"error":{"message":"request timed out"}}"#));
                        return;
                    }
                }) else {
                    break;
                };

                let choice_state = &mut choice_states[choice_index];
                if choice_state.finished {
                    continue;
                }
                let Some(output) = maybe_output else {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"stream closed unexpectedly"}}"#));
                    return;
                };

                choice_state.completion_tokens = output.usage.completion_tokens;
                let Ok(chunk_text) = choice_state.decoder.push(&runtime, &output).await else {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"decode failed"}}"#));
                    return;
                };
                if response_tools.is_some() {
                    choice_state.tool_text.push_str(&chunk_text);
                    if let Some(delta) = choice_state.arguments.update(
                        &choice_state.tool_text,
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
                            choices: vec![ChunkChoice {
                                index: choice_index as u32,
                                delta,
                                finish_reason: None,
                            }],
                            usage: None,
                            generation_time: None,
                        })));
                    }
                }

                let finished = output.finished || choice_state.decoder.matched.is_some();
                if finished {
                    if !output.finished {
                        let _ = runtime.engine.abort_request(choice_state.request_id);
                    }
                    abort_guard.mark_finished(choice_index);
                    choice_state.finished = true;
                    remaining -= 1;
                }
                let engine_finish_reason = choice_state
                    .decoder
                    .matched
                    .as_ref()
                    .map(|_| "stop".to_owned())
                    .or_else(|| {
                        output
                            .outputs
                            .first()
                            .and_then(|completion| completion.finish_reason)
                            .map(finish_reason_to_openai)
                    })
                    .or_else(|| finished.then(|| "stop".to_string()));

                if response_tools.is_some() {
                    if finished {
                        let buffered_tool_text = std::mem::take(&mut choice_state.tool_text);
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
                        let has_tool_calls =
                            choice_state.arguments.started() || parsed.tool_calls.is_some();
                        let delta = ChunkDelta {
                            role: None,
                            content: if choice_state.arguments.started()
                                && parsed.tool_calls.is_none()
                            {
                                None
                            } else {
                                parsed.content
                            },
                            reasoning_content,
                            tool_calls: parsed.tool_calls.as_deref().and_then(|calls| {
                                let mut deltas = tool_calls_to_deltas(calls);
                                let emitted = choice_state.arguments.emitted_call_count() as u32;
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
                            choices: vec![ChunkChoice {
                                index: choice_index as u32,
                                delta,
                                finish_reason,
                            }],
                            usage: None,
                            generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                        };
                        yield Ok(Event::default().data(serialize_sse(&content_chunk)));
                    }
                } else if !chunk_text.is_empty() || engine_finish_reason.is_some() {
                    let delta = match &mut choice_state.reasoning_state {
                        Some(state) if !chunk_text.is_empty() => {
                            choice_state.reasoning_text_so_far.push_str(&chunk_text);
                            let d = state.push(&chunk_text, &choice_state.reasoning_text_so_far);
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
                            usage: None,
                            choices: vec![ChunkChoice {
                                index: choice_index as u32,
                                delta,
                                finish_reason: engine_finish_reason,
                            }],
                            generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                        };
                        yield Ok(Event::default().data(serialize_sse(&content_chunk)));
                    }
                }
            }

            if include_stream_usage {
                let completion_tokens = choice_states
                    .iter()
                    .fold(0u32, |acc, s| acc.saturating_add(s.completion_tokens));
                let usage_chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![],
                    usage: Some(UsageInfo {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens.saturating_add(completion_tokens),
                    }),
                    generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                };
                yield Ok(Event::default().data(serialize_sse(&usage_chunk)));
            }

            yield Ok(Event::default().data("[DONE]"));
        };

        rllm_metrics::histogram!("rllm_http_request_duration_seconds")
            .record(started.elapsed().as_secs_f64());
        return axum::response::Sse::new(sse_stream)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response();
    }

    let result =
        submit_and_collect_n(runtime, Some(prompt), token_ids, sampling_params, request_timeout)
            .await;

    match result {
        Ok(multi) => {
            let choices = multi
                .completions
                .into_iter()
                .enumerate()
                .map(|(index, completion)| {
                    // Reasoning always precedes the answer/tool call in the
                    // model's output, so it is stripped out before tool-call
                    // parsing sees the text.
                    let (reasoning_content, tool_source) = match &reasoning_parser {
                        Some(p) => {
                            let parsed = p.parse(&completion.text);
                            (parsed.reasoning_content, parsed.content.unwrap_or_default())
                        }
                        None => (None, completion.text),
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
                    ChatChoice {
                        index: index as u32,
                        message: ChatResponseMessage {
                            role: "assistant".into(),
                            content: parsed.content,
                            reasoning_content,
                            tool_calls: parsed.tool_calls,
                        },
                        finish_reason: Some(finish_reason),
                    }
                })
                .collect();
            let response = ChatCompletionResponse {
                id: generate_completion_id("chatcmpl"),
                object: "chat.completion".to_string(),
                created: now_timestamp(),
                model,
                choices,
                usage: multi.usage,
                generation_time: Some(multi.generation_time),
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
    if let Err(error) = validate_beam_search_request(
        req.beam_width,
        req.length_penalty,
        req.early_stopping,
        req.stream,
    ) {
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

    let is_stream = req.stream.unwrap_or(false);
    let include_stream_usage =
        req.stream_options.as_ref().is_some_and(|options| options.include_usage);
    let n = request_sampling_params.n;
    let prompts = match extract_completion_prompts(&req.prompt) {
        Ok(prompts) => prompts,
        Err(error) => {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error,
                "invalid_request_error",
                started,
            );
        }
    };
    let total_choices = match total_completion_choices(prompts.len(), n) {
        Ok(total) => total,
        Err(error) => {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error,
                "invalid_request_error",
                started,
            );
        }
    };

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
            return placeholder_completion_stream_response(
                model,
                total_choices,
                include_stream_usage,
                started,
            );
        }
        return placeholder_completion_response(&state.model_name, total_choices, started);
    };

    let request_timeout = Duration::from_secs(state.request_timeout_secs);
    let tokenized = match tokenize_completion_prompts(&runtime, prompts).await {
        Ok(tokenized) => tokenized,
        Err(e) => {
            tracing::error!(error = ?e, "failed to tokenize completion prompt");
            return typed_error_response(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "An internal error occurred while processing your request.",
                "internal_error",
                started,
            );
        }
    };
    for (_, ids) in &tokenized {
        if let Err(error) = runtime.engine.validate_prompt_len(ids.len()) {
            return typed_error_response(
                axum::http::StatusCode::BAD_REQUEST,
                &error.to_string(),
                "invalid_request_error",
                started,
            );
        }
    }
    if is_stream {
        let mut sampling_params = request_sampling_params;
        runtime.apply_default_speculative_decoding(&mut sampling_params);
        let prompt_tokens = tokenized.iter().fold(0u32, |acc, (_, ids)| {
            acc.saturating_add(u32::try_from(ids.len()).unwrap_or(u32::MAX))
        });
        let mut abort_guard = AbortOnDrop::new(runtime.engine.clone(), total_choices as usize);
        let mut choice_states = Vec::with_capacity(total_choices as usize);
        let mut receivers = Vec::with_capacity(total_choices as usize);

        for (prompt_index, (prompt, token_ids)) in tokenized.into_iter().enumerate() {
            for sample_index in 0..n {
                let flat_index = prompt_index * (n as usize) + (sample_index as usize);
                let choice_params = choice_sampling_params(&sampling_params, flat_index as u32);
                let request_id = RequestId::new();
                let stops = choice_params.stop.clone();
                let inference_req = InferenceRequest {
                    request_id,
                    prompt: Some(prompt.clone()),
                    token_ids: Some(token_ids.clone()),
                    messages: None,
                    sampling_params: choice_params,
                    arrival_time: std::time::Instant::now(),
                    priority: 0,
                    stream: true,
                    cache_salt: None,
                    lora_adapter_id: runtime.adapter.clone(),
                };
                let receiver = match runtime.engine.add_request_stream(inference_req) {
                    Ok(rx) => rx,
                    Err(e) => {
                        tracing::error!(error = ?e, "failed to submit completion stream request");
                        return typed_error_response(
                            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                            "An internal error occurred while processing your request.",
                            "internal_error",
                            started,
                        );
                    }
                };
                abort_guard.push(request_id);
                receivers.push(receiver);
                choice_states.push(TextChoiceStreamState {
                    request_id,
                    decoder: StreamText::new(stops),
                    finished: false,
                    completion_tokens: 0,
                });
            }
        }

        let (merged_tx, mut merged_rx) = tokio::sync::mpsc::unbounded_channel::<(
            usize,
            Option<rllm_core::output::RequestOutput>,
        )>();
        let mut forwarders = tokio::task::JoinSet::new();
        for (choice_index, mut rx) in receivers.into_iter().enumerate() {
            let tx = merged_tx.clone();
            forwarders.spawn(async move {
                while let Some(output) = rx.recv().await {
                    if tx.send((choice_index, Some(output))).is_err() {
                        return;
                    }
                }
                let _ = tx.send((choice_index, None));
            });
        }
        drop(merged_tx);

        let sse_stream = async_stream::stream! {
            let _forwarders = forwarders;
            let mut abort_guard = abort_guard;
            let mut choice_states = choice_states;
            let id = generate_completion_id("cmpl");
            let created = now_timestamp();
            let elapsed_start = std::time::Instant::now();
            let deadline = tokio::time::Instant::now() + request_timeout;
            let mut remaining = total_choices as usize;

            while remaining > 0 {
                let next = tokio::time::timeout_at(deadline, merged_rx.recv()).await;
                let Some((choice_index, maybe_output)) = (match next {
                    Ok(item) => item,
                    Err(_) => {
                        abort_guard.abort_all_unfinished();
                        yield Ok::<_, std::convert::Infallible>(
                            Event::default().data(r#"{"error":{"message":"request timed out"}}"#)
                        );
                        return;
                    }
                }) else {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"stream closed unexpectedly"}}"#));
                    return;
                };

                let choice_state = &mut choice_states[choice_index];
                if choice_state.finished {
                    continue;
                }
                let Some(output) = maybe_output else {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"stream closed unexpectedly"}}"#));
                    return;
                };
                if output.outputs.iter().any(|c| c.finish_reason == Some(FinishReason::Error)) {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"inference executor failed"}}"#));
                    return;
                }

                choice_state.completion_tokens = output.usage.completion_tokens;
                let Ok(chunk_text) = choice_state.decoder.push(&runtime, &output).await else {
                    abort_guard.abort_all_unfinished();
                    yield Ok(Event::default().data(r#"{"error":{"message":"decode failed"}}"#));
                    return;
                };

                let finished = output.finished || choice_state.decoder.matched.is_some();
                if finished {
                    if !output.finished {
                        let _ = runtime.engine.abort_request(choice_state.request_id);
                    }
                    abort_guard.mark_finished(choice_index);
                    choice_state.finished = true;
                    remaining -= 1;
                }
                let finish_reason = if finished {
                    choice_state
                        .decoder
                        .matched
                        .as_ref()
                        .map(|_| "stop".to_owned())
                        .or_else(|| {
                            output
                                .outputs
                                .first()
                                .and_then(|completion| completion.finish_reason)
                                .map(finish_reason_to_openai)
                        })
                        .or_else(|| Some("stop".to_string()))
                } else {
                    None
                };

                if !chunk_text.is_empty() || finish_reason.is_some() {
                    let chunk = CompletionChunk {
                        id: id.clone(),
                        object: "text_completion".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![CompletionChoice {
                            index: choice_index as u32,
                            text: chunk_text,
                            finish_reason,
                        }],
                        usage: None,
                        generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                    };
                    yield Ok(Event::default().data(serialize_sse(&chunk)));
                }
            }

            if include_stream_usage {
                let completion_tokens = choice_states
                    .iter()
                    .fold(0u32, |acc, s| acc.saturating_add(s.completion_tokens));
                let usage_chunk = CompletionChunk {
                    id: id.clone(),
                    object: "text_completion".to_string(),
                    created,
                    model: model.clone(),
                    choices: vec![],
                    usage: Some(UsageInfo {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens.saturating_add(completion_tokens),
                    }),
                    generation_time: Some(elapsed_start.elapsed().as_secs_f64()),
                };
                yield Ok(Event::default().data(serialize_sse(&usage_chunk)));
            }

            yield Ok(Event::default().data("[DONE]"));
        };

        rllm_metrics::histogram!("rllm_http_request_duration_seconds")
            .record(started.elapsed().as_secs_f64());
        return axum::response::Sse::new(sse_stream)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response();
    }

    let prompts = tokenized.into_iter().map(|(prompt, ids)| (Some(prompt), ids)).collect();
    match submit_and_collect_prompts_n(runtime, prompts, request_sampling_params, request_timeout)
        .await
    {
        Ok(multi) => {
            let choices = multi
                .completions
                .into_iter()
                .enumerate()
                .map(|(index, completion)| CompletionChoice {
                    index: index as u32,
                    text: completion.text,
                    finish_reason: Some(completion.finish_reason),
                })
                .collect();
            let response = CompletionResponse {
                id: generate_completion_id("cmpl"),
                object: "text_completion".to_string(),
                created: now_timestamp(),
                model,
                choices,
                usage: multi.usage,
                generation_time: Some(multi.generation_time),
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
pub(crate) struct AbortOnDrop {
    engine: Arc<AsyncLLMEngine>,
    request_ids: Vec<RequestId>,
    finished: Vec<bool>,
}

impl AbortOnDrop {
    pub(crate) fn new(engine: Arc<AsyncLLMEngine>, capacity: usize) -> Self {
        Self {
            engine,
            request_ids: Vec::with_capacity(capacity),
            finished: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn push(&mut self, request_id: RequestId) {
        self.request_ids.push(request_id);
        self.finished.push(false);
    }

    pub(crate) fn mark_finished(&mut self, index: usize) {
        if let Some(done) = self.finished.get_mut(index) {
            *done = true;
        }
    }

    pub(crate) fn abort_all_unfinished(&mut self) {
        for (request_id, done) in self.request_ids.iter().zip(self.finished.iter_mut()) {
            if !*done {
                let _ = self.engine.abort_request(*request_id);
                *done = true;
            }
        }
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.abort_all_unfinished();
    }
}

struct ChatChoiceStreamState {
    request_id: RequestId,
    decoder: StreamText,
    tool_text: String,
    arguments: crate::tool_parser::ArgumentStream,
    reasoning_state: Option<Box<dyn crate::reasoning::ReasoningStreamState>>,
    reasoning_text_so_far: String,
    finished: bool,
    completion_tokens: u32,
}

struct TextChoiceStreamState {
    request_id: RequestId,
    decoder: StreamText,
    finished: bool,
    completion_tokens: u32,
}

fn extract_completion_prompts(prompt: &PromptInput) -> std::result::Result<Vec<String>, String> {
    match prompt {
        PromptInput::Single(text) => Ok(vec![text.clone()]),
        PromptInput::Multiple(items) => {
            if items.is_empty() {
                Err("prompt array must not be empty".to_string())
            } else {
                Ok(items.clone())
            }
        }
    }
}

fn total_completion_choices(prompt_count: usize, n: u32) -> std::result::Result<u32, String> {
    let prompt_count = u32::try_from(prompt_count)
        .map_err(|_| format!("total choices (prompts * n) must be <= {MAX_COMPLETION_CHOICES}"))?;
    let total = prompt_count.checked_mul(n).ok_or_else(|| {
        format!("total choices (prompts * n) must be <= {MAX_COMPLETION_CHOICES}")
    })?;
    if total > MAX_COMPLETION_CHOICES {
        return Err(format!("total choices (prompts * n) must be <= {MAX_COMPLETION_CHOICES}"));
    }
    Ok(total)
}

async fn tokenize_completion_prompts(
    runtime: &ModelRuntime,
    prompts: Vec<String>,
) -> Result<Vec<(String, Vec<u32>)>> {
    let mut tokenized = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let token_ids = runtime
            .tokenizer
            .encode(prompt.clone(), true)
            .await
            .context("tokenizing completion prompt")?;
        tokenized.push((prompt, token_ids));
    }
    Ok(tokenized)
}

fn choice_sampling_params(
    base: &rllm_core::request::SamplingParams,
    choice_index: u32,
) -> rllm_core::request::SamplingParams {
    let mut params = base.clone();
    params.n = 1;
    params.seed = base.seed.map(|seed| seed.wrapping_add(u64::from(choice_index)));
    params
}

pub(crate) struct EngineCompletion {
    pub(crate) matched_stop: Option<String>,
    pub(crate) text: String,
    pub(crate) usage: UsageInfo,
    pub(crate) finish_reason: String,
    pub(crate) generation_time: f64,
}

pub(crate) struct MultiEngineCompletion {
    pub(crate) completions: Vec<EngineCompletion>,
    pub(crate) usage: UsageInfo,
    pub(crate) generation_time: f64,
}

pub(crate) async fn run_text_completion(
    runtime: ModelRuntime,
    req: CompletionRequest,
    timeout: Duration,
) -> Result<EngineCompletion> {
    let n = req.n.unwrap_or(1);
    anyhow::ensure!(n == 1, "run_text_completion only supports n = 1 (got {n})");
    let mut multi = run_text_completion_n(runtime, req, timeout).await?;
    anyhow::ensure!(
        multi.completions.len() == 1,
        "expected single completion, got {}",
        multi.completions.len()
    );
    Ok(multi.completions.remove(0))
}

pub(crate) async fn run_text_completion_n(
    runtime: ModelRuntime,
    req: CompletionRequest,
    timeout: Duration,
) -> Result<MultiEngineCompletion> {
    let prompts = extract_completion_prompts(&req.prompt).map_err(anyhow::Error::msg)?;
    let sampling_params = completion_request_to_sampling_params(&req);
    validate_request_sampling_params(&sampling_params).map_err(anyhow::Error::msg)?;
    let _ =
        total_completion_choices(prompts.len(), sampling_params.n).map_err(anyhow::Error::msg)?;

    let tokenized = tokenize_completion_prompts(&runtime, prompts)
        .await?
        .into_iter()
        .map(|(prompt, token_ids)| (Some(prompt), token_ids))
        .collect();

    submit_and_collect_prompts_n(runtime, tokenized, sampling_params, timeout).await
}

pub(crate) async fn submit_and_collect_n(
    runtime: ModelRuntime,
    prompt: Option<String>,
    token_ids: Vec<u32>,
    sampling_params: rllm_core::request::SamplingParams,
    timeout: Duration,
) -> Result<MultiEngineCompletion> {
    submit_and_collect_prompts_n(runtime, vec![(prompt, token_ids)], sampling_params, timeout).await
}

pub(crate) async fn submit_and_collect_prompts_n(
    runtime: ModelRuntime,
    prompts: Vec<(Option<String>, Vec<u32>)>,
    mut sampling_params: rllm_core::request::SamplingParams,
    timeout: Duration,
) -> Result<MultiEngineCompletion> {
    let start_time = std::time::Instant::now();
    runtime.apply_default_speculative_decoding(&mut sampling_params);
    let n = sampling_params.n;
    let total_choices = prompts.len().checked_mul(n as usize).context("total choices overflow")?;
    let prompt_tokens = prompts.iter().fold(0u32, |acc, (_, ids)| {
        acc.saturating_add(u32::try_from(ids.len()).unwrap_or(u32::MAX))
    });
    let mut abort_guard = AbortOnDrop::new(runtime.engine.clone(), total_choices);
    let mut join_set = tokio::task::JoinSet::new();

    for (prompt_index, (prompt, token_ids)) in prompts.into_iter().enumerate() {
        let single_prompt_tokens = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
        for sample_index in 0..n {
            let flat_index = prompt_index * (n as usize) + (sample_index as usize);
            let request_id = RequestId::new();
            let choice_params = choice_sampling_params(&sampling_params, flat_index as u32);
            let stops = choice_params.stop.clone();
            let max_tokens = choice_params.max_tokens.unwrap_or(16);
            tracing::info!(
                request_id = ?request_id,
                choice_index = flat_index,
                n,
                prompt_tokens = token_ids.len(),
                max_tokens,
                "submitting request to inference engine"
            );
            let receiver = runtime.engine.add_request_stream(InferenceRequest {
                request_id,
                prompt: prompt.clone(),
                token_ids: Some(token_ids.clone()),
                messages: None,
                sampling_params: choice_params,
                arrival_time: std::time::Instant::now(),
                priority: 0,
                stream: false,
                cache_salt: None,
                lora_adapter_id: runtime.adapter.clone(),
            })?;
            abort_guard.push(request_id);

            let rt = runtime.clone();
            join_set.spawn(async move {
                let completion = collect_single_request(
                    rt,
                    request_id,
                    receiver,
                    stops,
                    single_prompt_tokens,
                    start_time,
                )
                .await?;
                Ok::<(usize, EngineCompletion), anyhow::Error>((flat_index, completion))
            });
        }
    }

    let mut ordered: Vec<Option<EngineCompletion>> = (0..total_choices).map(|_| None).collect();
    let collect = async {
        while let Some(joined) = join_set.join_next().await {
            let (flat_index, completion) = joined.context("choice collection task failed")??;
            abort_guard.mark_finished(flat_index);
            ordered[flat_index] = Some(completion);
        }
        Ok::<(), anyhow::Error>(())
    };
    tokio::time::timeout(timeout, collect)
        .await
        .context("request timed out waiting for model output")??;

    let completions: Vec<EngineCompletion> = ordered
        .into_iter()
        .map(|slot| slot.context("missing completion for choice"))
        .collect::<Result<Vec<_>>>()?;

    let completion_tokens =
        completions.iter().fold(0u32, |acc, c| acc.saturating_add(c.usage.completion_tokens));
    let usage = UsageInfo {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
    };

    Ok(MultiEngineCompletion {
        completions,
        usage,
        generation_time: start_time.elapsed().as_secs_f64(),
    })
}

pub(crate) async fn submit_and_collect(
    runtime: ModelRuntime,
    prompt: Option<String>,
    token_ids: Vec<u32>,
    mut sampling_params: rllm_core::request::SamplingParams,
    timeout: Duration,
) -> Result<EngineCompletion> {
    let start_time = std::time::Instant::now();
    runtime.apply_default_speculative_decoding(&mut sampling_params);
    let request_id = RequestId::new();
    let prompt_tokens = u32::try_from(token_ids.len()).unwrap_or(u32::MAX);
    let max_tokens = sampling_params.max_tokens.unwrap_or(16);
    tracing::info!(
        request_id = ?request_id,
        prompt_tokens = token_ids.len(),
        max_tokens,
        "submitting request to inference engine"
    );

    let stops = sampling_params.stop.clone();
    let mut abort_guard = AbortOnDrop::new(runtime.engine.clone(), 1);
    let receiver = runtime.engine.add_request_stream(InferenceRequest {
        request_id,
        prompt,
        token_ids: Some(token_ids),
        messages: None,
        sampling_params,
        arrival_time: std::time::Instant::now(),
        priority: 0,
        stream: false,
        cache_salt: None,
        lora_adapter_id: runtime.adapter.clone(),
    })?;
    abort_guard.push(request_id);

    let completion = tokio::time::timeout(
        timeout,
        collect_single_request(runtime, request_id, receiver, stops, prompt_tokens, start_time),
    )
    .await
    .context("request timed out waiting for model output")??;
    abort_guard.mark_finished(0);
    Ok(completion)
}

async fn collect_single_request(
    runtime: ModelRuntime,
    request_id: RequestId,
    mut receiver: tokio::sync::mpsc::UnboundedReceiver<rllm_core::output::RequestOutput>,
    stops: Vec<String>,
    prompt_tokens: u32,
    start_time: std::time::Instant,
) -> Result<EngineCompletion> {
    let mut matched_stop = None;
    let mut generated_ids = Vec::new();
    let mut finish_reason = "length".to_string();
    let mut done = false;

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
                done = true;
                break;
            }
        }
        if output.finished {
            done = true;
            break;
        }
    }
    if !done {
        anyhow::bail!("Engine closed output stream before finishing request");
    }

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
    let completion_tokens = u32::try_from(generated_ids.len()).unwrap_or(u32::MAX);
    Ok(EngineCompletion {
        matched_stop,
        text,
        usage: UsageInfo {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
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
    n: u32,
    include_usage: bool,
    started: std::time::Instant,
) -> axum::response::Response {
    let sse_stream = async_stream::stream! {
        let id = generate_completion_id("chatcmpl");
        let created = now_timestamp();
        for index in 0..n {
            let done_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![ChunkChoice {
                    index,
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
        }
        if include_usage {
            let usage_chunk = ChatCompletionChunk {
                id,
                object: "chat.completion.chunk".to_string(),
                created,
                model,
                choices: vec![],
                usage: Some(UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }),
                generation_time: Some(started.elapsed().as_secs_f64()),
            };
            yield Ok(Event::default().data(serialize_sse(&usage_chunk)));
        }
        yield Ok(Event::default().data("[DONE]"));
    };

    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    axum::response::Sse::new(sse_stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

fn placeholder_chat_response(
    model: &str,
    n: u32,
    started: std::time::Instant,
) -> axum::response::Response {
    let response = ChatCompletionResponse {
        id: generate_completion_id("chatcmpl"),
        object: "chat.completion".to_string(),
        created: now_timestamp(),
        model: model.to_string(),
        choices: (0..n)
            .map(|index| ChatChoice {
                index,
                message: ChatResponseMessage {
                    role: "assistant".into(),
                    content: Some(String::new()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some("stop".into()),
            })
            .collect(),
        usage: UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        generation_time: Some(started.elapsed().as_secs_f64()),
    };
    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    Json(response).into_response()
}

fn placeholder_completion_stream_response(
    model: String,
    n: u32,
    include_usage: bool,
    started: std::time::Instant,
) -> axum::response::Response {
    let sse_stream = async_stream::stream! {
        let id = generate_completion_id("cmpl");
        let created = now_timestamp();
        for index in 0..n {
            let done_chunk = CompletionChunk {
                id: id.clone(),
                object: "text_completion".to_string(),
                created,
                model: model.clone(),
                choices: vec![CompletionChoice {
                    index,
                    text: String::new(),
                    finish_reason: Some("stop".into()),
                }],
                usage: None,
                generation_time: Some(started.elapsed().as_secs_f64()),
            };
            yield Ok::<_, std::convert::Infallible>(
                Event::default().data(serialize_sse(&done_chunk))
            );
        }
        if include_usage {
            let usage_chunk = CompletionChunk {
                id,
                object: "text_completion".to_string(),
                created,
                model,
                choices: vec![],
                usage: Some(UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }),
                generation_time: Some(started.elapsed().as_secs_f64()),
            };
            yield Ok(Event::default().data(serialize_sse(&usage_chunk)));
        }
        yield Ok(Event::default().data("[DONE]"));
    };

    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    axum::response::Sse::new(sse_stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

fn placeholder_completion_response(
    model: &str,
    n: u32,
    started: std::time::Instant,
) -> axum::response::Response {
    let response = CompletionResponse {
        id: generate_completion_id("cmpl"),
        object: "text_completion".to_string(),
        created: now_timestamp(),
        model: model.to_string(),
        choices: (0..n)
            .map(|index| CompletionChoice {
                index,
                text: String::new(),
                finish_reason: Some("stop".into()),
            })
            .collect(),
        usage: UsageInfo { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        generation_time: Some(started.elapsed().as_secs_f64()),
    };
    rllm_metrics::histogram!("rllm_http_request_duration_seconds")
        .record(started.elapsed().as_secs_f64());
    Json(response).into_response()
}
