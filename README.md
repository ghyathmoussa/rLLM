<p align="center">
  <img src="docs/images/logo.png" height="80" alt="rLLM Logo">
</p>

<p align="center">
  <strong>A modern, fast, and lightweight Large Language Model (LLM) inference engine built in Rust.</strong>
</p>

<p align="center">
  <a href="https://github.com/ghyathmoussa/rLLM/actions"><img src="https://img.shields.io/github/actions/workflow/status/ghyathmoussa/rLLM/ci-main.yml?style=flat-square" alt="CI"></a>
  <a href="https://crates.io/crates/rllm"><img src="https://img.shields.io/crates/v/rllm?style=flat-square" alt="crates.io"></a>
  <a href="https://github.com/ghyathmoussa/rLLM/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="License"></a>
  <a href="https://rust-lang.github.io/rustup/"><img src="https://img.shields.io/badge/MSRV-1.85-orange?style=flat-square" alt="MSRV"></a>
  <a href="https://github.com/sponsors/ghyathmoussa"><img src="https://img.shields.io/badge/sponsor-%E2%9D%A4-ea4aaa?style=flat-square" alt="Sponsor"></a>
</p>

---

## Overview

rLLM is an LLM inference engine built in Rust. It leverages Rust's memory safety guarantees, zero-cost abstractions, and freedom from the Python GIL to deliver predictable performance and a single-binary deployment.

What rLLM provides:
- OpenAI-compatible HTTP API (drop-in replacement for OpenAI clients)
- Anthropic-compatible Messages API (drop-in replacement for Anthropic clients)
- Optional gRPC inference API on a separate port
- PagedAttention for efficient KV cache management
- Continuous batching for high throughput
- Prefix caching for shared prompt prefixes
- Token streaming via Server-Sent Events and gRPC server streaming
- CUDA-accelerated inference via Candle framework
- Prometheus metrics for monitoring
- Full sampling options (top-k, top-p, min-p, temperature, penalties)
- Llama-family, Qwen2/Qwen2.5/Qwen3 (dense + MoE), and DeepSeek model support
- GGUF Quantization support for single-file model loading and CPU/GPU execution, including native DeepSeek MLA/MoE files
- Linear and YaRN RoPE scaling for Qwen checkpoints (`rope_scaling` in `config.json` or GGUF metadata)
- AWQ & GPTQ 4-bit weight quantization support (optimized GPU CUDA kernels & CPU fallback)

---

## Key Features

- **OpenAI-compatible API** – Drop-in replacement for existing OpenAI client code
- **Structured outputs** – JSON Schema, XSD-constrained XML, regex, choice, and Lark/EBNF grammars via pluggable XGrammar and Guidance (llguidance) backends ([guide](docs/structured-outputs.md))
- **Quantization** – Strict GPTQ/AWQ/FP8/INT8/MXFP/NVFP/GGUF dispatch with explicit layout rejection and runtime quantization metadata ([guide](docs/quantization.md))
- **LoRA adapters** – Select a configured PEFT adapter by model name ([guide](docs/multi-lora.md)).
- **Reasoning outputs** – Splits `<think>`-style and plain-text thinking sections into a separate `reasoning_content` field ([guide](docs/reasoning-outputs.md))
- **Tool calling** – Per-model-family parsers (hermes, mistral, llama3_json, pythonic, qwen3_coder, deepseek_v3), `tool_choice` enforcement via structured outputs, multi-part message content, and the `developer` role ([guide](docs/tool-calling.md))
- **Anthropic Messages API** – `/v1/messages` and `/v1/messages/count_tokens`, sharing the same chat-template/structured-outputs/tool-parser/reasoning-parser backend as the OpenAI-compatible API ([guide](docs/anthropic-api.md))
- **gRPC API** – Optional tonic/protobuf inference service for low-overhead service-to-service calls
- **PagedAttention** – Efficient memory management for KV cache, enabling larger batch sizes
- **Continuous batching** – Dynamically add/remove requests between iterations
- **Prefix caching** – Automatic caching and reuse of common prompt prefixes
- **Streaming** – Token-by-token streaming via Server-Sent Events (SSE) and gRPC server streams
- **CUDA acceleration** – GPU-accelerated inference via the Candle ML framework
- **Prometheus metrics** – Built-in monitoring: TTFT, TPOT, request rate, token throughput
- **OpenTelemetry tracing** – Optional OTLP/gRPC span export with graceful flush and shutdown
- **Rich sampling** – Temperature, top-k, top-p, min-p, frequency/presence penalties, logit bias
- **Beam search** – Deterministic multi-hypothesis decoding over the HTTP API, with length penalty and early stopping
- **Speculative decoding** – Opt-in N-gram drafts with greedy verification
- **Multiple choices** – `n > 1` and prompt lists, with indexed streaming
- **Llama, Qwen & DeepSeek support** – Llama-family architectures, text-only Qwen2/Qwen2.5/Qwen3 dense and MoE decoders, and native DeepSeek V2/V3/R1 with MLA + MoE
- **GGUF support** – Direct single-file loading of pre-quantized GGUF models on CPU and GPU
- **AWQ & GPTQ support** – Classic 4-bit packed inference via optimized CUDA kernels and CPU reference dequantization; GPTQ v2, AWQ GEMV/Marlin, and zero-point-free AWQ layouts are rejected ([guide](docs/quantization.md))

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ghyathmoussa/rLLM.git
cd rLLM

# Option A: Serve on CPU
cargo run --release -- serve meta-llama/Llama-3.2-1B-Instruct

# Option B: Serve on GPU (CUDA accelerated)
cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct --dtype bf16

# Option C: Serve on GPU with INT8 weight quantization
CUDA_HOME=/usr CUDA_ARCH=8.9 CUDA_COMPUTE_CAP=89 \
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct \
  --quantization int8 \
  --quant-bits 8 \
  --gpu-memory-utilization 0.55 \
  --max-model-len 4096 \
  --max-num-seqs 1

# Option D: Serve a pre-quantized GGUF model directly (CPU or GPU)
cargo run --release --features cuda -- serve /path/to/llama-3.2-1b.gguf

# Option E: Serve a pre-quantized AWQ model from Hugging Face on GPU
cargo run --release --features cuda -- serve TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ --gpu-memory-utilization 0.3

# Option F: Serve REST and gRPC at the same time on different ports
cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --enable-grpc \
  --grpc-host 127.0.0.1 \
  --grpc-port 50051 \
  --dtype bf16

# In another terminal, send a REST request
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ",
    "messages":[{"role":"user","content":"Say hello"}],
    "max_tokens":16,
    "temperature":0
  }'

# In another terminal, send a gRPC request using the generated tonic client example
cargo run --release --features cuda -p rllm-server --example grpc_client -- \
  --addr http://127.0.0.1:50051 \
  --concurrency 4 \
  --prompt 'Say hello from gRPC'
```

---

## Requirements

- **Rust** 1.85 or newer
- **NVIDIA GPU** with compute capability 7.5+ (Turing or newer; e.g. RTX 20xx,
  Titan RTX, A100, H100). Volta `sm_70` is no longer targeted, as CUDA 13 drops it.
- **CUDA** 12.x toolkit (`nvcc` on `PATH`). **CUDA 13.x is not yet supported** —
  the pinned `cudarc`/`candle` versions only ship bindings up to CUDA 13.2, and a
  13.3 toolkit makes the build fail with `Unsupported cuda toolkit version: 13.3`.
  Install CUDA 12.x (e.g. 12.8) and point `CUDA_HOME`/`PATH` at it; your GPU driver
  can stay newer (drivers are backward compatible).
- **Linux** (Ubuntu 22.04+, RHEL/AlmaLinux/Rocky 8+, CentOS 7+) for CUDA inference.
- **macOS 13+** for CPU inference. Apple GPU / Metal acceleration is not implemented yet.

> **Building CUDA kernels for a specific GPU:** by default kernels are compiled for
> `sm_75`–`sm_90`. To build only for your card (faster compile) set `CUDA_ARCH`,
> e.g. `export CUDA_ARCH=7.5` for a Titan RTX before `cargo build --features cuda`.

> **Pre-built release binaries** are statically linked (`x86_64-unknown-linux-musl`)
> and **CPU-only** — they run on any Linux without a glibc dependency, but do not use
> the GPU. For GPU inference, build from source with `--features cuda`.

---

## Installation

> 📦 For portable static (musl) release builds, AlmaLinux/RHEL build steps, and the CUDA
> GPU build, see the [Building guide](docs/building.md). To verify a CUDA build on a GPU host,
> run [`scripts/verify_cuda_build.sh`](scripts/verify_cuda_build.sh).

### Cargo Installation (From Source)

You can compile and install the CLI tool directly to your system path:

* **For CPU execution:**
  ```bash
  cargo install --path .
  ```

  This is the native macOS path. Build without `--features cuda`; rLLM uses Candle's
  CPU backend and serves the OpenAI-compatible API normally.

* **For GPU execution (with CUDA acceleration):**
  ```bash
  cargo install --path . --features cuda
  ```

### Docker Installation

We provide multi-stage, optimized Docker builds for CPU-only and GPU-accelerated environments:

* **For CPU-only deployment:**
  ```bash
  # Build the container
  docker build -t rllm:latest .

  # Run the container
  docker run -d -p 8000:8000 --name rllm rllm:latest serve meta-llama/Llama-3.2-1B-Instruct
  ```

* **For GPU/CUDA deployment:**
  ```bash
  # Build the CUDA container (defaults to CUDA_COMPUTE_CAP=89, RTX 40/Ada)
  docker build -f Dockerfile.cuda -t rllm:cuda .
  # ...or match another GPU, e.g. 80 for A100
  docker build -f Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=80 -t rllm:cuda .

  # Run the container with GPU access (requires NVIDIA Container Toolkit)
  docker run --gpus all -d -p 8000:8000 --name rllm-cuda rllm:cuda serve meta-llama/Llama-3.2-1B-Instruct
  ```

### Local model

* **For CPU:**
  ```bash
  cargo run --release -- serve /path/to/model-directory
  ```

* **For GPU:**
  ```bash
  cargo run --release --features cuda -- serve /path/to/model-directory --dtype bf16
  ```

### Hugging Face models

* **For CPU:**
  ```bash
  # Public models
  cargo run --release -- serve meta-llama/Llama-3.2-1B-Instruct

  # Gated/private models (set HF_TOKEN)
  export HF_TOKEN=hf_xxxxxxxxxxxx
  cargo run --release -- serve meta-llama/Llama-3.2-1B-Instruct
  ```

* **For GPU:**
  ```bash
  # Public models
  cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct --dtype bf16

  # Public models with INT8 weight quantization
  CUDA_HOME=/usr CUDA_ARCH=8.9 CUDA_COMPUTE_CAP=89 \
  LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
  cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct \
    --quantization int8 \
    --quant-bits 8 \
    --gpu-memory-utilization 0.55 \
    --max-model-len 4096 \
    --max-num-seqs 1

  # Gated/private models (set HF_TOKEN)
  export HF_TOKEN=hf_xxxxxxxxxxxx
  cargo run --release --features cuda -- serve meta-llama/Llama-3.2-1B-Instruct --dtype bf16
  ```

---

## Configuration

| Argument | Default | Description |
|----------|---------|-------------|
| `model` | (required) | Hugging Face model ID or local path |
| `--host` | `0.0.0.0` | Host to bind to |
| `--port` | `8000` | HTTP REST port to bind to |
| `--enable-grpc` | `false` | Enable the gRPC inference API alongside REST |
| `--grpc-host` | (same as `--host`) | gRPC host to bind to |
| `--grpc-port` | `50051` | gRPC port to bind to |
| `--dtype` | `auto` | Data type (`auto`, `fp16`, `bf16`, `fp32`) |
| `--quantization` | `auto` | Quantization format (`auto`, `none`, `fp8` E4M3, `gptq`, `awq`, `mxfp8`, `mxfp4`, `nvfp4`, `int8`, `gguf`, `compressed-tensors`; INT4, ModelOpt/TorchAO, and activation-quantized layouts are rejected) |
| `--quant-bits` | (none) | Quantization bit width, such as `8` for INT8 |
| `--quant-group-size` | (none) | Quantization group size for formats that use grouped weights |
| `--max-model-len` | (auto) | Maximum model context length; lowered with a warning if the KV cache cannot hold one full sequence |
| `--max-num-seqs` | `256` | Maximum concurrent sequences |
| `--max-num-batched-tokens` | `4096` | Maximum batched tokens per step |
| `--gpu-memory-utilization` | `0.9` | GPU memory target (0.01-1.0) |
| `--enable-prefix-caching` | `false` | Enable prefix caching |
| `--enable-speculative-ngram` | `false` | Enable N-gram speculative decoding for eligible greedy requests |
| `--num-speculative-tokens` | `3` | Draft tokens proposed per step |
| `--speculative-ngram-min` | `2` | Minimum N-gram length |
| `--speculative-ngram-max` | `4` | Maximum N-gram length |
| `--api-key` | (none) | API key for authenticated endpoints (env: `RLLM_API_KEY`) |
| `--cors-allowed-origins` | `*` | CORS allowed origins (comma-separated) |
| `--enable-debug-endpoints` | `false` | Enable `/debug/model` endpoint |
| `--max-input-messages` | `256` | Maximum messages in chat requests |
| `--max-input-chars` | `1000000` | Maximum characters in request body |
| `--max-concurrent-requests` | `64` | Maximum concurrent inference requests |
| `--request-timeout-secs` | `120` | Request timeout in seconds |
| `--log-level` | `info` | Log level (`trace`, `debug`, `info`, `warn`, `error`) |

---

## API Reference

### REST endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/v1/models` | List available models |
| `POST` | `/v1/chat/completions` | Chat completions |
| `POST` | `/v1/completions` | Text completions |

### Beam search

Set `beam_width` (2–8) on `/v1/chat/completions` or `/v1/completions`, with optional `length_penalty` (default `1.0`) and `early_stopping` (default `false`). The best result is returned:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct", "prompt": "Once upon a time", "max_tokens": 32, "beam_width": 4}'
```

Beam search can't be combined with streaming, `n > 1`, `stop` strings, logprobs, or structured outputs. It recomputes the full context for every beam at every step, and a whole search runs in one engine step, so it is slow and delays other requests.

### gRPC service

Enable gRPC with `--enable-grpc`. REST and gRPC share the same loaded model and engine, but listen on separate ports.

| RPC | Description |
|-----|-------------|
| `Health` | Health check |
| `ListModels` | List available models |
| `ChatCompletion` | Unary chat completion |
| `StreamChatCompletion` | Streaming chat completion |
| `Completion` | Unary text completion |
| `StreamCompletion` | Streaming text completion |

The protobuf definition lives at `crates/rllm-server/proto/rllm/v1/inference.proto`. If `--api-key` or `RLLM_API_KEY` is set, gRPC accepts either `authorization: Bearer <key>` or `x-api-key: <key>` metadata.

### REST streaming example

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"meta-llama/Llama-3.1-8B-Instruct",
    "messages":[{"role":"user","content":"Count to 5"}],
    "stream": true,
    "max_tokens": 32
  }'
```

### gRPC completion example

```bash
cargo run --release --features cuda -p rllm-server --example grpc_client -- \
  --addr http://127.0.0.1:50051 \
  --concurrency 4 \
  --prompt 'Count to 5'
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        rLLM                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐│
│  │ rllm-    │  │ rllm-    │  │ rllm-    │  │ rllm-   ││
│  │ server   │  │ engine   │  │ executor │  │ worker  ││
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬────┘│
│       │              │              │              │    │
│  ┌────┴─────┐  ┌────┴─────┐  ┌────┴─────┐  ┌────┴────┐│
│  │ rllm-    │  │ rllm-    │  │ rllm-    │  │ rllm-   ││
│  │ core     │  │ scheduler│  │ cache    │  │ sampling││
│  └──────────┘  └──────────┘  └──────────┘  └─────────┘│
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ rllm-    │  │ rllm-    │  │ rllm-    │              │
│  │ tokenizer│  │ tensor   │  │ kernels  │              │
│  └──────────┘  └──────────┘  └──────────┘              │
└─────────────────────────────────────────────────────────┘
```

| Crate | Description |
|-------|-------------|
| `rllm-server` | Axum HTTP server with OpenAI-compatible API |
| `rllm-engine` | Async inference engine with background task loop |
| `rllm-executor` | Orchestrates model execution and sampling |
| `rllm-worker` | Model runner: tensor construction, KV cache ops |
| `rllm-core` | Core types: config, requests, outputs, IDs |
| `rllm-scheduler` | Scheduler: FCFS with continuous batching |
| `rllm-cache` | Prefix-aware KV cache manager |
| `rllm-sampling` | Token sampling and beam search: top-k, top-p, penalties, logprobs |
| `rllm-tokenizer` | Async tokenizer pool (HuggingFace tokenizers) |
| `rllm-tensor` | Tensor types and pinned buffer utilities |
| `rllm-kernels` | CUDA kernels: PagedAttention, cache ops |
| `rllm-metrics` | Prometheus metrics and optional OpenTelemetry trace export |
| `rllm-model` | Model config loading, weight loading from disk/HF |
| `rllm-bench` | Benchmarking tools and serve client |

---

## Supported Models

| Model                   | Architecture            | Status            |
|-------------------------|-------------------------|-------------------|
| Llama 2 7B/13B/70B      | `LlamaForCausalLM`      | ✅ Supported      |
| Llama 3 8B/70B           | `LlamaForCausalLM`      | ✅ Supported      |
| Llama 3.1 8B/70B/405B   | `LlamaForCausalLM`      | ✅ Supported      |
| Mistral 7B               | `LlamaForCausalLM`      | ✅ Supported      |
| CodeLlama 7B/13B/34B     | `LlamaForCausalLM`      | ✅ Supported      |
| DeepSeek-LLM / DeepSeek-Coder (dense) | `DeepseekForCausalLM` (Llama path) | ✅ Supported      |
| DeepSeek-V2 (MLA + MoE) | `DeepseekV2ForCausalLM` | ✅ Supported      |
| DeepSeek-V3 (MLA + MoE + FP8) | `DeepseekV3ForCausalLM` | ✅ Supported      |
| DeepSeek-R1              | `DeepseekR1ForCausalLM` | ✅ Supported      |
| Qwen2 / Qwen2.5 dense    | `Qwen2ForCausalLM`     | ✅ Supported      |
| Qwen2 MoE                | `Qwen2MoeForCausalLM`  | ✅ Supported      |
| Qwen3 dense              | `Qwen3ForCausalLM`     | ✅ Supported      |
| Qwen3 MoE                | `Qwen3MoeForCausalLM`  | ✅ Supported      |
| Other Llama-family models | `LlamaForCausalLM`    | ⚠️ Compatible    |

---

## Metrics

rLLM exports the following Prometheus metrics on the `/metrics` endpoint:

| Metric | Type | Description |
|--------|------|-------------|
| `rllm_requests_total` | Counter | Total requests received |
| `rllm_requests_finished_total` | Counter | Finished requests |
| `rllm_generated_tokens_total` | Counter | Generated tokens |
| `rllm_prompt_tokens_total` | Counter | Prompt tokens processed |
| `rllm_http_requests_total` | Counter | HTTP requests received |
| `rllm_http_request_duration_seconds` | Histogram | HTTP request latency |
| `rllm_ttft_seconds` | Histogram | Time to first token |
| `rllm_tpot_seconds` | Histogram | Time per output token |
| `rllm_e2e_latency_seconds` | Histogram | End-to-end request latency |
| `rllm_sampling_duration_seconds` | Histogram | Sampling step duration |
| `rllm_tokens_per_second` | Histogram | Token generation throughput |

### OpenTelemetry traces

Build with `otel` and set the standard OTLP environment variables. The exporter uses OTLP/gRPC and defaults to `http://localhost:4317`:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
OTEL_RESOURCE_ATTRIBUTES=deployment.environment.name=development \
cargo run --release --features cuda,otel -- serve meta-llama/Llama-3.2-1B-Instruct
```

Startup returns a descriptive error if the exporter, filter, or global subscriber cannot be initialized. The CLI flushes and shuts down the tracer provider on both successful and failed commands. Library users can initialize the same pipeline with `rllm_metrics::init_otel_tracing` and must retain the returned `OtelGuard` until shutdown.

Beam search is exposed as the `rllm_sampling::BeamSearch` state machine. The caller supplies logits for each active beam and uses each step’s `active_parent_indices` to reorder or branch KV state; the HTTP API exposes it through `beam_width`. Unsupported combinations that need detokenizer, grammar, or speculative-decoding state return `BeamSearchError::InvalidSamplingParams`.

## Benchmarking & Concurrency Testing

### Concurrency Load Generator (Python Script)
A helper script is provided in `scripts/concurrency_test.py` to test the concurrency and throughput of the running server without external dependencies:

```bash
# Run with 10 concurrent clients submitting 50 total requests
./scripts/concurrency_test.py --concurrency 10 --total-requests 50 --max-tokens 32

# Run in streaming mode to calculate Time-to-First-Token (TTFT)
./scripts/concurrency_test.py --concurrency 20 --total-requests 100 --max-tokens 64 --stream
```

### Rust Benchmarking Harness (rllm-bench)
For local and simulated offline benchmarks, you can use the built-in `rllm-bench` tool:

```bash
# Run offline benchmark with 100 requests
cargo run --release -p rllm-bench -- offline --num-requests 100 --concurrency 32

# Compare ordinary and N-gram speculative decoding on two running servers
cargo run --release -p rllm-bench -- compare-decode \
  --ordinary-url http://localhost:8000 --speculative-url http://localhost:8001 \
  --model meta-llama/Llama-3.2-1B-Instruct
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Run tests (`cargo test --workspace`)
5. Run clippy (`cargo clippy --workspace`)
6. Commit and push
7. Open a Pull Request

---

## License

rLLM is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [Candle](https://github.com/huggingface/candle) – Rust ML framework with CUDA support
- [Axum](https://github.com/tokio-rs/axum) – ergonomic HTTP framework
- [Hugging Face](https://huggingface.co/) – model hub and tokenizers library

---

## Sponsors

If rLLM is useful to you or your team, please consider sponsoring its development. Your support helps fund GPU hardware testing, kernel optimization, and new model/quantization support.

<p align="center">
  <a href="https://github.com/sponsors/ghyathmoussa">
    <img src="https://img.shields.io/badge/Sponsor%20on%20GitHub-%E2%9D%A4-ea4aaa?style=for-the-badge&logo=githubsponsors" alt="Sponsor on GitHub">
  </a>
</p>
