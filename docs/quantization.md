# Quantization

rLLM resolves weight quantization from the checkpoint's `config.json` when
`--quantization auto` is used. An explicit `--quantization` value is an
override, but it must remain compatible with a detected packed checkpoint:
GPTQ cannot be reinterpreted as AWQ, AWQ cannot be reinterpreted as GPTQ, and
the declared bit width/group size must match. Disabling a detected quantized
layout with `--quantization none` is rejected.

## Support matrix

| Format | Current support | Validation and limits |
|---|---|---|
| GPTQ | Packed linear dispatch with CPU reference dequantization; CUDA kernels are available | Only 4 bits are supported. Positive group size and complete `qweight`/`qzeros`/`scales` geometry are required; `g_idx` is optional. GPTQ v2 checkpoint offsets are rejected. |
| AWQ | Packed linear dispatch with CPU reference dequantization; CUDA kernels are available | Only 4-bit classic AWQ GEMM with zero points is supported. AWQ GEMV, Marlin, and `zero_point=false` layouts reject. Do not override an AWQ checkpoint as GPTQ. |
| FP8 E4M3 weights | Weight-only CPU reference path using tensor/channel scales | Generic E5M2 and block-scale layouts are rejected; the native DeepSeek FP8 path is the architecture-specific exception. FP8 weight metadata does not select an FP8 KV cache; use `--kv-cache-dtype` explicitly. |
| INT8 | Weight-only per-channel/per-tensor path, including CPU reference behavior | INT8 requires 8 bits. CUDA accuracy/performance and calibrated W8A8 serving remain to be validated on NVIDIA hardware. |
| Compressed-tensors INT8 | Supported weight-only subset | Exactly one shared weight layout across config groups; per-channel or per-tensor only. Input activation quantization, mixed groups, unsupported bits, and unsupported strategies reject at startup. |
| MXFP8 / MXFP4 | Weight-only factories with CPU reference behavior | MXFP8 uses 8 bits; MXFP4 uses 4 bits; group geometry must be valid. Checkpoint layout and GPU accuracy are unverified. |
| NVFP4 | Weight-only factory with CPU reference behavior | 4-bit group size 16 is the supported CUDA layout. Checkpoint scaling and GPU accuracy remain unverified. |
| INT4 | Unsupported | The generic INT4 weight loader is not implemented; use a supported GPTQ/AWQ/MXFP4/NVFP4 checkpoint instead. |
| GGUF | GGUF loader and Candle quantized tensor path | Model-family and device restrictions apply; native DeepSeek MLA GGUF is not supported. |
| ModelOpt / TorchAO | Unsupported | Startup rejects these formats instead of falling back to ordinary weights. |

GPTQ/AWQ packed dispatch is available to the registered Llama-compatible and
Qwen loaders, and to ordinary linear projections in native DeepSeek loaders.
Native DeepSeek V2/V3/R1 checkpoints have architecture-specific MLA/MoE and
FP8 paths and are not part of the verified public GPTQ/AWQ CPU matrix. A model
loader still validates the actual tensor names, shapes, bit packing, and scale
geometry; a config declaration by itself does not make an incomplete
checkpoint valid.

## CLI examples

Use checkpoint metadata by default:

```bash
cargo run --release -- serve /models/llama-gptq --quantization auto
```

Explicit packed formats use safe defaults of 4 bits and group size 128:

```bash
cargo run --release --features cuda -- serve /models/llama-gptq \
  --quantization gptq --quant-bits 4 --quant-group-size 128
cargo run --release --features cuda -- serve /models/llama-awq \
  --quantization awq --quant-bits 4 --quant-group-size 128
```

Use an explicit KV cache dtype independently from weight quantization:

```bash
cargo run --release --features cuda -- serve /models/fp8-e4m3 \
  --quantization auto --kv-cache-dtype fp8_e4m3
```

For INT8 KV-cache calibration, an operator may provide a local JSON array of
representative token IDs. IDs are validated as non-empty, vocabulary-bounded,
and no longer than the model context before the calibration forward pass:

```json
[1, 42, 314, 2718, 4096]
```

```bash
cargo run --release --features cuda -- serve /models/llama-int8 \
  --quantization int8 --quant-bits 8 --kv-cache-dtype int8 \
  --int8-calibration-tokens ./calibration_tokens.json
```

Without this option, rLLM retains its built-in 128-token repeated token-ID 1
calibration input. Custom calibration improves representativeness but does not
claim GPU accuracy until validated on the target checkpoint and hardware.

The CLI rejects incompatible packed overrides before model loading. INT8
requires `--quant-bits 8`; MXFP/NVFP defaults are format-specific; and INT4,
ModelOpt, and TorchAO are rejected rather than silently selecting
full-precision weights.

## Runtime metadata

`GET /v1/models` reports the loaded model's actual quantization when runtime
metadata is available:

```json
{
  "id": "llama-gptq",
  "object": "model",
  "owned_by": "rllm",
  "quantization": "gptq",
  "quant_bits": 4,
  "transformer_layer_count": 24,
  "quantized_layer_count": 168,
  "packed_layer_count": 168
}
```

With `--enable-debug-endpoints`, `GET /debug/model` additionally reports the
model directory, architecture, device, group size, and KV cache dtype. The
counts are measured after model construction: `transformer_layer_count` is the
number of transformer blocks, `quantized_layer_count` includes all loaded
quantized linear projections, and `packed_layer_count` counts GPTQ/AWQ packed
linear projections—not transformer blocks.

### Verified CPU checkpoint loads

The following public checkpoints have been loaded on the CPU path with their
packed projection counts reported by the runtime. The counts are projections,
not transformer-layer counts:

| Checkpoint | Format | Transformer blocks | Packed linear projections |
|---|---|---:|---:|
| `Qwen/Qwen2.5-0.5B-Instruct-AWQ` | AWQ 4-bit GEMM | 24 | 168 |
| `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` | GPTQ 4-bit | 24 | 168 |
| `TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ` | AWQ 4-bit GEMM | 22 | 154 |
| `TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ` | GPTQ 4-bit | 22 | 154 |

## GPU validation

The repository's CPU tests cover format parsing, layout rejection, and the
reference dequantization paths. GPU-specific validation requires a supported
NVIDIA host and CUDA toolkit:

```bash
cargo build --workspace --features cuda
cargo test --workspace --features cuda
./scripts/verify_cuda_build.sh
```

For packed checkpoint smoke tests, provide local checkpoints through the
ignored test variables used by the model runner:

```bash
export RLLM16_TINYLLAMA_GPTQ=/models/tinyllama-gptq
export RLLM16_TINYLLAMA_AWQ=/models/tinyllama-awq
export RLLM16_QWEN_GPTQ=/models/qwen-gptq
export RLLM16_QWEN_AWQ=/models/qwen-awq
cargo test -p rllm-model --features cuda --lib runner::tests -- --ignored
```

Compare generated tokens and logits against the originating framework before
marking a CUDA format/model combination production validated.
