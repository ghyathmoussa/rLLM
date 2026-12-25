# Serving PEFT adapters

Start the server with local PEFT directories containing `adapter_config.json`
and `adapter_model.safetensors`. Use a matching Llama, Mistral or dense Qwen
base checkpoint. DeepSeek and MoE adapters are unsupported.

```sh
cargo run --release -- serve Qwen/Qwen3-0.6B --enable-lora \
  --lora-modules support=/models/support sales=/models/sales \
  --max-loras 2 --max-lora-rank 64 --max-cpu-loras 8
```

Use `GET /v1/models` to list adapters and their base model. Set the request
`model` to `support`, `sales` or the base model name. LoRA mode rejects unknown
names. The default limit is one distinct adapter in a batch. Base requests do
not consume an adapter slot. `--max-cpu-loras` bounds the host adapter cache
and must be at least `--max-loras`.

## Management

POST `{"lora_name":"sales"}` to `/v1/unload_lora_adapter` to remove an
idle adapter. Use the same body at `/v1/load_lora_adapter` to reload it.
An optional `lora_path` must match the startup configuration. An active
adapter cannot be removed. These routes share the normal HTTP authentication
settings. Restrict access to trusted operators when enabling management.

## Residency and execution

Configured adapter names remain available for routing, while tensor weights
are retained in a bounded CPU LRU and lazily copied into a bounded
execution-device LRU. KV cache sizing reserves a conservative fp32 upper bound
for `max_loras × max_lora_rank` adapter weights. Prefix reuse is enabled when
requested; the adapter id is part of the prefix hash, so KV blocks from
different adapters cannot alias.

The paged model path accepts a different adapter for each request in a batch.
The Candle reference computes each token row's low-rank update with matmuls.
An fp16 CUDA shrink/expand path is wired into the same projection hook; it
packs each layer's adapter matrices for the batch and dispatches SGMV shrink
and BGMV expand kernels. This host has no `nvcc`, so that path has not been
compiled or run here. CUDA graph integration, real-checkpoint parity and
concurrent load/unload stress tests remain to be run on an NVIDIA host.
