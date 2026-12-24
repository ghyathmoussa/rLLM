# Serving PEFT adapters

Start the server with local PEFT directories containing `adapter_config.json`
and `adapter_model.safetensors`. Use a matching Llama, Mistral or dense Qwen
base checkpoint. DeepSeek and MoE adapters are unsupported.

```sh
cargo run --release -- serve Qwen/Qwen3-0.6B --enable-lora \
  --lora-modules support=/models/support sales=/models/sales \
  --max-loras 2 --max-lora-rank 64
```

Use `GET /v1/models` to list adapters and their base model. Set the request
`model` to `support`, `sales` or the base model name. LoRA mode rejects unknown
names. The default limit is one distinct active adapter. Base requests do
not consume an adapter slot.

## Management

POST `{"lora_name":"sales"}` to `/v1/unload_lora_adapter` to remove an
idle adapter. Use the same body at `/v1/load_lora_adapter` to reload it.
An optional `lora_path` must match the startup configuration. An active
adapter cannot be removed. These routes share the normal HTTP authentication
settings. Restrict access to trusted operators when enabling management.

## Limits

Adapters stay resident until unloaded. The scheduler limits concurrent
adapter names, not total resident memory. Requests run separate forwards
with their own KV state. LoRA mode disables paged batching and prefix
reuse to avoid mixing incompatible KV state. CUDA mixed-adapter kernels,
GPU memory budgeting and real-checkpoint parity testing are pending.
