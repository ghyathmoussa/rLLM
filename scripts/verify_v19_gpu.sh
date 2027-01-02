#!/usr/bin/env bash
# v1.9.0 single-session gate. No GPU claims are made by LIST_ONLY=1.
# Required env (local paths; no downloads):
# RLLM17_MODEL_DIR: dense Llama/Qwen checkpoint for raw-logit/graph tests.
# RLLM19_8B_MODEL: local 8B HF checkpoint; RLLM19_DEEPSEEK_GGUF: DeepSeek GGUF.
#   Its folder must hold no other GGUF, and tokenizer.json + tokenizer_config.json.
# RLLM19_CALIBRATION_TOKENS: representative token-ID JSON for RLLM17_MODEL_DIR.
# RLLM16_QWEN_AWQ, RLLM16_QWEN_GPTQ, RLLM16_TINYLLAMA_AWQ,
# RLLM16_TINYLLAMA_GPTQ: v16 checkpoint directories.
# RLLM19_QWEN3_YARN (Qwen3-0.6B YaRN), RLLM19_QWEN25_YARN (Qwen2.5 YaRN),
# RLLM19_QWEN25_GGUF, RLLM19_QWEN3_YARN_GGUF,
# RLLM19_DEEPSEEK_V2_GGUF (DeepSeek V2), RLLM19_DEEPSEEK_V3_GGUF (Moonlight).
# A toolkit newer than the driver also needs NVIDIA's cuda-compat package first in
# LD_LIBRARY_PATH (data center GPUs only).
# CUDA_HOME/PATH and CUDA_ARCH/CUDA_COMPUTE_CAP: installed matching toolkit.
# GPU memory: 48 GiB. The whole suite passed on an 80 GiB A100.
# Disk: checkpoint files plus >=50 GiB free for build artifacts and logs.
# Optional RLLM19_LOG_DIR, RLLM19_PORT (default 8203). CARGO_BUILD_JOBS defaults to 5.
# Usage: bash scripts/verify_v19_gpu.sh
#        LIST_ONLY=1 bash scripts/verify_v19_gpu.sh  (no models/GPU needed)
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-5}" RLLM_REQUIRE_CUDA=1 PYTHONDONTWRITEBYTECODE=1
# Real checkpoints also run on the CPU, which is far too slow unoptimized.
export CARGO_PROFILE_DEV_OPT_LEVEL="${CARGO_PROFILE_DEV_OPT_LEVEL:-3}" CARGO_PROFILE_DEV_DEBUG=0
exec python3 scripts/v19/gate.py
