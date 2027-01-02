#!/usr/bin/env bash
#
# verify_v16_gpu.sh — run the v1.6.0 CUDA test gate across rllm-kernels,
# rllm-quant, and rllm-model on a GPU host.
#
# Verifies that every expected GPU test is compiled and listed, runs the
# explicit per-crate test list with --include-ignored --exact --test-threads=1,
# and rejects silent skips, missing tests, or mismatched pass/fail/ignored counts.
# Never invokes workspace-wide --include-ignored.
#
# Usage:
#   export RLLM16_QWEN_AWQ=/models/Qwen2.5-0.5B-Instruct-AWQ
#   export RLLM16_QWEN_GPTQ=/models/Qwen2.5-0.5B-Instruct-GPTQ-Int4
#   export RLLM16_TINYLLAMA_AWQ=/models/TinyLlama-1.1B-Chat-v1.0-AWQ
#   export RLLM16_TINYLLAMA_GPTQ=/models/TinyLlama-1.1B-Chat-v1.0-GPTQ
#   ./scripts/verify_v16_gpu.sh
#
#   # Compile and verify test names only (no GPU execution or fixtures required):
#   LIST_ONLY=1 CUDA_COMPUTE_CAP=89 ./scripts/verify_v16_gpu.sh
#
# Env:
#   RLLM16_QWEN_AWQ        Directory containing config.json + *.safetensors (required unless LIST_ONLY=1)
#   RLLM16_QWEN_GPTQ       Directory containing config.json + *.safetensors (required unless LIST_ONLY=1)
#   RLLM16_TINYLLAMA_AWQ   Directory containing config.json + *.safetensors (required unless LIST_ONLY=1)
#   RLLM16_TINYLLAMA_GPTQ  Directory containing config.json + *.safetensors (required unless LIST_ONLY=1)
#   LIST_ONLY              If "1", only verify that every expected test is compiled and listed
#   CUDA_HOME              CUDA 12.x toolkit root (auto-detected if unset)
#   CUDA_ARCH              rllm-kernels target compute capability, e.g. 8.9 (auto-detected from GPU 0 if unset)
#   CUDA_COMPUTE_CAP       candle-kernels target compute capability, e.g. 89 (passed through if set)

set -euo pipefail

RED=$'\e[31m'; GRN=$'\e[32m'; YLW=$'\e[33m'; BLU=$'\e[34m'; RST=$'\e[0m'
info() { echo "${BLU}==>${RST} $*"; }
ok()   { echo "${GRN}OK ${RST} $*"; }
warn() { echo "${YLW}WARN${RST} $*"; }
fail() { echo "${RED}FAIL${RST} $*" >&2; exit 1; }

cd "$(dirname "$0")/.."

export RLLM_REQUIRE_CUDA=1
LIST_ONLY="${LIST_ONLY:-0}"

# ---------------------------------------------------------------------------
# 0. Rust toolchain must be >= 1.85 (edition 2024).
# ---------------------------------------------------------------------------
command -v cargo >/dev/null 2>&1 || fail "cargo not found. Install rustup: https://rustup.rs"
RUST_VER=$(cargo --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
RUST_MAJOR=${RUST_VER%%.*}; RUST_MINOR=$(echo "$RUST_VER" | cut -d. -f2)
if (( RUST_MAJOR < 1 || (RUST_MAJOR == 1 && RUST_MINOR < 85) )); then
  fail "cargo $RUST_VER is too old; rLLM needs Rust >= 1.85."
fi
ok "Rust $RUST_VER (>= 1.85)"

# ---------------------------------------------------------------------------
# 1. Locate the CUDA toolkit and require nvcc
# ---------------------------------------------------------------------------
if [[ -z "${CUDA_HOME:-}" ]]; then
  for c in /usr/local/cuda-12.8 /usr/local/cuda-12.6 /usr/local/cuda-12.4 \
           /usr/local/cuda /opt/cuda; do
    [[ -d "$c" ]] && { CUDA_HOME="$c"; break; }
  done
fi
[[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] \
  || fail "CUDA toolkit not found. Install CUDA 12.x and set CUDA_HOME."
export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
info "CUDA_HOME = $CUDA_HOME"

command -v nvcc >/dev/null 2>&1 || fail "nvcc not on PATH (looked in $CUDA_HOME/bin)."
NVCC_VER=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
info "nvcc version = $NVCC_VER"

if [[ -n "${CUDA_ARCH:-}" ]]; then
  export CUDA_ARCH
  info "CUDA_ARCH = $CUDA_ARCH"
fi
if [[ -n "${CUDA_COMPUTE_CAP:-}" ]]; then
  export CUDA_COMPUTE_CAP
  info "CUDA_COMPUTE_CAP = $CUDA_COMPUTE_CAP"
fi

# ---------------------------------------------------------------------------
# 2. Check GPU 0 and local checkpoint fixtures (unless LIST_ONLY=1)
# ---------------------------------------------------------------------------
if [[ "$LIST_ONLY" != "1" ]]; then
  command -v nvidia-smi >/dev/null 2>&1 \
    || fail "nvidia-smi not found; GPU 0 is required (or set LIST_ONLY=1)."
  GPU0_INFO=$(nvidia-smi -i 0 --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
  [[ -n "$GPU0_INFO" ]] || fail "nvidia-smi did not report GPU 0."
  info "GPU 0: $GPU0_INFO"

  if [[ -z "${CUDA_ARCH:-}" ]]; then
    CUDA_ARCH=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
    if [[ -n "$CUDA_ARCH" ]]; then
      export CUDA_ARCH
      info "CUDA_ARCH = $CUDA_ARCH (auto-detected from GPU 0)"
    fi
  fi

  fixture_errors=0
  for var in RLLM16_QWEN_AWQ RLLM16_QWEN_GPTQ RLLM16_TINYLLAMA_AWQ RLLM16_TINYLLAMA_GPTQ; do
    val="${!var:-}"
    if [[ -z "$val" ]]; then
      echo "${RED}FAIL${RST} $var is unset" >&2
      fixture_errors=$((fixture_errors + 1))
    elif [[ ! -d "$val" ]]; then
      echo "${RED}FAIL${RST} $var=$val is not a directory" >&2
      fixture_errors=$((fixture_errors + 1))
    elif [[ ! -f "$val/config.json" ]]; then
      echo "${RED}FAIL${RST} $var=$val is missing config.json" >&2
      fixture_errors=$((fixture_errors + 1))
    elif ! compgen -G "$val/*.safetensors" >/dev/null; then
      echo "${RED}FAIL${RST} $var=$val contains no *.safetensors files" >&2
      fixture_errors=$((fixture_errors + 1))
    else
      ok "$var = $val"
    fi
  done
  if (( fixture_errors > 0 )); then
    fail "$fixture_errors fixture check(s) failed; set all four RLLM16_* checkpoint directories."
  fi
else
  info "LIST_ONLY=1: skipping nvidia-smi and checkpoint fixture checks."
fi

# ---------------------------------------------------------------------------
# 3. Explicit per-crate GPU test lists (v1.6.0 gate)
# ---------------------------------------------------------------------------
RLLM_KERNELS_TESTS=(
  "attention::tests::with_cuda::prefill_f16_attends_cached_prefix"
  "attention::tests::with_cuda::f16_attention_matches_cpu_reference_across_warps"
  "attention::tests::with_cuda::decode_i8_matches_cpu_reference"
  "attention::tests::with_cuda::prefill_i8_matches_cpu_reference"
  "attention::tests::with_cuda::fp8_decode_and_prefill_match_cpu_reference_for_e4m3_and_e5m2"
  "cache_ops::tests::with_cuda::cache_zero_clears_memory"
  "cache_ops::tests::with_cuda::cache_block_copy_is_exact"
  "cache_ops::tests::with_cuda::gpu_kv_cache_allocation"
  "cache_ops::tests::with_cuda::slot_mapping_computation"
  "cache_ops::tests::with_cuda::kv_scales_are_stored_per_layer_and_validated"
  "cache_ops::tests::with_cuda::cache_write_i8_matches_reference_oracle"
  "cache_ops::tests::with_cuda::cache_write_fp8_matches_reference_for_e4m3_and_e5m2"
  "fused::tests::with_cuda::fused_silu_mul_correctness"
  "fused::tests::with_cuda::fused_rmsnorm_correctness"
  "fused::tests::with_cuda::fused_rope_correctness"
  "cuda::tests::with_cuda::vector_add_correctness"
  "cuda::tests::with_cuda::block_copy_correctness"
  "cuda::tests::with_cuda::lora_sgmv_bgmv_correctness_for_mixed_slots"
  "cuda::tests::with_cuda::gptq_gemm_correctness"
)

RLLM_QUANT_TESTS=(
  "int8::cuda_tests::cuda_w8a8_matches_cpu_reference"
  "packed::tests::cuda_gptq_awq_match_cpu_reference_for_packing_and_group_indices"
  "packed::tests::cuda_fp8_e4m3_tensor_and_channel_scales_match_cpu_matmul"
  "mxfp::cuda_tests::mxfp_cuda_matches_cpu_for_multiple_rows_and_groups"
  "nvfp::tests::test_nvfp4_quantize_and_apply_gpu"
  "nvfp::tests::nvfp4_cuda_matches_cpu_for_multiple_rows_and_groups"
)

# Excludes runner::tests::qwen_gguf_cuda_smoke (separate fixture, not a v1.6.0 gate).
RLLM_MODEL_TESTS=(
  "layers::tests::gptq_cuda_linear_forward_correctness"
  "layers::tests::awq_cuda_linear_forward_correctness"
  "lora::tests::mixed_token_slots_cuda_match_cpu_reference_with_none"
  "deepseek::tests::toy_v2_decoder_prefill_and_decode_cuda"
  "deepseek::tests::toy_v2_mla_cuda_matches_cpu_reference"
  "deepseek::tests::toy_r1_full_fp8_decoder_cuda"
  "deepseek::tests::toy_v2_paged_mla_cuda"
  "deepseek::tests::toy_v2_paged_mla_multi_sequence_cuda"
  "deepseek_v3::tests::noaux_tc_cuda"
  "deepseek_v3::tests::block_fp8_linear_cuda"
  "deepseek_v3::tests::v3_moe_cuda"
  "qwen::gguf_moe_cuda_tests::grouped_kernels_match_dequantized_reference"
  "runner::tests::qwen_awq_safetensors_cuda_checkpoint"
  "runner::tests::qwen_gptq_safetensors_cuda_checkpoint"
  "runner::tests::tinyllama_awq_safetensors_cuda_checkpoint"
  "runner::tests::tinyllama_gptq_safetensors_cuda_checkpoint"
)

LOG_DIR=$(mktemp -d)
info "Logs directory: $LOG_DIR"

SUMMARY_LINES=()
OVERALL_FAILURES=0

verify_crate() {
  local crate="$1"
  shift
  local tests=("$@")
  local expected_count="${#tests[@]}"
  local list_log="$LOG_DIR/${crate}.list.log"
  local run_log="$LOG_DIR/${crate}.run.log"

  echo
  info "[$crate] Listing compiled CUDA tests (expecting $expected_count)..."
  local list_status=0
  set +e
  cargo test -p "$crate" --features cuda --lib -- --list >"$list_log" 2>&1
  list_status=$?
  set -e

  if (( list_status != 0 )); then
    cat "$list_log" >&2
    SUMMARY_LINES+=("FAIL  $crate: cargo test --list failed (exit $list_status; see $list_log)")
    OVERALL_FAILURES=$((OVERALL_FAILURES + 1))
    return 0
  fi

  local missing=0
  for test_name in "${tests[@]}"; do
    if ! grep -Fqx "${test_name}: test" "$list_log"; then
      echo "${RED}FAIL${RST} [$crate] expected test missing from --list: $test_name" >&2
      missing=$((missing + 1))
    fi
  done

  if (( missing > 0 )); then
    SUMMARY_LINES+=("FAIL  $crate: $missing/$expected_count expected test(s) missing from --list (see $list_log)")
    OVERALL_FAILURES=$((OVERALL_FAILURES + 1))
    return 0
  fi
  ok "[$crate] all $expected_count expected tests are present in --list"

  if [[ "$LIST_ONLY" == "1" ]]; then
    SUMMARY_LINES+=("PASS  $crate: listed $expected_count/$expected_count expected tests (LIST_ONLY=1)")
    return 0
  fi

  info "[$crate] Running $expected_count GPU test(s)..."
  local run_status=0
  set +e
  cargo test -p "$crate" --features cuda --lib -- \
    --include-ignored --exact --test-threads=1 --nocapture \
    "${tests[@]}" 2>&1 | tee "$run_log"
  run_status=${PIPESTATUS[0]}
  set -e

  local reasons=()
  if (( run_status != 0 )); then
    reasons+=("cargo test exited $run_status")
  fi
  if ! grep -Eq "^test result: ok\. ${expected_count} passed; 0 failed; 0 ignored;" "$run_log"; then
    reasons+=("summary line did not report '${expected_count} passed; 0 failed; 0 ignored'")
  fi
  if grep -Fq "skipping CUDA test" "$run_log"; then
    reasons+=("log contains 'skipping CUDA test'")
  fi

  if (( ${#reasons[@]} > 0 )); then
    local joined
    joined=$(IFS='; '; echo "${reasons[*]}")
    echo "${RED}FAIL${RST} [$crate] $joined (see $run_log)" >&2
    SUMMARY_LINES+=("FAIL  $crate: $joined (log: $run_log)")
    OVERALL_FAILURES=$((OVERALL_FAILURES + 1))
  else
    ok "[$crate] $expected_count/$expected_count passed, 0 failed, 0 ignored"
    SUMMARY_LINES+=("PASS  $crate: $expected_count/$expected_count passed, 0 failed, 0 ignored (log: $run_log)")
  fi
}

verify_crate "rllm-kernels" "${RLLM_KERNELS_TESTS[@]}"
verify_crate "rllm-quant" "${RLLM_QUANT_TESTS[@]}"
verify_crate "rllm-model" "${RLLM_MODEL_TESTS[@]}"

echo
info "Per-crate summary (logs in $LOG_DIR):"
for line in "${SUMMARY_LINES[@]}"; do
  echo "  $line"
done

if (( OVERALL_FAILURES > 0 )); then
  fail "$OVERALL_FAILURES crate(s) failed verification."
fi

echo
if [[ "$LIST_ONLY" == "1" ]]; then
  ok "All expected GPU tests compile and are listed. LIST_ONLY=1: no GPU test was run."
else
  ok "All v1.6.0 GPU checks passed."
fi
