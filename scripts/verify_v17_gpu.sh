#!/usr/bin/env bash
#
# verify_v17_gpu.sh — strict local runner for resumed v1.7.0 NVIDIA CUDA
# decode-graph validation.
#
# Enforces real CUDA compilation (RLLM_REQUIRE_CUDA=1), GPU 0 availability,
# nvcc/CUDA_HOME headers, and a local real dense Llama/Qwen checkpoint in
# RLLM17_MODEL_DIR (config.json + *.safetensors). Prints toolkit, driver, and
# candidate NVRTC locations on disk to aid CUDA_ERROR_UNSUPPORTED_PTX_VERSION
# investigation without inferring which NVRTC library is loaded at runtime.
# Keeps default serving CUDA graph replay off (unsets RLLM_CUDA_GRAPHS).
#
# Runs:
#   1. CUDA crate check + strict CUDA Clippy (-D warnings) + workspace CUDA build
#   2. Isolated primitive test (with --ignored --exact)
#   3. Dense Llama/Qwen graph-versus-eager decode parity & lifecycle test
#      (with --ignored --exact)
# Fails if any test is missing from --list, skipped, ignored, zero-passed, or
# fails.
#
# Usage:
#   export RLLM17_MODEL_DIR=/path/to/local-dense-llama-or-qwen-checkpoint
#   bash scripts/verify_v17_gpu.sh
#
# Required for extended boundary test: RLLM19_CALIBRATION_TOKENS (token-ID JSON).
# Optional env:
#   CUDA_HOME          CUDA toolkit root containing include/cuda_runtime.h
#   CUDA_ARCH          rllm-kernels target compute capability (auto-detected from GPU 0 if unset)
#   CUDA_COMPUTE_CAP   candle-kernels target compute capability (passed through if set)

set -euo pipefail

RED=$'\e[31m'; GRN=$'\e[32m'; YLW=$'\e[33m'; BLU=$'\e[34m'; RST=$'\e[0m'
info() { echo "${BLU}==>${RST} $*"; }
ok()   { echo "${GRN}OK ${RST} $*"; }
warn() { echo "${YLW}WARN${RST} $*"; }
fail() { echo "${RED}FAIL${RST} $*" >&2; exit 1; }

cd "$(dirname "$0")/.."

export RLLM_REQUIRE_CUDA=1

# Keep default serving replay off; the ignored parity test opts in explicitly on
# its graph worker via Worker::set_cuda_graph_replay_enabled(true).
if [[ -n "${RLLM_CUDA_GRAPHS:-}" ]]; then
  warn "Unsetting RLLM_CUDA_GRAPHS=${RLLM_CUDA_GRAPHS} so default serving replay remains off."
  unset RLLM_CUDA_GRAPHS
fi
info "RLLM_REQUIRE_CUDA = $RLLM_REQUIRE_CUDA"
info "RLLM_CUDA_GRAPHS  = <unset> (default serving replay off)"

# ---------------------------------------------------------------------------
# 0. Rust toolchain must be >= 1.85 (edition 2024).
# ---------------------------------------------------------------------------
command -v cargo >/dev/null 2>&1 || fail "cargo not found. Install rustup: https://rustup.rs"
RUST_VER=$(cargo --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
RUST_MAJOR=${RUST_VER%%.*}
RUST_MINOR=$(echo "$RUST_VER" | cut -d. -f2)
if (( RUST_MAJOR < 1 || (RUST_MAJOR == 1 && RUST_MINOR < 85) )); then
  fail "cargo $RUST_VER is too old; rLLM needs Rust >= 1.85."
fi
ok "Rust $RUST_VER (>= 1.85)"

# ---------------------------------------------------------------------------
# 1. Require GPU 0 via nvidia-smi.
# ---------------------------------------------------------------------------
command -v nvidia-smi >/dev/null 2>&1 \
  || fail "nvidia-smi not found; local NVIDIA GPU 0 is required."
GPU0_INFO=$(nvidia-smi -i 0 --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
[[ -n "$GPU0_INFO" ]] || fail "nvidia-smi did not report GPU 0."
ok "GPU 0: $GPU0_INFO"

if [[ -z "${CUDA_ARCH:-}" ]]; then
  CUDA_ARCH=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)
  if [[ -n "$CUDA_ARCH" ]]; then
    export CUDA_ARCH
    info "CUDA_ARCH = $CUDA_ARCH (auto-detected from GPU 0)"
  fi
else
  export CUDA_ARCH
  info "CUDA_ARCH = $CUDA_ARCH"
fi

if [[ -n "${CUDA_COMPUTE_CAP:-}" ]]; then
  export CUDA_COMPUTE_CAP
  info "CUDA_COMPUTE_CAP = $CUDA_COMPUTE_CAP"
fi

# ---------------------------------------------------------------------------
# 2. Require CUDA_HOME (with headers) and nvcc.
# ---------------------------------------------------------------------------
INCOMING_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

if [[ -z "${CUDA_HOME:-}" ]]; then
  for candidate in /usr/local/cuda /opt/cuda; do
    if [[ -f "$candidate/include/cuda_runtime.h" ]]; then
      CUDA_HOME="$candidate"
      break
    fi
  done
  if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
    nvcc_bin=$(command -v nvcc)
    derived_home=$(dirname "$(dirname "$nvcc_bin")")
    if [[ -f "$derived_home/include/cuda_runtime.h" ]]; then
      CUDA_HOME="$derived_home"
    fi
  fi
fi

[[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME" ]] \
  || fail "CUDA_HOME is unset or not a directory. Set CUDA_HOME to a matching CUDA toolkit root."
[[ -f "$CUDA_HOME/include/cuda_runtime.h" ]] \
  || fail "CUDA_HOME=$CUDA_HOME is missing include/cuda_runtime.h."

export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -d "$CUDA_HOME/lib64" ]]; then
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

command -v nvcc >/dev/null 2>&1 \
  || fail "nvcc not found on PATH (looked in $CUDA_HOME/bin and PATH)."
NVCC_PATH=$(command -v nvcc)
NVCC_VER_LINE=$(nvcc --version | grep -E 'release [0-9]+\.[0-9]+' | head -1 || true)
[[ -n "$NVCC_VER_LINE" ]] || fail "nvcc --version did not report a toolkit release."
ok "nvcc = $NVCC_PATH ($NVCC_VER_LINE)"

# ---------------------------------------------------------------------------
# 3. Require local real checkpoint in RLLM17_MODEL_DIR.
# ---------------------------------------------------------------------------
[[ -n "${RLLM17_MODEL_DIR:-}" ]] \
  || fail "RLLM17_MODEL_DIR is unset. Point it to a local dense Llama/Qwen checkpoint directory."
[[ -d "$RLLM17_MODEL_DIR" ]] \
  || fail "RLLM17_MODEL_DIR=$RLLM17_MODEL_DIR is not a directory."
[[ -f "$RLLM17_MODEL_DIR/config.json" ]] \
  || fail "RLLM17_MODEL_DIR=$RLLM17_MODEL_DIR is missing config.json."
compgen -G "$RLLM17_MODEL_DIR/*.safetensors" >/dev/null \
  || fail "RLLM17_MODEL_DIR=$RLLM17_MODEL_DIR contains no *.safetensors files."
export RLLM17_MODEL_DIR
ok "RLLM17_MODEL_DIR = $RLLM17_MODEL_DIR (config.json + *.safetensors verified)"

# ---------------------------------------------------------------------------
# 4. Print toolkit, driver, and candidate NVRTC diagnostic locations.
# ---------------------------------------------------------------------------
echo
info "=== CUDA Toolkit, Driver, and Candidate NVRTC Diagnostics ==="
echo "  CUDA_HOME:                 $CUDA_HOME"
echo "  CUDA_PATH:                 $CUDA_PATH"
echo "  nvcc path:                 $NVCC_PATH"
echo "  nvcc release:              $NVCC_VER_LINE"
NVIDIA_SMI_HEADER=$(nvidia-smi 2>/dev/null | grep -m1 -E 'Driver Version:|CUDA Version:' || true)
echo "  nvidia-smi header:         ${NVIDIA_SMI_HEADER:-<unavailable>}"
echo "  GPU 0 query:               $GPU0_INFO"
CC_VER=$(cc --version 2>/dev/null | head -n 1 || true)
CXX_VER=$(c++ --version 2>/dev/null | head -n 1 || true)
echo "  host cc:                   ${CC_VER:-<not found>}"
echo "  host c++:                  ${CXX_VER:-<not found>}"
echo "  CUDARC_CUDA_VERSION:       ${CUDARC_CUDA_VERSION:-<unset>}"
echo "  incoming LD_LIBRARY_PATH:  ${INCOMING_LD_LIBRARY_PATH:-<unset>}"
echo "  effective LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-<unset>}"

echo "  candidate libnvrtc.so* on disk:"
FOUND_NVRTC=0
for dir in \
  "$CUDA_HOME/lib64" \
  "$CUDA_HOME/lib" \
  "$CUDA_HOME/lib/x86_64-linux-gnu" \
  /usr/local/cuda*/lib64 \
  /usr/lib/x86_64-linux-gnu \
  /usr/lib64; do
  [[ -d "$dir" ]] || continue
  while IFS= read -r lib; do
    echo "    $lib"
    FOUND_NVRTC=1
  done < <(compgen -G "$dir/libnvrtc.so*" || true)
done
if (( FOUND_NVRTC == 0 )); then
  echo "    <none found in standard toolkit/system library directories>"
fi

echo "  ldconfig -p libnvrtc entries:"
if command -v ldconfig >/dev/null 2>&1; then
  LDCONFIG_NVRTC=$(ldconfig -p 2>/dev/null | grep -i 'libnvrtc\.so' || true)
  if [[ -n "$LDCONFIG_NVRTC" ]]; then
    while IFS= read -r line; do
      echo "    $line"
    done <<< "$LDCONFIG_NVRTC"
  else
    echo "    <none>"
  fi
else
  echo "    <ldconfig not available>"
fi
echo "  Note: Candidate paths above are on-disk / ldconfig locations only and do NOT"
echo "        prove which libnvrtc library is actually loaded at runtime. If"
echo "        CUDA_ERROR_UNSUPPORTED_PTX_VERSION recurs, re-run with LD_DEBUG=libs"
echo "        to observe actual dynamic-linker resolution."

# ---------------------------------------------------------------------------
# 5. CUDA crate check, strict CUDA Clippy, and workspace build.
# ---------------------------------------------------------------------------
LOG_DIR=$(mktemp -d)
info "Logs directory: $LOG_DIR"

echo
info "Running CUDA crate check (rllm-model, rllm-worker, rllm-executor)..."
cargo check -p rllm-model -p rllm-worker -p rllm-executor --all-targets --features cuda
ok "CUDA crate check passed"

echo
info "Running strict CUDA Clippy (rllm-model, rllm-worker, rllm-executor)..."
if cargo clippy -p rllm-model -p rllm-worker -p rllm-executor --all-targets --features cuda -- -D warnings; then
  ok "Strict CUDA Clippy passed"
else
  fail "Strict CUDA Clippy failed"
fi

echo
info "Running CUDA workspace build..."
cargo build --workspace --features cuda
ok "CUDA workspace build passed"

# ---------------------------------------------------------------------------
# 6. Verify both exact v1.7.0 GPU tests are compiled and listed.
# ---------------------------------------------------------------------------
PRIMITIVE_TEST="model_runner::tests::cuda_graph_capture_and_replay_on_non_default_stream"
PARITY_TEST="worker::cuda_graph_lifecycle_tests::cuda_graph_decode_matches_eager_paged_logits_and_lifecycle"
BOUNDARY_TEST="worker::cuda_graph_lifecycle_tests::v19::graph_decode_cache_formats_and_boundaries"
[[ -f "${RLLM19_CALIBRATION_TOKENS:-}" ]] || fail "Set RLLM19_CALIBRATION_TOKENS to representative token-ID JSON for RLLM17_MODEL_DIR."
export RLLM19_CALIBRATION_TOKENS

LIST_LOG="$LOG_DIR/rllm-worker.list.log"
echo
info "Listing compiled rllm-worker CUDA tests..."
cargo test -p rllm-worker --features cuda --lib -- --list >"$LIST_LOG" 2>&1 \
  || { cat "$LIST_LOG" >&2; fail "cargo test --list failed for rllm-worker (see $LIST_LOG)"; }

for expected in "$PRIMITIVE_TEST" "$PARITY_TEST" "$BOUNDARY_TEST"; do
  if ! grep -Fqx "${expected}: test" "$LIST_LOG"; then
    fail "Expected CUDA test missing from --list: $expected (see $LIST_LOG)"
  fi
done
ok "All expected decode graph GPU tests are compiled and listed"

# ---------------------------------------------------------------------------
# 7. Run each exact ignored GPU test strictly (fail on 0 passed / skipped /
#    ignored / any failure).
# ---------------------------------------------------------------------------
run_exact_ignored_test() {
  local label="$1"
  local test_name="$2"
  local run_log="$LOG_DIR/${label}.run.log"

  echo
  info "[$label] Running exact ignored GPU test: $test_name"
  local status=0
  set +e
  cargo test -p rllm-worker --features cuda --lib -- \
    --ignored --exact --test-threads=1 --nocapture \
    "$test_name" 2>&1 | tee "$run_log"
  status=${PIPESTATUS[0]}
  set -e

  local reasons=()
  if (( status != 0 )); then
    reasons+=("cargo test exited $status")
  fi
  # Output of the test itself may separate its name from "ok"; the summary below
  # decides whether it passed.
  if ! grep -Fq "test ${test_name} ... " "$run_log"; then
    reasons+=("missing 'test ${test_name} ...' line")
  fi
  if ! grep -Eq "^test result: ok\. 1 passed; 0 failed; 0 ignored;" "$run_log"; then
    reasons+=("summary did not report '1 passed; 0 failed; 0 ignored'")
  fi
  if grep -Fiq "skipping cuda test" "$run_log"; then
    reasons+=("log contains 'skipping cuda test'")
  fi

  if (( ${#reasons[@]} > 0 )); then
    local joined
    joined=$(IFS='; '; echo "${reasons[*]}")
    if grep -Fq "CUDA_ERROR_UNSUPPORTED_PTX_VERSION" "$run_log"; then
      warn "[$label] Observed CUDA_ERROR_UNSUPPORTED_PTX_VERSION. Inspect toolkit/driver/candidate NVRTC diagnostics above and re-run with LD_DEBUG=libs to verify the actually loaded libnvrtc."
    fi
    fail "[$label] $joined (see $run_log)"
  fi

  ok "[$label] 1 passed, 0 failed, 0 ignored (log: $run_log)"
}

run_exact_ignored_test "primitive" "$PRIMITIVE_TEST"
run_exact_ignored_test "parity_lifecycle" "$PARITY_TEST"
run_exact_ignored_test "cache_formats_boundaries" "$BOUNDARY_TEST"

echo
ok "All v1.7.0 GPU validation runner checks passed (logs in $LOG_DIR)."
