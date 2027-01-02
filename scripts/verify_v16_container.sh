#!/usr/bin/env bash
#
# verify_v16_container.sh — build Dockerfile.cuda and verify GPU-backed local
# model serving inside the CUDA container for v1.6.0 release closeout.
#
# Enforces strict Docker and NVIDIA GPU prerequisites, builds the CUDA image
# with an explicit or auto-detected compute capability, runs binary and CUDA
# linkage smoke checks, serves a mounted local model directory on GPU 0 with
# offline Hugging Face env vars (never downloads model weights implicitly),
# polls /health with a bounded timeout, verifies /debug/model reports a CUDA
# device, and validates a real /v1/chat/completions response.
#
# Never claims success when GPU serving is skipped or unavailable.
#
# Usage:
#   MODEL_DIR=/models/Qwen2.5-0.5B-Instruct-AWQ ./scripts/verify_v16_container.sh
#   MODEL_DIR=/models/Qwen2.5-0.5B-Instruct CUDA_COMPUTE_CAP=80 ./scripts/verify_v16_container.sh
#
# Env:
#   MODEL_DIR               Required local model directory containing config.json,
#                           tokenizer.json, and at least one *.safetensors file
#   CUDA_COMPUTE_CAP        Target compute capability without dot (e.g. 80, 86, 89, 90);
#                           auto-detected from GPU 0 via nvidia-smi if unset
#   IMAGE_TAG               Docker image tag to build (default: rllm:v1.6.0-cuda-verify)
#   DOCKERFILE              Dockerfile path relative to repo root (default: Dockerfile.cuda)
#   PORT                    Host loopback port mapped to container 8000 (default: 8000)
#   READY_TIMEOUT_SECS      Max seconds to wait for /health (default: 180)
#   POLL_INTERVAL_SECS      Seconds between /health polls (default: 2)
#   DTYPE                   --dtype value passed to rllm serve (default: auto)
#   QUANTIZATION            --quantization value passed to rllm serve (default: auto)
#   GPU_MEMORY_UTILIZATION  --gpu-memory-utilization value (default: 0.5)
#   MAX_TOKENS              max_tokens for /v1/chat/completions check (default: 16)
#   EXTRA_SERVE_ARGS        Optional extra CLI flags appended to `rllm serve`

set -euo pipefail

RED=$'\e[31m'; GRN=$'\e[32m'; YLW=$'\e[33m'; BLU=$'\e[34m'; RST=$'\e[0m'
info() { echo "${BLU}==>${RST} $*"; }
ok()   { echo "${GRN}OK ${RST} $*"; }
warn() { echo "${YLW}WARN${RST} $*"; }
fail() { echo "${RED}FAIL${RST} $*" >&2; exit 1; }

cd "$(dirname "$0")/.."

IMAGE_TAG="${IMAGE_TAG:-rllm:v1.6.0-cuda-verify}"
DOCKERFILE="${DOCKERFILE:-Dockerfile.cuda}"
PORT="${PORT:-8000}"
READY_TIMEOUT_SECS="${READY_TIMEOUT_SECS:-180}"
POLL_INTERVAL_SECS="${POLL_INTERVAL_SECS:-2}"
DTYPE="${DTYPE:-auto}"
QUANTIZATION="${QUANTIZATION:-auto}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
MAX_TOKENS="${MAX_TOKENS:-16}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"

LOG_DIR="$(mktemp -d)"
CONTAINER_NAME="rllm-v16-verify-$$"
CONTAINER_STARTED=0

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM

  if (( CONTAINER_STARTED == 1 )); then
    docker logs "$CONTAINER_NAME" >"$LOG_DIR/container.log" 2>&1 || true
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi

  if (( exit_code != 0 )); then
    echo >&2
    if [[ -s "$LOG_DIR/container.log" ]]; then
      echo "${YLW}--- container.log (last 60 lines) ---${RST}" >&2
      tail -n 60 "$LOG_DIR/container.log" >&2 || true
    elif [[ -s "$LOG_DIR/docker-build.log" ]]; then
      echo "${YLW}--- docker-build.log (last 60 lines) ---${RST}" >&2
      tail -n 60 "$LOG_DIR/docker-build.log" >&2 || true
    fi
    echo "${RED}Logs preserved in:${RST} $LOG_DIR" >&2
  fi

  exit "$exit_code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

info "Logs directory: $LOG_DIR"

# ---------------------------------------------------------------------------
# 1. Validate numeric parameters and required tools
# ---------------------------------------------------------------------------
for num_var in PORT READY_TIMEOUT_SECS POLL_INTERVAL_SECS MAX_TOKENS; do
  val="${!num_var}"
  if ! [[ "$val" =~ ^[1-9][0-9]*$ ]]; then
    fail "$num_var must be a positive integer (got '$val')."
  fi
done

for cmd in docker curl python3 nvidia-smi; do
  command -v "$cmd" >/dev/null 2>&1 \
    || fail "required command '$cmd' not found on PATH."
done
ok "Required tools present: docker, curl, python3, nvidia-smi"

[[ -f "$DOCKERFILE" ]] || fail "Dockerfile not found: $DOCKERFILE"

# ---------------------------------------------------------------------------
# 2. Strict Docker daemon and NVIDIA GPU prerequisites
# ---------------------------------------------------------------------------
if ! docker info >"$LOG_DIR/docker-info.log" 2>&1; then
  cat "$LOG_DIR/docker-info.log" >&2
  fail "Docker daemon is not reachable (check daemon status and docker.sock permissions)."
fi
ok "Docker daemon reachable"

GPU0_INFO="$(nvidia-smi -i 0 --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)"
[[ -n "$GPU0_INFO" ]] || fail "nvidia-smi did not report GPU 0; an NVIDIA GPU is required."
info "Host GPU 0: $GPU0_INFO"

if [[ -z "${CUDA_COMPUTE_CAP:-}" ]]; then
  RAW_CAP="$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')"
  CUDA_COMPUTE_CAP="${RAW_CAP//./}"
  [[ -n "$CUDA_COMPUTE_CAP" ]] || fail "Could not auto-detect CUDA_COMPUTE_CAP from GPU 0."
  info "CUDA_COMPUTE_CAP = $CUDA_COMPUTE_CAP (auto-detected from GPU 0)"
else
  info "CUDA_COMPUTE_CAP = $CUDA_COMPUTE_CAP"
fi

if ! [[ "$CUDA_COMPUTE_CAP" =~ ^[0-9]{2,3}$ ]]; then
  fail "CUDA_COMPUTE_CAP must be digits without a dot, e.g. 80, 86, 89, 90 (got '$CUDA_COMPUTE_CAP')."
fi
if [[ "$CUDA_COMPUTE_CAP" == "70" ]]; then
  fail "CUDA_COMPUTE_CAP=70 (Volta/V100) is excluded by rLLM's supported CUDA targets (sm_75..sm_90)."
fi

# ---------------------------------------------------------------------------
# 3. Validate local model fixture (never download weights implicitly)
# ---------------------------------------------------------------------------
if [[ -z "${MODEL_DIR:-}" ]]; then
  fail "MODEL_DIR is unset. Provide a local model directory containing config.json, tokenizer.json, and *.safetensors."
fi
[[ -d "$MODEL_DIR" ]] || fail "MODEL_DIR=$MODEL_DIR is not a directory."
MODEL_DIR_ABS="$(cd "$MODEL_DIR" && pwd)"
[[ -f "$MODEL_DIR_ABS/config.json" ]] || fail "MODEL_DIR=$MODEL_DIR_ABS is missing config.json."
[[ -f "$MODEL_DIR_ABS/tokenizer.json" ]] || fail "MODEL_DIR=$MODEL_DIR_ABS is missing tokenizer.json (required to avoid implicit HF downloads)."
if ! compgen -G "$MODEL_DIR_ABS/*.safetensors" >/dev/null; then
  fail "MODEL_DIR=$MODEL_DIR_ABS contains no *.safetensors files."
fi
ok "Local model fixture validated: $MODEL_DIR_ABS"

# ---------------------------------------------------------------------------
# 4. Build the CUDA container image
# ---------------------------------------------------------------------------
info "Building CUDA image '$IMAGE_TAG' from '$DOCKERFILE' (CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP)..."
set +e
docker build \
  -f "$DOCKERFILE" \
  --build-arg "CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP" \
  -t "$IMAGE_TAG" \
  . 2>&1 | tee "$LOG_DIR/docker-build.log"
BUILD_STATUS=${PIPESTATUS[0]}
set -e
if (( BUILD_STATUS != 0 )); then
  fail "docker build failed with exit code $BUILD_STATUS (see $LOG_DIR/docker-build.log)."
fi
ok "Built CUDA image: $IMAGE_TAG"

# ---------------------------------------------------------------------------
# 5. Binary, CUDA linkage, and container GPU passthrough smoke checks
# ---------------------------------------------------------------------------
info "Running container binary smoke checks..."
VERSION_OUT="$(docker run --rm "$IMAGE_TAG" --version)"
[[ -n "$VERSION_OUT" ]] || fail "rllm --version produced empty output."
ok "rllm --version: $VERSION_OUT"

docker run --rm "$IMAGE_TAG" serve --help >/dev/null
ok "rllm serve --help succeeded"

if docker run --rm --entrypoint sh "$IMAGE_TAG" -c 'ldd /usr/local/bin/rllm | grep -qiE "libcudart|libcuda"'; then
  ok "rllm binary inside image is linked against CUDA runtime"
else
  fail "rllm binary inside image does not link libcudart/libcuda."
fi

CONTAINER_GPU="$(docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE_TAG" -i 0 --query-gpu=name,compute_cap --format=csv,noheader 2>"$LOG_DIR/container-gpu.log" || true)"
if [[ -z "$CONTAINER_GPU" ]]; then
  cat "$LOG_DIR/container-gpu.log" >&2
  fail "Container GPU passthrough (--gpus all) failed; check NVIDIA Container Toolkit."
fi
ok "Container GPU 0 visible: $CONTAINER_GPU"

# ---------------------------------------------------------------------------
# 6. Serve mounted local model on GPU 0 (offline, no implicit downloads)
# ---------------------------------------------------------------------------
SERVE_CMD=(
  serve /model
  --host 0.0.0.0
  --port 8000
  --dtype "$DTYPE"
  --quantization "$QUANTIZATION"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --enable-debug-endpoints
)
if [[ -n "$EXTRA_SERVE_ARGS" ]]; then
  # shellcheck disable=SC2206
  read -r -a EXTRA_ARRAY <<< "$EXTRA_SERVE_ARGS"
  SERVE_CMD+=("${EXTRA_ARRAY[@]}")
fi

info "Starting container '$CONTAINER_NAME' serving $MODEL_DIR_ABS on 127.0.0.1:${PORT}..."
docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e RLLM_REQUIRE_CUDA=1 \
  -p "127.0.0.1:${PORT}:8000" \
  -v "${MODEL_DIR_ABS}:/model:ro" \
  "$IMAGE_TAG" \
  "${SERVE_CMD[@]}" >/dev/null
CONTAINER_STARTED=1

# ---------------------------------------------------------------------------
# 7. Bounded readiness polling on /health
# ---------------------------------------------------------------------------
info "Polling http://127.0.0.1:${PORT}/health (timeout: ${READY_TIMEOUT_SECS}s)..."
DEADLINE=$((SECONDS + READY_TIMEOUT_SECS))
READY=0
while (( SECONDS < DEADLINE )); do
  RUNNING="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)"
  if [[ "$RUNNING" != "true" ]]; then
    fail "Container exited before becoming ready."
  fi

  if curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/health" >"$LOG_DIR/health.json" 2>/dev/null; then
    if python3 - "$LOG_DIR/health.json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
assert data.get("status") == "ok", f"unexpected /health payload: {data!r}"
PY
    then
      READY=1
      break
    fi
  fi

  sleep "$POLL_INTERVAL_SECS"
done

if (( READY != 1 )); then
  fail "Timed out after ${READY_TIMEOUT_SECS}s waiting for /health."
fi
ok "Server reported /health status=ok"

# ---------------------------------------------------------------------------
# 8. Verify GPU-backed runtime metadata via /debug/model and /v1/models
# ---------------------------------------------------------------------------
curl -fsS --max-time 10 "http://127.0.0.1:${PORT}/debug/model" >"$LOG_DIR/debug-model.json"
DEBUG_SUMMARY="$(python3 - "$LOG_DIR/debug-model.json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
if data.get("loaded") is not True:
    raise SystemExit(f"/debug/model loaded != true: {data!r}")
device = str(data.get("device") or "")
if not device.lower().startswith("cuda:"):
    raise SystemExit(f"/debug/model did not report a CUDA device (got {device!r}): {data!r}")
print(
    f"device={device} arch={data.get('architecture')} "
    f"quant={data.get('quantization') or 'none'} "
    f"kv={data.get('kv_cache_dtype')} "
    f"packed_layers={data.get('packed_layer_count')}"
)
PY
)"
ok "/debug/model verified GPU runtime: $DEBUG_SUMMARY"

curl -fsS --max-time 10 "http://127.0.0.1:${PORT}/v1/models" >"$LOG_DIR/models.json"
python3 - "$LOG_DIR/models.json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
models = data.get("data")
if not isinstance(models, list) or not models:
    raise SystemExit(f"/v1/models returned empty data: {data!r}")
ids = [m.get("id") for m in models if isinstance(m, dict)]
if "/model" not in ids:
    raise SystemExit(f"/v1/models did not include '/model': {ids!r}")
PY
ok "/v1/models listed '/model'"

# ---------------------------------------------------------------------------
# 9. Validate real GPU-backed /v1/chat/completions response
# ---------------------------------------------------------------------------
info "Sending /v1/chat/completions request (max_tokens=$MAX_TOKENS, temperature=0)..."
HTTP_CODE="$(curl -sS --max-time 60 \
  -o "$LOG_DIR/completion.json" \
  -w '%{http_code}' \
  "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"/model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one short greeting.\"}],\"max_tokens\":${MAX_TOKENS},\"temperature\":0}")"

if [[ "$HTTP_CODE" != "200" ]]; then
  cat "$LOG_DIR/completion.json" >&2
  echo >&2
  fail "/v1/chat/completions returned HTTP $HTTP_CODE (expected 200)."
fi

COMPLETION_PREVIEW="$(python3 - "$LOG_DIR/completion.json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
choices = data.get("choices")
if not isinstance(choices, list) or not choices:
    raise SystemExit(f"completion response missing choices: {data!r}")
msg = choices[0].get("message") if isinstance(choices[0], dict) else None
content = msg.get("content") if isinstance(msg, dict) else None
if not isinstance(content, str) or not content.strip():
    raise SystemExit(f"completion response had empty message.content: {data!r}")
usage = data.get("usage")
if not isinstance(usage, dict):
    raise SystemExit("completion response missing usage")
if isinstance(usage, dict):
    comp_tokens = usage.get("completion_tokens", 0)
    if not isinstance(comp_tokens, int) or comp_tokens <= 0:
        raise SystemExit(f"completion response reported completion_tokens={comp_tokens!r}: {data!r}")
preview = " ".join(content.strip().split())
if len(preview) > 120:
    preview = preview[:117] + "..."
print(preview)
PY
)"
ok "/v1/chat/completions succeeded (HTTP 200): $COMPLETION_PREVIEW"

echo
info "Summary:"
echo "  Image:      $IMAGE_TAG (CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP)"
echo "  GPU 0:      $CONTAINER_GPU"
echo "  Model:      $MODEL_DIR_ABS"
echo "  Runtime:    $DEBUG_SUMMARY"
echo "  Completion: $COMPLETION_PREVIEW"
echo "  Logs:       $LOG_DIR"
echo
ok "v1.6.0 CUDA container verification passed."
