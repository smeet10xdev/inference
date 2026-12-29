#!/usr/bin/env bash
# Start the unified LiteLLM gateway on 127.0.0.1:${LITELLM_PORT:-4000}, in front of
# TurboFieldfare (:10000) and vLLM-MLX (:8000). Backends are reached at 127.0.0.1
# because LiteLLM runs natively here; override *_API_BASE for container use.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export TURBO_API_BASE="${TURBO_API_BASE:-http://127.0.0.1:10000/v1}"
export VLLM_API_BASE="${VLLM_API_BASE:-http://127.0.0.1:8000/v1}"
export TURBO_API_KEY="${TURBO_API_KEY:-sk-local}"
export VLLM_API_KEY="${VLLM_API_KEY:-sk-local}"
# Loopback-only gateway (bound to 127.0.0.1 below): allow starting without a master key.
export LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY="${LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY:-true}"
[ -x "$ROOT/litellm/.venv/bin/litellm" ] || {
  echo "Missing litellm/.venv -- recreate: uv venv --python 3.12 litellm/.venv && uv pip install --python litellm/.venv/bin/python 'litellm[proxy]'" >&2
  exit 1
}
exec "$ROOT/litellm/.venv/bin/litellm" \
  --config "$ROOT/litellm/config.yaml" \
  --host 127.0.0.1 --port "${LITELLM_PORT:-4000}"
