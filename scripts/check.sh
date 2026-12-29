#!/usr/bin/env bash
# Health-check whichever backends / the LiteLLM gateway are currently running.
set -uo pipefail
probe() { # name url
  if curl -fsS --max-time 3 "$2" >/dev/null 2>&1; then echo "UP   $1  $2"; else echo "down $1  $2"; fi
}
probe "TurboFieldfare" "http://127.0.0.1:${TURBO_PORT:-10000}/health"
probe "vLLM-MLX      " "http://127.0.0.1:${VLLM_PORT:-8000}/health"
probe "LiteLLM       " "http://127.0.0.1:${LITELLM_PORT:-4000}/health/readiness"
echo "Models via LiteLLM (:4000):"
curl -fsS --max-time 3 http://127.0.0.1:${LITELLM_PORT:-4000}/v1/models 2>/dev/null \
  | python3 -c "import json,sys; [print(' -', m['id']) for m in json.load(sys.stdin).get('data', [])]" 2>/dev/null \
  || echo " (gateway not reachable)"
