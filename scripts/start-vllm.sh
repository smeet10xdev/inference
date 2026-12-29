#!/usr/bin/env bash
# Start vLLM-MLX (Qwen3.5-9B-4bit) on 127.0.0.1:${VLLM_PORT:-8000}.
# Refuses to run alongside TurboFieldfare or another vLLM-MLX server (one model at a time).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${VLLM_PORT:-8000}"
MODEL="${VLLM_MODEL:-mlx-community/Qwen3.5-9B-4bit}"

if pgrep -fl 'TurboFieldfareServer|TurboFieldfareMac|TurboFieldfareDecodeService|TurboFieldfareCLI|vllm-mlx serve' >/dev/null; then
  echo "Refusing: another model process is already running (see above). Stop it first." >&2
  exit 1
fi
[ -x "$ROOT/.venv/bin/vllm-mlx" ] || {
  echo "Missing $ROOT/.venv -- recreate: uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python 'vllm-mlx==0.7.0' 'openai==3.76.1'" >&2
  exit 1
}
exec "$ROOT/.venv/bin/vllm-mlx" serve "$MODEL" --host 127.0.0.1 --port "$PORT"
