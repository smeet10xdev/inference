#!/usr/bin/env bash
# Start TurboFieldfareServer (Gemma 4 26B-A4B) on 127.0.0.1:${TURBO_PORT:-10000}.
# Preflight per turbo-fieldfare/AGENTS.md: refuses to start a second model process.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TF="$ROOT/turbo-fieldfare"
PORT="${TURBO_PORT:-10000}"
MODEL="$TF/scratch/gemma4.gturbo"

if pgrep -fl 'TurboFieldfareServer|TurboFieldfareMac|TurboFieldfareDecodeService|TurboFieldfareCLI|TurboFieldfarePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm|vllm-mlx' >/dev/null; then
  echo "Refusing: another model process is already running (see above). Stop it first." >&2
  exit 1
fi
[ -f "$MODEL/manifest.json" ] || {
  echo "Model not installed at $MODEL" >&2
  echo "Install it with: (cd turbo-fieldfare && swift run -c release TurboFieldfareRepack --output scratch/gemma4.gturbo)" >&2
  exit 1
}
FREE="$(memory_pressure -Q 2>/dev/null | awk -F': ' '/System-wide memory free percentage/{print $2}' | tr -d '%')"
if [ -n "$FREE" ] && [ "$FREE" -lt 20 ]; then
  echo "Refusing: only ${FREE}% memory free (memory_pressure -Q). Close heavy apps first." >&2
  exit 1
fi
[ -x "$TF/.build/release/TurboFieldfareServer" ] || (cd "$TF" && swift build -c release --product TurboFieldfareServer)
exec "$TF/.build/release/TurboFieldfareServer" \
  --model "$MODEL" --port "$PORT" --max-context "${TURBO_MAX_CONTEXT:-16384}"
