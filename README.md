# Unified local inference — LiteLLM + TurboFieldfare + vLLM-MLX

One folder, three pieces, one OpenAI-compatible gateway. Everything lives under
`~/0210x/inference/`:

| Path | What it is | Port |
|---|---|---|
| `litellm/` | LiteLLM proxy + Postgres (optional container mode) — the single entry point for clients | `4000` |
| `turbo-fieldfare/` | TurboFieldfare (Swift/Metal), Gemma 4 26B-A4B-IT, model in `turbo-fieldfare/scratch/gemma4.gturbo` | `10000` |
| `.` (this folder's root) | vLLM-MLX, Qwen3.5-9B-4bit (`basic_*_vllm_mlx.py`, `.venv`) | `8000` |
| `scripts/` | `start-turbo.sh`, `start-vllm.sh`, `start-litellm.sh`, `check.sh` | — |

Run **one model backend at a time** (memory + TurboFieldfare's one-model rule);
the launchers refuse to start a second model process:

```bash
cd ~/0210x/inference
scripts/start-turbo.sh        # terminal 1a: Gemma 4 26B-A4B-IT  -> :10000
# or
scripts/start-vllm.sh         # terminal 1b: Qwen3.5-9B-4bit    -> :8000
scripts/start-litellm.sh      # terminal 2:  LiteLLM gateway   -> :4000
scripts/check.sh              # health of backends + gateway, and its model list

curl http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Reply with exactly READY."}],"temperature":0,"max_completion_tokens":16}'
# or model "qwen3.5-9b" when the vLLM-MLX backend is the one running
```

LiteLLM routing is configured in `litellm/config.yaml` (backend URLs come from
`TURBO_API_BASE` / `VLLM_API_BASE`, defaulting to `127.0.0.1` for the native
setup). `litellm/docker-compose.yml` (Podman/Docker + Postgres) remains as the
optional containerized gateway; set its `*_API_BASE` to `host.docker.internal`
(or `host.containers.internal` under Podman). `litellm/LOCAL_GEMMA_26B.md` is
the earlier TurboFieldfare+LiteLLM write-up; this section supersedes its paths.

---

# Qwen3.5-9B via vllm-mlx on Apple Silicon, plus the vLLM `basic.py` example

This folder is a working local setup on this Mac (Apple M3 Pro, 18 GB unified memory,
macOS 26.6.1). It contains:

| Path | What it is |
|---|---|
| `.venv/` | Python 3.12 venv with `vllm-mlx==0.7.0`, `openai==3.76.1` |
| `basic_vllm_mlx.py` | vLLM's `basic.py` translated to vllm-mlx's `/v1/completions` endpoint |
| `basic_chat_vllm_mlx.py` | same prompts via `/v1/chat/completions` (clean chat answers) |
| `upstream_basic_qwen35.py` | the real `from vllm import LLM` script for a Linux GPU machine |
| `Dockerfile.client` | uv-based container for the client scripts; talks to the native server |
| `Dockerfile.gpu` | uv-based Linux + NVIDIA GPU image with real vLLM 0.36.0 |
| `.dockerignore` | keeps `.venv/` (~700 MB) out of the Docker build context |
| `server.log` | log from the verified run |
| `INFERENCE_101.md` | interview-style Q&A grounded in this setup, with pinned code references |
| `EP_2_INFERENCE_101.md` | installing GuideLLM and measuring TTFT/ITL for vllm-mlx vs Ollama on this Mac |
| `ep2-results/` | GuideLLM JSON/CSV reports and console logs behind the EP 2 numbers |
| `vllm-mlx-src/` | vllm-mlx `v0.7.0` source clone, git submodule pinned to `b3aa7e0` (grep-able copy of the installed package) |

## Run it again

Terminal 1 - serve the model (first start takes a moment to load from cache):

```bash
cd ~/0210x/inference
source .venv/bin/activate
vllm-mlx serve mlx-community/Qwen3.5-9B-4bit --host 127.0.0.1 --port 8000
```

Wait for `{"status":"healthy","model_loaded":true,...}` at http://127.0.0.1:8000/health.

Terminal 2 - the `basic.py`-equivalent script:

```bash
cd ~/0210x/inference
.venv/bin/python basic_vllm_mlx.py
# or, for clean chat answers:
.venv/bin/python basic_chat_vllm_mlx.py
```

Stop the server with Ctrl-C. Add `--continuous-batching` to the serve command after
the first run to try the batching engine. Add `--reasoning-parser qwen3` if you want
thinking separated into `reasoning` instead of left in `content`.

## Three similar names, three different things

| Name | Format / source | Used by |
|---|---|---|
| `qwen3.5:9b` (Ollama tag, no hyphen) | Ollama's safetensors/MLX build on this Mac (`nvfp4` quantization, `runner=mlx` with Ollama 0.40.26), 7.6 GB, already pulled in Ollama here (not GGUF `Q4_K_M` as earlier notes said - see `EP_2_INFERENCE_101.md`) | Ollama only; vllm-mlx cannot load Ollama's blob layout directly |
| `mlx-community/Qwen3.5-9B-4bit` | MLX 4-bit safetensors, ~5.6 GB, `Qwen3_5ForConditionalGeneration` | vllm-mlx (what we run) |
| `Qwen/Qwen3.5-9B` | original HF bf16 weights, ~18 GB | upstream vLLM on a GPU |

Qwen3.5-9B is natively multimodal (text + image + video in one set of weights), so
vllm-mlx classifies it as an `mllm` model and runs it on the MLX-VLM backend.

## Why upstream `basic.py` does not run unmodified here

`vllm-project/vllm` v0.36.0's `examples/basic/offline_inference/basic.py` starts with:

```python
from vllm import LLM, SamplingParams
llm = LLM(model="facebook/opt-125m")
outputs = llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95))
```

- vLLM 0.36.0 publishes only Linux wheels (`manylinux_2_28` x86_64 / aarch64);
  it needs a Linux machine with an NVIDIA/AMD GPU. There is no macOS/Metal build.
- vllm-mlx is an independent, vLLM-inspired MLX inference server for Apple Silicon.
  It exposes an OpenAI-compatible HTTP API and its own `vllm_mlx` Python package,
  not a drop-in `vllm` module. (It registers a `vllm.platform_plugins` entry point,
  but `pip install vllm` itself does not work on macOS, so `from vllm import LLM`
  still fails.)
- `basic_vllm_mlx.py` keeps the same prompts and sampling values, and maps:

| vLLM `basic.py` | vllm-mlx equivalent |
|---|---|
| `LLM(model=...)` | model loaded by the `vllm-mlx serve` process |
| `SamplingParams(temperature=0.8, top_p=0.95)` | request fields `temperature`, `top_p` (+ `max_tokens`) |
| `llm.generate(prompts, sampling_params)` | one `POST /v1/completions` with `prompt=[...]` |
| `output.outputs[0].text` | `completion.choices[i].text` |

## Docker

On macOS, Docker containers run in a Linux VM with **no Metal GPU passthrough**.
An MLX / vllm-mlx server inside a container there would be CPU-only (if it runs at
all), so the useful split is: MLX server native on the Mac, app clients in Docker.

### 1. Client container against the native server (tested on this Mac)

Terminal 1 - native server as usual:

```bash
cd ~/0210x/inference
.venv/bin/vllm-mlx serve mlx-community/Qwen3.5-9B-4bit --host 127.0.0.1 --port 8000
```

Terminal 2 - build and run the container (uv-based, `openai==3.76.1`):

```bash
cd ~/0210x/inference
docker build -f Dockerfile.client -t qwen35-vllm-client .
docker run --rm qwen35-vllm-client                              # basic_vllm_mlx.py
docker run --rm qwen35-vllm-client python basic_chat_vllm_mlx.py
```

Both scripts read `OPENAI_BASE_URL` (default `http://127.0.0.1:8000/v1`) and
`MODEL`. The image sets them to `http://host.docker.internal:8000/v1` and
`mlx-community/Qwen3.5-9B-4bit`, so the container reaches the server on the host.
Verified: build ~347 MB image, both scripts printed answers via
`host.docker.internal:8000`. On Linux Docker Engine, add
`--add-host=host.docker.internal:host-gateway` to `docker run`.

### 2. Real vLLM on Linux + NVIDIA GPU (`Dockerfile.gpu`)

`Dockerfile.gpu` uses `python:3.14-slim-bookworm` + uv to install `vllm==0.36.0`
and runs `upstream_basic_qwen35.py`. Needs an NVIDIA GPU with 24 GB+ VRAM, a driver
for CUDA 13.2, and the NVIDIA Container Toolkit:

```bash
docker build -f Dockerfile.gpu -t qwen35-vllm-gpu .
docker run --rm --gpus all \
  -v "$HOME/.cache/huggingface:/cache/huggingface" \
  qwen35-vllm-gpu
```

Not executed here (this Mac has no CUDA GPU); `docker build --check` passes.
If you prefer the vendor-tested runtime, use `FROM vllm/vllm-openai:v0.36.0`
instead of building the environment yourself.

### Docker Model Runner alternative

Docker Desktop's Model Runner can run MLX safetensors through `vllm-metal`
(a vLLM plugin, not vllm-mlx). It installs a backend image but runs the engine
natively on the host, for the same Metal reason:

```bash
docker model install-runner --backend vllm
docker model pull hf.co/mlx-community/Qwen3.5-9B-4bit
docker model run hf.co/mlx-community/Qwen3.5-9B-4bit
# OpenAI-compatible API: http://localhost:12434/engines/v1 (enable TCP first)
```

Qwen3.5-9B support on that backend was not tested here; it is a different engine
from the vllm-mlx setup in this folder.

## Running the exact upstream script on a GPU machine

On a Linux machine with a CUDA GPU and a current driver:

```bash
python -m venv .venv && source .venv/bin/activate
pip install vllm==0.36.0
python upstream_basic_qwen35.py
```

`upstream_basic_qwen35.py` is upstream `basic.py` with `model` changed to
`Qwen/Qwen3.5-9B` and `max_model_len=8192` / `gpu_memory_utilization=0.90` added.
vLLM 0.36.0 has `Qwen3_5ForConditionalGeneration` registered, and bf16 weights are
about 18 GB, so budget 24 GB+ VRAM. This path was not executed here (this Mac has
no CUDA GPU); it is the one to use on Colab/cloud GPU or a Linux desktop.

## Things observed during the verified local run

- Model download from Hugging Face: ~5.6 GB into `~/.cache/huggingface`.
- Server reported `model_type: mllm`, `engine_type: simple` for
  `mlx-community/Qwen3.5-9B-4bit`.
- `basic_vllm_mlx.py`: all 4 prompts returned in one batched request (~14 s total
  for up to 64 new tokens each on this M3 Pro).
- Qwen3.5 thinks by default. The raw `/v1/completions` endpoint applies no chat
  template, so output can include ` thinking` text or continue the sentence oddly
  (`"Hello, my name is"` -> `"Inigo Montoya..."`). That is expected for raw
  completion prompts.
- `basic_chat_vllm_mlx.py` with `chat_template_kwargs: {"enable_thinking": false}`
  answered "The capital of France is Paris." in 8 tokens (~0.7 s).
- Server defaults to `--max-tokens 32768` / `--max-request-tokens 32768`; both
  scripts set `max_tokens=64` so generation cannot run away.
