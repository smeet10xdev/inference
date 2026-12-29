# EP 2 - Inference 101: Measuring TTFT with GuideLLM (vllm-mlx vs Ollama)

A hands-on follow-up to [INFERENCE_101.md](INFERENCE_101.md): how to install
**GuideLLM**, run it against two OpenAI-compatible servers serving `Qwen3.5-9B`
on this Mac, and read **TTFT** (time to first token) plus the other serving
metrics.

On Apple Silicon there is no real `vllm` (`pip install vllm` has no macOS
wheel), so "vllm" here is **vllm-mlx 0.7.0** serving
`mlx-community/Qwen3.5-9B-4bit`. The other server is **Ollama 0.40.26** serving
`qwen3.5:9b`. All numbers below were measured on this machine on 2026-12-29
with the commands in this file; raw reports are in [`ep2-results/`](ep2-results/).

---

## TL;DR

- Install GuideLLM in its own venv (Python 3.12):
  ```bash
  uv venv --python 3.12 ~/.venvs/guidellm
  uv pip install --python ~/.venvs/guidellm/bin/python 'guidellm[recommended]'
  ~/.venvs/guidellm/bin/guidellm --version   # guidellm version: 0.9.0
  ```
- Benchmark **one server at a time** (unload the other model first), with
  **streaming chat completions**, **thinking disabled on both**, a **2-request
  warm-up**, and **20 measured synchronous requests**:

  | | vllm-mlx `--continuous-batching` | vllm-mlx default (`simple`) | Ollama |
  |---|---|---|---|
  | **TTFT mean** | 2019 ms | **1980 ms** | 2037 ms |
  | **TTFT median** | 2005 ms | 1979 ms | 2033 ms |
  | **TTFT p95** | 2091 ms | 1996 ms | 2067 ms |
  | **ITL mean** | 43.2 ms | 37.5 ms | **34.2 ms** |
  | **Request latency mean** | 4.74 s | 4.31 s | **4.17 s** |
  | **Output tokens/s (mean)** | 13.5 | 14.5 | **15.2** |

- **Answer to the headline question:** on this Mac's single-stream, 512-token
  prompt workload, **TTFT is essentially a three-way tie (~1.98-2.04 s)**. The
  spread is 57 ms (~2.9%) across configurations, in a single 20-request run.
  Ollama's decode is faster in this test (ITL mean 34.2 ms vs 37.5 ms for
  vllm-mlx simple and 43.2 ms for batched, ~9-21% lower), and vllm-mlx's default
  `simple` engine is faster single-user than its `--continuous-batching` engine
  (matching what `vllm-mlx serve --help` says).
- The big gotcha: the Ollama tag on this machine is **not** GGUF `Q4_K_M` -
  `ollama show qwen3.5:9b` reports **safetensors / `nvfp4` / MLX runner**
  (7.6 GB). Both servers are running MLX underneath, with different
  quantization and server stacks. See [Section 2](#2-what-we-are-actually-comparing).

---

## 1. What is GuideLLM and what does it measure?

[GuideLLM](https://github.com/vllm-project/guidellm) is the vLLM project's
Apache-2.0 load generator for LLM serving. It sends synthetic or replayed
requests to any **OpenAI-compatible HTTP server**, streams the responses, and
reports latency distributions and throughput. The vLLM docs recommend it for
benchmarking production servers; `vllm bench serve` is the built-in vLLM-only
alternative, and NVIDIA AIPerf (successor to GenAI-Perf) is the other
heavyweight option.

It works against both our servers without installing vLLM or Ollama SDKs:

| Metric in GuideLLM | Meaning |
|---|---|
| **TTFT** (`time_to_first_token_ms`) | Request start -> first streamed token. Requires **streaming**. |
| **TTFOT** (`time_to_first_output_token_ms`) | Request start -> first **content** token (excludes reasoning tokens). Equals TTFT when thinking is disabled. |
| **ITL** (`inter_token_latency_ms`) | Average gap between consecutive streamed tokens, excluding the first: `(e2e - TTFT) / (N - 1)`. Per-token latency during decode. |
| **TPOT** (`time_per_output_token_ms`) | Average time per output token **including** the first: `e2e / N`. Higher than ITL by roughly `TTFT / N`. |
| **Request Latency** | End-to-end request time (TTFT + all decode time). |
| **Output Tokens/s, Requests/s** | Server throughput over the measurement window. |

The console summary prints Mean / Mdn / p95; the JSON and CSV reports contain
p01-p999, std dev, and per-request records. The JSON path for TTFT is
`benchmarks[0].metrics.time_to_first_token_ms.successful`
(`mean`, `median`, `percentiles.p95`, ...).

### Offline vs online, again

- **Synchronous profile (what we run below)**: one request at a time over HTTP
  with streaming - a single-stream **online serving** latency test. It measures
  what one user waits for.
- **Concurrent / constant / Poisson / sweep profiles**: add parallel streams or
  an arrival rate to measure capacity, queueing, and goodput.
- **vLLM offline path** (`from vllm import LLM` / `vllm bench throughput`):
  in-process batch, no HTTP, no TTFT. GuideLLM is not that.

---

## 2. What we are actually comparing

| | vllm-mlx | Ollama |
|---|---|---|
| Version | `vllm-mlx 0.7.0` (`mlx 0.33.0`, `mlx-lm 0.31.3`, `mlx-vlm 0.8.6`) | `ollama 0.40.26` |
| Endpoint | `http://127.0.0.1:8000` | `http://127.0.0.1:11434` |
| Served name | `mlx-community/Qwen3.5-9B-4bit` | `qwen3.5:9b` (digest `d63f830f28d5`) |
| On-disk format | MLX safetensors, 2 shards, ~5.6 GB (5.54 GiB) | Ollama tensor blobs (safetensors format), 7.6 GB download |
| Quantization | MLX affine 4-bit, group size 64 | **`nvfp4`** (`ollama show` says `quantization nvfp4`) |
| Runner | MLX via vllm-mlx's Simple / Batched engine | **MLX runner** (`runner=mlx`, `PROCESSOR 100% GPU`, context 262144) |
| Thinking default | Qwen3.5 chat template default | `thinking` default `true` (levels `false, true`) |
| Model metadata | Qwen3.5-9B multimodal (text + vision) | `architecture qwen3_5`, 9.7B params, vision/tools/thinking |

> **Correction to older notes in this repo.** Earlier `NOTES.md` /
> `INFERENCE_101.md` described the Ollama `qwen3.5:9b` tag as GGUF `Q4_K_M`
> (LLM 5.63 GB + projector 0.92 GB). That is not what is installed here today.
> On 2026-12-29, `ollama show qwen3.5:9b` reports `safetensors` / `nvfp4` /
> MLX, and the local manifest is a set of `application/vnd.ollama.image.tensor`
> safetensors layers from `qwen35-validation-20260930:9b-modelopt-nvfp4-attention8-mse`
> totalling 7,639,229,431 bytes. The GGUF/Q4_K_M explanation in
> `INFERENCE_101.md` Q2 and Q6 remains valid background for GGUF artifacts, but
> those per-file size numbers do not describe this Ollama tag.
>
> **Consequence for the comparison:** "same model" here means the same base
> `Qwen3.5-9B` model family, **not bit-identical weights**. Ollama also runs on
> MLX on this Mac, so this is not "llama.cpp/CUDA vs MLX" - it is two MLX-based
> servers with different quantization (NVFP4 vs affine 4-bit) and serving
> stacks. Do not attribute every difference to the engine alone.

Model facts from `ollama show qwen3.5:9b`:

```text
architecture        qwen3_5
parameters          9.7B
context length      262144
embedding length    4096
quantization        nvfp4
Capabilities        completion, vision, tools, thinking (default: true)
```

---

## 3. Install GuideLLM

GuideLLM supports Linux and macOS, Python 3.11-3.15. We install it in a
dedicated venv **outside** the repo (`~/.venvs/guidellm`) so it does not touch
the project's `.venv` (which holds vllm-mlx).

### 3.1 With `uv` (what we used)

If `uv` is missing: `brew install uv` or
`curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
uv venv --python 3.12 ~/.venvs/guidellm
uv pip install --python ~/.venvs/guidellm/bin/python 'guidellm[recommended]'
~/.venvs/guidellm/bin/guidellm --version
# guidellm version: 0.9.0
```

Plain `pip` equivalent:

```bash
python3.12 -m venv ~/.venvs/guidellm
~/.venvs/guidellm/bin/pip install --upgrade pip
~/.venvs/guidellm/bin/pip install 'guidellm[recommended]'
```

Quote `'guidellm[recommended]'` in zsh so the brackets are not glob-expanded.
The `recommended` extra pulls in the Hugging Face tokenizer stack GuideLLM uses
to turn `prompt_tokens=512` into a real token prompt. (There is also a
`ghcr.io/vllm-project/guidellm` container image if you prefer Docker.)

### 3.2 Start the two servers

**Terminal 1 - vllm-mlx** (from the repo root). Use the batched engine for the
online-serving configuration:

```bash
cd ~/qwen35-vllm-demo
mkdir -p ep2-results/logs
.venv/bin/vllm-mlx serve mlx-community/Qwen3.5-9B-4bit \
  --host 127.0.0.1 --port 8000 --continuous-batching
```

Wait for `/health` to say `model_loaded: true`, `engine_type: batched`
(without `--continuous-batching` it says `engine_type: simple`). We benchmarked
both engine modes; see Section 6.

**Ollama** should already be running via the desktop app (or `ollama serve &`):

```bash
ollama list | grep qwen3.5        # qwen3.5:9b   7.6 GB
ollama show qwen3.5:9b | head -12 # safetensors / nvfp4 / MLX (see above)
curl -s http://127.0.0.1:11434/v1/models
```

**Memory rule: only one model loaded at a time.** With 18 GB unified memory,
Ollama's 7.6 GB model and vllm-mlx's 5.6 GB model can both fit on paper, but
they compete for GPU memory and distort latency (we saw vllm-mlx's warm-up take
~27 s with Ollama loaded vs ~14 s alone). Before the vllm-mlx run:

```bash
ollama stop qwen3.5:9b
ollama ps          # should print only the table header (no loaded model)
```

Before the Ollama run, stop the vllm-mlx server (Ctrl-C in Terminal 1) and
verify `curl http://127.0.0.1:8000/health` fails. Ollama loads its model on the
first warm-up request.

### 3.3 Why not raw `/v1/completions`?

`basic_vllm_mlx.py` uses `/v1/completions`, which bypasses the chat template.
For a thinking model like Qwen3.5 that is a trap on Ollama: on this build,
`POST /v1/completions` with `stream: true` returned chunks with `"text": ""`
while the generated tokens (including reasoning) went elsewhere, and
non-streaming returned an empty `text` with `completion_tokens: 8`. So for this
benchmark both servers use **`/v1/chat/completions`** with **thinking disabled**.

Each server uses a different switch (and ignores the other's):

| Server | Extra body field to disable thinking | Verified behavior |
|---|---|---|
| vllm-mlx | `"chat_template_kwargs": {"enable_thinking": false}` | clean `content`, no reasoning |
| Ollama | `"reasoning_effort": "none"` | clean `content`, no reasoning |

If you leave thinking on, TTFT measures the first hidden reasoning token and
is not comparable to the first visible answer token; GuideLLM's **TTFOT**
would then differ from TTFT.

---

## 4. Run the benchmark

All commands are run from `~/qwen35-vllm-demo`. Same workload for both:

| Parameter | Value |
|---|---|
| Profile | `synchronous` (1 stream, 1 request at a time) |
| Warm-up / measured | 2 warm-up requests, **20 measured** (`max_requests,count=22` includes the 2 warm-up requests) |
| Data | `synthetic_text`, `prompt_tokens=512`, `output_tokens=64`, deterministic `seed` (default static 42) |
| Actual prompt / output | 523.9 prompt tokens after chat template, up to 64 output tokens |
| Sampling | `temperature: 0.8`, `top_p: 0.95` (other server defaults left as-is) |
| Tokenizer | `mlx-community/Qwen3.5-9B-4bit` for both (cached locally) |
| Transport | streaming `/v1/chat/completions` |
| Outputs | JSON + CSV into `ep2-results/<server>/` |

### 4.1 vllm-mlx

```bash
~/.venvs/guidellm/bin/guidellm run \
  --backend '{"kind":"openai_http","target":"http://127.0.0.1:8000","model":"mlx-community/Qwen3.5-9B-4bit","request_format":"/v1/chat/completions","stream":true,"extras":{"body":{"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64,"temperature":0.8,"top_p":0.95}}}' \
  --tokenizer kind=huggingface_auto,model=mlx-community/Qwen3.5-9B-4bit \
  --data kind=synthetic_text,prompt_tokens=512,output_tokens=64 \
  --profile '{"kind":"synchronous","warmup":{"mode":"requests","value":2}}' \
  --constraint kind=max_requests,count=22 \
  --output kind=json,path=ep2-results/vllm-mlx/sync-512p-64d.json \
  --output kind=csv,path=ep2-results/vllm-mlx/sync-512p-64d.csv \
  --disable-console-interactive
```

`sync-512p-64d.*` is the `--continuous-batching` run. To repeat with the
default simple engine, restart the server without `--continuous-batching` and
change the output names to `simple-sync-512p-64d.*` (we did; results below).

### 4.2 Ollama

After stopping vllm-mlx (and with `ollama ps` empty), run:

```bash
~/.venvs/guidellm/bin/guidellm run \
  --backend '{"kind":"openai_http","target":"http://127.0.0.1:11434","model":"qwen3.5:9b","request_format":"/v1/chat/completions","stream":true,"validate_backend":false,"extras":{"body":{"reasoning_effort":"none","max_tokens":64,"temperature":0.8,"top_p":0.95}}}' \
  --tokenizer kind=huggingface_auto,model=mlx-community/Qwen3.5-9B-4bit \
  --data kind=synthetic_text,prompt_tokens=512,output_tokens=64 \
  --profile '{"kind":"synchronous","warmup":{"mode":"requests","value":2}}' \
  --constraint kind=max_requests,count=22 \
  --output kind=json,path=ep2-results/ollama/sync-512p-64d.json \
  --output kind=csv,path=ep2-results/ollama/sync-512p-64d.csv \
  --disable-console-interactive
```

Each run takes ~85-95 s after the model is loaded: 2 warm-up requests
(~10-14 s, including MLX kernel compilation) plus 20 measured requests
(~4-5 s each).

### 4.3 Flag cheat sheet

| Flag | Why it is there |
|---|---|
| `--backend '{...}'` | JSON form of the backend config. `target` is the base URL (no `/v1`); GuideLLM appends the route for `request_format`. |
| `request_format: "/v1/chat/completions"` | Chat template + clean content streaming; avoids Ollama's empty `/v1/completions` text. |
| `validate_backend: false` | Only for Ollama: GuideLLM probes `/health`, which Ollama does not have (404). vllm-mlx has `/health`. |
| `extras.body` | Merged into every request body. Carries the per-server thinking switch plus `max_tokens`, `temperature`, `top_p`. |
| `max_tokens: 64` | GuideLLM sends `max_completion_tokens` by default; vllm-mlx ignores that field and will generate far more than 64 tokens unless `max_tokens` is present (we saw 367 tokens in a probe). |
| `--tokenizer ...,model=mlx-community/Qwen3.5-9B-4bit` | `qwen3.5:9b` is not a Hugging Face repo id; GuideLLM needs a real tokenizer for `synthetic_text`. Using the cached model dir avoids an extra download. |
| `--data kind=synthetic_text,...` | Generates random prompts of the requested token length; deterministic with the default static seed. |
| `--profile '{"kind":"synchronous","warmup":{"mode":"requests","value":2}}'` | 1 stream; the first 2 requests warm up MLX/Metal and are excluded from measured metrics. |
| `--constraint kind=max_requests,count=22` | 2 warm-up + 20 measured = 22 total requests. (With `count=2` and warmup 1 we got only 1 measured request.) |
| `--disable-console-interactive` | Clean logs when redirecting stdout; the summary tables still print. |

---

## 5. Gotchas we hit (and the fix)

1. **Cold-start TTFT is fake.** The first request compiles MLX/Metal kernels.
   In our first probe (2 requests, no warm-up) vllm-mlx reported a mean TTFT of
   14.4 s because request 1 took 25.8 s while request 2 took 2.5 s. With 2
   warm-up requests excluded, measured TTFT is ~2 s. Always warm up and exclude
   those requests.
2. **Ollama has no `/health`.** Without `"validate_backend": false` GuideLLM
   fails with `Client error '404 Not Found' for url
   'http://127.0.0.1:11434/health'` / `Backend validation request failed`.
3. **GuideLLM's default output cap is not honored by vllm-mlx.** GuideLLM sends
   `max_completion_tokens`; vllm-mlx (0.7.0) looks for `max_tokens` only. Our
   probe generated 367 tokens and took 18.7 s instead of ~3 s. Put
   `"max_tokens": 64` in `extras.body` for both servers.
4. **Disabling thinking is server-specific.** vllm-mlx honors
   `chat_template_kwargs.enable_thinking=false` and ignores
   `reasoning_effort`; Ollama honors `reasoning_effort="none"` (and ignores
   `chat_template_kwargs`). Without disabling, output starts with hidden
   reasoning and TTFT/TTFOT diverge.
5. **Raw `/v1/completions` is broken for this thinking model on Ollama.** Stream
   chunks carried empty `text`; use `/v1/chat/completions`.
6. **`ignore_eos` is not honored.** GuideLLM asks for `ignore_eos: true` so
   output length is exact. vllm-mlx batched generated 64.0 tokens/request; the
   simple-engine run averaged 62.5 and Ollama 63.3 (one request stopped at 50
   tokens). The metric summaries account for actual token counts, so this only
   slightly changes end-to-end latency averages.
7. **Don't leave both models loaded.** With Ollama resident, vllm-mlx's warm-up
   took ~27 s; with Ollama stopped it took ~14 s. Run `ollama stop qwen3.5:9b`
   and stop the other server before benchmarking.
8. **Tokenizer name.** Using `--tokenizer kind=huggingface_auto` alone would
   make GuideLLM try to load tokenizer `qwen3.5:9b`, which is not a HF repo id.
   Pass the explicit `model=mlx-community/Qwen3.5-9B-4bit`.
9. **20 requests is a small sample.** GuideLLM marks p95/p99 confidence
   intervals unavailable at this size; p99 is effectively the slowest request.
   Treat p95/p99 as indicative and repeat runs before drawing strong
   conclusions.

---

## 6. Results (this Mac, 2026-12-29)

**Environment:** Apple M3 Pro, 18 GB unified memory, macOS 26.6.1 (25G76);
GuideLLM 0.9.0; vllm-mlx 0.7.0 (`mlx 0.33.0`, `mlx-lm 0.31.3`, `mlx-vlm 0.8.6`);
Ollama 0.40.26.

**Workload:** 20 measured synchronous streaming requests after 2 warm-up
requests; synthetic 512-token prompts (523.9 tokens after chat template), max
64 output tokens; `temperature=0.8`, `top_p=0.95`; thinking disabled; both
servers benchmarked alone in unified memory, vllm-mlx first, then Ollama, then
the vllm-mlx simple-engine repeat.

### 6.1 Metric summary

| Metric (20 measured requests) | vllm-mlx `--continuous-batching` | vllm-mlx default (`simple`) | Ollama 0.40.26 |
|---|---:|---:|---:|
| **TTFT mean** | 2019.1 ms | **1979.5 ms** | 2036.9 ms |
| TTFT median | 2005.0 ms | 1979.1 ms | 2033.0 ms |
| TTFT p95 | 2091.5 ms | 1995.6 ms | 2067.1 ms |
| TTFT p99 | 2189.3 ms | 2002.9 ms | 2067.8 ms |
| TTFT std dev | 50.1 ms | 9.1 ms | 15.4 ms |
| **ITL mean** (per token, after first) | 43.2 ms | 37.5 ms | **34.2 ms** |
| ITL median | 42.5 ms | 37.4 ms | 32.8 ms |
| ITL p95 | 48.1 ms | 38.8 ms | 43.8 ms |
| **TPOT mean** (includes first token) | 74.0 ms | 68.6 ms | **65.8 ms** |
| **Request latency mean** | 4.74 s | 4.31 s | **4.17 s** |
| Request latency median | 4.70 s | 4.35 s | 4.10 s |
| Request latency p95 | 5.12 s | 4.44 s | 4.75 s |
| Output tokens/request (mean) | 64.0 | 62.5 | 63.3 |
| **Output throughput** (mean, measured window) | 13.5 tok/s | 14.5 tok/s | **15.2 tok/s** |
| Requests/s (20 / window duration) | 0.211 | 0.232 | 0.239 |
| Measured window duration | 94.8 s | 86.2 s | 83.5 s |

(TTFT == TTFOT for all runs because thinking was disabled. The 20 measured
requests each ran sequentially; warm-up time is excluded from latency metrics.)

### 6.2 How to read it

- **TTFT: a tie within noise.** All three land between **1.98 s and 2.04 s**
  for a ~524-token prompt. The spread between fastest (vllm-mlx simple) and
  slowest (Ollama) is ~57 ms (~2.9%). With one run of 20 requests and no
  interleaved repetitions, there is no defensible TTFT winner here. Prefill of
  512 tokens (~260 tok/s) dominates and both paths execute it through MLX on
  the same GPU.
- **vllm-mlx default `simple` beats its own `--continuous-batching` engine for
  one user.** TTFT drops ~40 ms (~2%), ITL drops from 43.2 to 37.5 ms, and E2E
  latency from 4.74 s to 4.31 s. That matches `vllm-mlx serve --help`
  ("Enable continuous batching for multiple concurrent users (slower for
  single user)"). Use batched only when you will run concurrent streams and
  benchmark *that* profile.
- **Ollama has the fastest decode in this configuration.** ITL mean 34.2 ms
  (~29 tok/s per stream) vs 37.5 ms (~27 tok/s) for vllm-mlx simple and 43.2 ms
  (~23 tok/s) for vllm-mlx batched. E2E request latency is 4.17 s vs 4.31 s
  vs 4.74 s. Because Ollama's weights are a different quantization (NVFP4,
  7.6 GB) running on a different server stack, this is not pure "engine vs
  engine"; it is the combination as configured.
- **Single-stream only.** These numbers say nothing about throughput under
  concurrency, batching efficiency, or queueing. `--continuous-batching` is
  specifically designed to win when multiple requests overlap; a synchronous
  profile never exercises that. Run a concurrent, Poisson, or sweep profile
  for the other half of the picture.

### 6.3 Artifacts

| File | What |
|---|---|
| `ep2-results/vllm-mlx/sync-512p-64d.json` / `.csv` | vllm-mlx with `--continuous-batching` |
| `ep2-results/vllm-mlx/simple-sync-512p-64d.json` / `.csv` | vllm-mlx default simple engine |
| `ep2-results/ollama/sync-512p-64d.json` / `.csv` | Ollama 0.40.26 |
| `ep2-results/logs/vllm-mlx-bench.out` | console + log of the batched run |
| `ep2-results/logs/vllm-mlx-simple-bench.out` | console + log of the simple-engine run |
| `ep2-results/logs/ollama-bench.out` | console + log of the Ollama run |

Quick check of a report without opening the HTML/JSON tree:

```bash
python3 - <<'EOF'
import json
m = json.load(open("ep2-results/ollama/sync-512p-64d.json"))["benchmarks"][0]["metrics"]
ttft = m["time_to_first_token_ms"]["successful"]
print("mean", ttft["mean"], "median", ttft["median"], "p95", ttft["percentiles"]["p95"])
print("ITL mean", m["inter_token_latency_ms"]["successful"]["mean"])
print("requests", m["request_totals"]["successful"], "output tokens", m["output_token_count"]["successful"]["mean"])
EOF
```

---

## 7. What to run next

1. **Repeat and interleave** the two runs (e.g., 3 rounds each, alternating
   order) to separate real differences from thermal/run-order noise.
2. **Concurrency** - same workload, 4 streams:
   ```bash
   --profile '{"kind":"concurrent","streams":4,"warmup":{"mode":"requests","value":2}}'
   ```
   Watch TTFT rise with queueing and compare against vllm-mlx
   `--continuous-batching`. For closed-loop capacity use `throughput`; for an
   open-loop arrival rate use `--profile '{"kind":"poisson","rate":1}'` with a
   duration constraint.
3. **Find saturation / SLOs** - `--profile kind=sweep` or
   `--profile kind=knee`, plus `--metrics kind=generative,slo.ttft_ms=...` to
   get goodput (requests meeting an SLO per second). See GuideLLM's metrics
   and SLO guides.
4. **Real vLLM on Linux + NVIDIA** - the same `guidellm run` command works
   against `vllm serve Qwen/Qwen3.5-9B --port 8000`; use the model's HF id as
   both backend `model` and `--tokenizer model=...`. That is the fair place to
   answer "vLLM vs Ollama" as engines, since this Mac has no real vLLM. (Inside
   vLLM's own repo, `vllm bench serve` is the built-in equivalent.)

---

## References

- GuideLLM repository: <https://github.com/vllm-project/guidellm>
- GuideLLM install docs: <https://vllm-project.github.io/guidellm/stable/getting-started/install/>
- GuideLLM run a benchmark (profiles, data, constraints): <https://vllm-project.github.io/guidellm/stable/getting-started/benchmark/>
- GuideLLM backends (`openai_http`, `extras.body`, `validate_backend`): <https://vllm-project.github.io/guidellm/stable/guides/backends/>
- GuideLLM metrics definitions (TTFT, TTFOT, ITL, TPOT, warm-up window): <https://vllm-project.github.io/guidellm/stable/guides/metrics/>
- vLLM benchmarking CLI (`vllm bench serve` recommendation): <https://docs.vllm.ai/en/latest/benchmarking/cli>
- Ollama OpenAI compatibility docs: <https://docs.ollama.com/api/openai-compatibility>
- `vllm-mlx` source pinned in this repo (`vllm-mlx-src/`), tag `v0.7.0`
- Earlier interview notes: [INFERENCE_101.md](INFERENCE_101.md)
