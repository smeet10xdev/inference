# Notes: .safetensors vs Ollama, and how inference engines work

Written for an SDE-2 with backend experience, new to LLM inference.

## 1. `.safetensors` is a file format, not an engine

A safetensors file is: a JSON header (tensor name, dtype, shape, byte offset) plus
raw tensor bytes. It is memory-mappable, supports lazy/partial reads, and cannot
execute code on load (unlike pickle `.bin`/`.pt`). That is all it guarantees.

It says nothing about how to run the model. Those pieces live elsewhere:

- `config.json`: architecture (`model_type`, `architectures`, layer sizes) and
  quantization description (`bits`, `group_size`, `mode`).
- Model code: the Python/C++ classes that assemble the forward pass
  (`transformers`, `mlx-lm`/`mlx-vlm`, `llama.cpp`, ...).
- Tokenizer files, chat template, preprocessor config.
- Kernel/backend that executes the math on a device (CUDA, Metal, CPU).

The same Qwen3.5-9B shows up as several non-interchangeable safetensors artifacts:

| Artifact | Layout | Size |
|---|---|---|
| `Qwen/Qwen3.5-9B` | HF bf16, PyTorch/transformers names; `Qwen3_5ForConditionalGeneration` | ~18 GB |
| `mlx-community/Qwen3.5-9B-4bit` | MLX 4-bit affine, group size 64; packed weights + scales/biases | ~5.6 GB |

The MLX artifact's packed tensors are only meaningful to MLX quantized layers.
You cannot point `llama.cpp` or `vllm` (GPU) at them.

## 2. What Ollama does with `qwen3.5:9b`

> **Update 2026-12-29:** Ollama 0.40.26 here reports `qwen3.5:9b` as
> safetensors / `nvfp4` with its MLX runner (`runner=mlx`, 7.6 GB), not GGUF
> `Q4_K_M`. The GGUF description below matches the earlier registry manifest,
> not what is installed and measured in `EP_2_INFERENCE_101.md` today.

- Ollama's registry serves a GGUF-style artifact: from the tag page, the language
  model is `arch qwen35`, 8.95B params, `Q4_K_M` quantization (~6.6 GB) plus a
  `clip` vision projector (456M params, BF16, ~0.9 GB).
- GGUF is llama.cpp's container: tensors in ggml block-quantized layouts
  (Q4_K_M mixes 4-bit and 6-bit sub-blocks), plus tokenizer, template, and
  metadata in one file.
- Ollama is a model manager + runner: pulls layers, parses the Modelfile, starts
  its llama.cpp-based runtime (Metal kernels on a Mac), exposes Ollama's API and
  an OpenAI-compatible facade. Quantized matmuls dequantize blocks inside the
  Metal kernels.

## 3. What vllm-mlx does with the MLX safetensors

On this machine, serving `mlx-community/Qwen3.5-9B-4bit`:

1. Reads `config.json`; sees `model_type: qwen3_5` and `vision_config`, so it
   routes the model to the MLX-VLM backend (server reports `model_type: mllm`).
2. `mlx-vlm` loads the safetensors into MLX arrays (MLX unified memory, lazy
   graph). MLX's model classes implement the forward pass; vllm-mlx patches the
   Qwen3.5 attention for its batched KV cache.
3. Quantized linear layers hold packed uint32 weights + scales/biases; MLX Metal
   kernels (`quantized_matmul`) dequantize on the fly inside the GPU.
4. vllm-mlx adds the serving engine around the model: tokenizer/chat template,
   scheduler, KV/prefix cache, optional continuous batching and paged cache,
   OpenAI + Anthropic APIs, tool/reasoning parsers, metrics.
5. Qwen3.5-9B is natively multimodal, so the vision tower is loaded too even
   when every request is text-only (it still occupies memory).

So `vllm-mlx + MLX safetensors` vs `Ollama + GGUF` differs at every layer:
weight format and quantization algorithm (MLX affine 4-bit vs Q4_K_M), model
implementation (mlx-vlm Python vs llama.cpp C++/ggml), kernels (MLX Metal vs
ggml Metal), and serving stack. Same base model family, not bit-identical
outputs, different speed/memory. A GGUF from Ollama cannot be reused here;
vllm-mlx needs the MLX conversion (prebuilt on HF, or
`vllm-mlx model convert Qwen/Qwen3.5-9B --quantize --q-bits 4`).

## 4. What an inference engine is

Trained weights are a big pile of numbers. An inference engine is the runtime
that turns them into a token-generating service. Layers:

```
request
  -> API server / tokenizer / chat template
  -> scheduler (which requests run in this step, KV cache allocation)
  -> model runner (forward pass in kernels)
  -> sampler (temperature, top_p, ...)
  -> detokenizer -> streamed response
```

### Two phases with opposite bottlenecks

- **Prefill**: process the whole prompt in parallel. Compute-bound:
  roughly `2 * params * prompt_tokens` FLOPs. Sets up the KV cache.
- **Decode**: one forward pass per generated token. Memory-bandwidth-bound:
  every token re-reads all weights. For a 5.6 GB 4-bit 9B model on an M3 Pro
  (~150 GB/s), the ceiling for batch size 1 is ~150/5.6 ≈ 27 tok/s. Batching
  amortizes that weight read across requests, which is why throughput engines
  care about batching.

The **KV cache** stores keys/values of previous tokens so decode does not
recompute the prefix; it grows with context length and concurrent requests.
Most serving-engine complexity is about managing this cache and scheduling
around it.

### Levers a serving engine pulls

- **Continuous batching**: schedule at iteration level, not request level. New
  requests join the running batch each decode step; finished requests leave.
  Removes head-of-line blocking and stragglers.
- **Paged KV cache / PagedAttention**: store KV in fixed-size blocks mapped by
  a page table (virtual-memory style), cutting fragmentation and enabling
  prefix sharing / copy-on-write.
- **Prefix caching**: reuse KV blocks for shared prompt prefixes (system
  prompts, long agent instructions, repeated few-shot blocks).
- **Chunked prefill**: split long prefills so they do not freeze decode
  latency for others.
- **Kernels**: fused attention (FlashAttention), CUDA graphs / compiled graphs,
  fused norm/activation, quantized matmul - all reduce memory traffic or launch
  overhead.
- **Quantization**: weights and optionally KV cache in 8/4-bit; trades memory
  and bandwidth for small quality loss.
- **Speculative decoding / MTP**: draft model proposes k tokens, target verifies
  them in one forward pass; wins when acceptance is high.
- **Parallelism**: tensor parallel (split weights), pipeline parallel (split
  layers), replicas for data parallel.

### Engine landscape in one table

| Engine | Where it runs | Weights | Sweet spot |
|---|---|---|---|
| vLLM (upstream) | Linux + NVIDIA/AMD GPU | HF safetensors (bf16/fp8/quantized) | high-throughput GPU serving: PagedAttention, continuous batching |
| SGLang | Linux GPU | HF | prefix-heavy / structured generation (RadixAttention) |
| TensorRT-LLM | NVIDIA | compiled engines | max NVIDIA perf, less flexible |
| llama.cpp / Ollama / LM Studio | CPU, Metal, consumer GPUs | GGUF | local single-user, easy model distribution (Ollama adds registry/server) |
| MLX / mlx-lm / mlx-vlm | Apple Silicon | MLX safetensors | native unified-memory execution on Macs |
| vllm-mlx | macOS Apple Silicon | MLX safetensors | vLLM-style serving (batching, caches, APIs) on MLX |
| vllm-metal | macOS (Docker Model Runner) | MLX safetensors | vLLM core + Metal plugin, runs natively on host |
| HF Transformers | anywhere | HF safetensors | reference / learning; not a fast serving engine |

### How this folder fits

- `basic_vllm_mlx.py`: "offline" style - one-shot script, no server framework.
- `vllm-mlx serve`: "online" style - long-lived server, batching, caches, HTTP.
- `.safetensors`: storage format only; it never determines the engine.
- Names to keep apart: upstream `vllm` (Linux GPU), `vllm-mlx` (this setup),
  `vllm-metal` (Docker Model Runner's vLLM plugin for Mac).
