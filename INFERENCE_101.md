# Inference 101 - Interview Q&A

Interview-prep notes grounded in what we actually ran in this folder:
Qwen3.5-9B on Apple Silicon (M3 Pro, 18 GB) with vllm-mlx and MLX safetensors,
plus the Ollama `qwen3.5:9b` artifact.

> **Update 2026-12-29:** on this Mac's Ollama 0.40.26, `qwen3.5:9b` is **not**
> GGUF `Q4_K_M`; `ollama show` reports safetensors / `nvfp4` / MLX runner
> (7.6 GB, `runner=mlx`). The Q2 and Q6 GGUF `Q4_K_M` walkthroughs below remain
> useful background for GGUF artifacts, but the per-file Ollama numbers in the
> bullets and Q6 describe the earlier GGUF manifest, not the installed tag
> today. Measured vllm-mlx vs Ollama TTFT/ITL with GuideLLM is in
> [EP_2_INFERENCE_101.md](EP_2_INFERENCE_101.md).

Order starts with Q, K, V and the KV cache - the heart of how an LLM works -
then works outward to quantization, memory, prefill/decode, and serving.

Facts from the artifacts we inspected:

- MLX `mlx-community/Qwen3.5-9B-4bit`: two safetensors shards, 5.350 GB + 0.600 GB
  = 5.95 GB decimal = 5.54 GiB ("~5.6 GB" in GiB).
- Ollama `qwen3.5:9b` registry manifest: LLM blob 5.629 GB + vision projector
  0.922 GB = 6.551 GB decimal ("~6.6 GB").
- Qwen3.5-9B text config: 8.95B LLM params, hidden 4096, 32 layers, 16 attention
  heads, 4 KV heads, head_dim 256, vocab 248320, `full_attention_interval: 4`
  (hybrid: 24 linear-attention layers + 8 full-attention layers), vision tower
  ~456M params BF16. Quantization: MLX affine 4-bit, group size 64.

---

## Code references: where the code actually lives

Every pointer below is a permalink pinned to the exact version installed in
this folder, so line numbers cannot drift when `main` moves. Several things
people credit to "vllm-mlx" actually live in its dependencies - the table says
which repo owns what.

| Repo | Pin | What lives there | Local copy |
|---|---|---|---|
| `waybarrios/vllm-mlx` | tag `v0.7.0` (`b3aa7e0`) | server, batching engine, Qwen3.5 attention patch | `vllm-mlx-src/` |
| `Neywa-Labs/mlx-vlm` | tag `v0.8.6` | Qwen3.5 model classes, `KVCache` / `BatchKVCache` / `ArraysCache` | `.venv/.../site-packages/mlx_vlm/` |
| `ml-explore/mlx-lm` | tag `v0.31.3` | `make_prompt_cache()`, `KVCache` / `ArraysCache` / `BatchKVCache` (LLM side) | `.venv/.../site-packages/mlx_lm/` |
| `ml-explore/mlx` | tag `v0.33.0` | `mx.load()`, safetensors reader, lazy `Load` primitive, `ParallelFileReader` | C++ source only (not in venv) |
| `huggingface/safetensors` | tag `v0.8.0` | safetensors format, mmap / pread backends | `.venv/.../site-packages/safetensors/` |
| `huggingface/transformers` | tag `v5.27.1` | HF `Qwen3_5ForConditionalGeneration` | `.venv/.../site-packages/transformers/` |
| `ggml-org/llama.cpp` | commit `5f85959` | `Q4_K` / `Q6_K` block layouts (Ollama's GGUF path) | not installed here |

Two mix-ups worth correcting out loud in an interview:

- **`Qwen3_5ForConditionalGeneration` is the Hugging Face `transformers` class**
  ([modeling_qwen3_5.py L1816][hf-qwen35]), used on the upstream vLLM/GPU path.
  vllm-mlx on this Mac never loads it: mlx-vlm defines its own `class Model`
  ([qwen3_5.py L48][mlxvlm-qwen35-model]) that wraps `LanguageModel` +
  `VisionModel`.
- **`mmap()` is a `safetensors`-library feature, not an MLX `mx.load()` feature.**
  safetensors' Python `load_file()` defaults to `backend="mmap"`
  ([numpy.py L125-136][st-numpy-loadfile]); MLX 0.33.0 `mx.load()` reads through
  a `ParallelFileReader` using `pread()` and lazy `Load` ops (details in Q3).

Local copies to grep:

```text
vllm-mlx v0.7.0        ~/qwen35-vllm-demo/vllm-mlx-src/vllm_mlx/
mlx-vlm 0.8.6          ~/qwen35-vllm-demo/.venv/lib/python3.12/site-packages/mlx_vlm/
mlx-lm 0.31.3          ~/qwen35-vllm-demo/.venv/lib/python3.12/site-packages/mlx_lm/
safetensors 0.8.0      ~/qwen35-vllm-demo/.venv/lib/python3.12/site-packages/safetensors/
transformers 5.27.1    ~/qwen35-vllm-demo/.venv/lib/python3.12/site-packages/transformers/
```

---

## Q1. What are Q, K, V - and what is a batched KV cache?

### Q, K, V: the heart of attention

Every token's hidden vector `x` is multiplied by three learned weight matrices,
which gives the token three roles:

| Vector | Question it answers | Intuition |
|---|---|---|
| **Query (Q)** | "What am I looking for?" | the search query the token emits |
| **Key (K)** | "What do I contain / how do I match?" | the label the token advertises to later tokens |
| **Value (V)** | "What do I pass on if chosen?" | the payload the token hands over when attended to |

Attention is a soft, differentiable lookup table: Q is the lookup key, K is the
table's keys, V is the stored values. Instead of an exact hash match, the model
computes a similarity score between one token's Q and every visible K, turns the
scores into weights with softmax, and returns the weighted average of the V
vectors. That is how token `i` pulls in context from tokens `j <= i`.

### The math (one head, causal)

```text
Q = X @ W_q        K = X @ W_k        V = X @ W_v        # X: [seq, hidden]
score(i, j) = (Q_i . K_j) / sqrt(head_dim)    for j <= i  (-inf for j > i: causal mask)
weights(i, :) = softmax_j(score(i, :))
out_i = sum_j weights(i, j) * V_j
multi-head: concat(out_1, ..., out_H) @ W_o
```

- The `1 / sqrt(head_dim)` keeps dot products from growing with head width and
  saturating the softmax.
- The causal mask makes token `i` unable to look at future tokens `j > i`.
- Multi-head attention runs `H` independent heads with their own `W_q/k/v`
  slices; the results are concatenated and mixed by `W_o`.

### Qwen3.5-9B concretely

| Item | Value | Code |
|---|---|---|
| hidden size | 4096 | `text_config.hidden_size` |
| query heads | 16 | [language.py L943-982][mlxvlm-qwen35-attn] |
| KV heads | 4 (GQA: 4 query heads share each KV head) | [language.py L956-965][mlxvlm-qwen35-attn] |
| head_dim | 256 | [language.py L943-982][mlxvlm-qwen35-attn] |
| full-attention layers | 8 of 32 (`full_attention_interval: 4`) | [config.py L89][mlxvlm-qwen35-config], [language.py L1257][mlxvlm-qwen35-layer] |

What `Qwen3_5Attention` actually computes ([language.py L943-1024][mlxvlm-qwen35-attn],
helper at [L1026-1105][mlxvlm-qwen35-prepare]):

- `q_proj`: 4096 -> **8192** = 16 query heads x 256 + 4096 **gate**. Qwen3.5 splits
  the `q_proj` output in two: `queries, gate = mx.split(...)`. The gate is not
  attention input - it multiplies the attention output before the output
  projection: `self.o_proj(output * mx.sigmoid(gate))` ([language.py L1021][mlxvlm-qwen35-attn],
  same in the vllm-mlx patched call at [qwen3_5_mllm.py L288-289][vllm-src-patch-call]).
- `k_proj`: 4096 -> **1024** = 4 KV heads x 256. `v_proj`: 4096 -> **1024**.
- `q_norm` and `k_norm` are per-head RMSNorms applied to Q and K (not V) before
  attention; RoPE is then applied to Q and K (not V).
- `o_proj`: 4096 -> 4096.
- **GQA (grouped-query attention):** 16 query heads share 4 KV heads, so K/V
  tensors - and the KV cache - are 4x smaller than plain multi-head would need.
- **Hybrid layers:** a layer is linear attention when
  `(layer_idx + 1) % full_attention_interval != 0`
  ([language.py L1254-1260][mlxvlm-qwen35-layer]), so layers 4, 8, 12, ..., 32
  are full attention and the other 24 are `Qwen3_5GatedDeltaNet` linear
  attention ([language.py L1108][mlxvlm-qwen35-gdn]). That is why
  `make_cache()` returns `ArraysCache` for the 24 linear layers and `KVCache`
  for the 8 full-attention layers ([language.py L2048-2049][mlxvlm-qwen35-makecache]).

### Why the cache stores K and V, not Q

- A new token's **Q** is used once: to attend over the past, then thrown away.
- Every past token's **K and V** are reused by every future token. Without
  caching, generating token T would recompute K/V for all T-1 earlier tokens -
  quadratic work.

The **KV cache** stores those K/V tensors from earlier steps so each decode step
computes Q only for the new token and attends over the cached K/V. Shape per
request per layer: `[num_kv_heads, seq_len, head_dim]` for K and V. For
Qwen3.5-9B only the 8 full-attention layers have a growing KV cache:

```text
per token per layer = 2 (K,V) x 4 kv_heads x 256 head_dim x 2 bytes (fp16) = 4 KiB
8 full-attention layers -> 32 KiB per token
32k-token context -> ~1 GiB of KV cache per sequence
```

The other 24 layers use linear attention with a fixed-size recurrent state
(MLX `ArraysCache`), not a growing KV cache.

### "Batched" KV cache

A serving engine runs B requests in one forward pass. A **batched KV cache**
(MLX `BatchKVCache`, [cache.py L1713-1741][mlxvlm-cache-batchkv]; the same
design in mlx-lm at [cache.py L912-946][mlxlm-cache-batchkv]) holds all B
sequences in one cache object with a leading batch dimension. Each sequence can
have a different history length and is **left-padded** to a common width so the
real tokens line up at the right edge:

```text
prompts:      [1, 3, 5]   [7]   [2, 6, 8, 9]
padded:       [0, 1, 3, 5] [0, 0, 0, 7] [2, 6, 8, 9]
left_padding: [1, 3, 0]
```

In MLX terms ([cache.py L1713-1741][mlxvlm-cache-batchkv]):

- `left_padding = mx.array([1, 3, 0])`.
- `offset = mx.array([-1, -3, 0])` - per-sequence offsets start negative so
  RoPE positions begin at 0 for each sequence's first real token.
- `_idx = 0` - one shared pointer to the padded column width.
- After prefilling 4 columns, `update_and_fetch` adds `keys.shape[2]` to both:
  `offset` becomes `[3, 1, 4]` (the real lengths) and `_idx` becomes 4
  ([cache.py L1743-1766][mlxvlm-cache-updatefetch]).
- `make_mask(N)` calls `create_causal_mask(N, offset=self._idx, left_padding=self.left_padding)`
  ([cache.py L1818-1821][mlxvlm-cache-makemask]); the causal mask is combined
  with `left_padding <= column` ([cache.py L26-45][mlxvlm-cache-mask]) so
  padding positions are never attended.
- `merge()` builds a batch from per-request caches, `extract()` pulls one
  request's cache back out (prefix reuse / preemption), `filter()` drops
  finished rows and shifts out pad columns ([cache.py L1823-1843][mlxvlm-cache-filter],
  [L1889][mlxvlm-cache-extract], [L1905][mlxvlm-cache-merge]).

`BatchKVCache` buffers grow in chunks of `step = 256` columns, not one token at a
time ([cache.py L1713-1714][mlxvlm-cache-batchkv]).

### Why vllm-mlx patches Qwen3.5 attention

vllm-mlx 0.7.0 still installs its Qwen3.5 batching patch when the batch
generator starts ([mllm_batch_generator.py L698-705][vllm-src-mllmgen-init];
patch body [qwen3_5_mllm.py L170-292][vllm-src-patch-call]). The patch docstring
explains the problem ([qwen3_5_mllm.py L10-19][vllm-src-patch-call]): the original
mlx-vlm attention used `cache.offset` as a Python int to compute `kv_seq_len`
and slice the mask (`mask[..., :kv_seq_len]`). A `BatchKVCache.offset` is an
`mx.array` of per-sequence lengths, so that slice raises
`ValueError: Slice indices must be integers`.

The patch replaces `Qwen3_5Attention.__call__` with `_patched_call`:

- `_cache_offset_to_int(cache)` converts the offset array to an int (max) for
  arithmetic/slicing ([qwen3_5_mllm.py L33-45][vllm-src-patch-offset]).
- `_slice_attention_mask()` uses the shared column pointer `_idx + L` (via
  int `_idx`, not the 0-d array) to truncate the mask
  ([qwen3_5_mllm.py L129-143][vllm-src-patch-slice]).
- The real per-item `cache.offset` array is left untouched so
  `cache.update_and_fetch(keys, values)` still records per-sequence lengths
  ([qwen3_5_mllm.py L262-263][vllm-src-patch-call]).
- For left-padded decode it falls back to `cache.make_mask(L)` and passes it
  into `scaled_dot_product_attention` ([qwen3_5_mllm.py L255-290][vllm-src-patch-call]).

Nuance: the installed mlx-vlm 0.8.6 already grew its own `BatchKVCache`-aware
handling (`_prepare_projected_qkv` checks `cache._idx`/`left_padding` at
[language.py L1072-1087][mlxvlm-qwen35-prepare]), but vllm-mlx 0.7.0 installs
its monkey-patch unconditionally anyway and guards with `_batch_patched`.

### Code to read

- [mlx_vlm/models/qwen3_5/language.py L943-1024][mlxvlm-qwen35-attn] -
  `Qwen3_5Attention.__init__` and `__call__` (projections, norms, RoPE, gate)
- [mlx_vlm/models/qwen3_5/language.py L1026-1105][mlxvlm-qwen35-prepare] -
  `_prepare_projected_qkv` (split query/gate, RoPE, mask slice)
- [mlx_vlm/models/qwen3_5/language.py L1254-1260][mlxvlm-qwen35-layer] - hybrid
  layer switch; [L2048-2049][mlxvlm-qwen35-makecache] - `make_cache`
- [mlx_vlm/models/cache.py L1713-1821][mlxvlm-cache-batchkv] - `BatchKVCache`
- [mlx_vlm/models/cache.py L26-45][mlxvlm-cache-mask] - causal + padding mask
- [mlx_lm/models/cache.py L912-946][mlxlm-cache-batchkv] - same `BatchKVCache`
  in mlx-lm
- [vllm_mlx/patches/qwen3_5_mllm.py L1-292][vllm-src-patch-call] - the patch

---

## Q2. What is Q4_K_M in GGUF artifacts?

**30-second answer:** It is llama.cpp's mixed-precision 4-bit quantization recipe
for GGUF weights, not a single uniform data type.

Unpack the name:

- `Q` - quantized.
- `4` - nominal 4 bits per weight.
- `K` - "k-quant": super-block quantization. Weights are grouped into
  super-blocks of 256 values with sub-block scales/mins, which keeps accuracy
  much better than naive per-tensor 4-bit rounding.
- `M` - "medium": a mix. Most tensors use `Q4_K`, while a few sensitive tensors
  (typically attention value projection `attn_v` and FFN down projection
  `ffn_down`) are promoted to `Q6_K`.

Block math:

| Type | Bytes per 256 weights | Effective bits/weight |
|---|---|---|
| `Q4_K` | 144 (fp16 scale + fp16 min + 12B packed 6-bit scales/mins + 128B 4-bit quants) | 4.50 |
| `Q6_K` | 210 (128B 4-bit low + 64B 2-bit high + 16B int8 scales + fp16 scale) | 6.56 |

So `Q4_K_M` is roughly a 4.5-6.5 bits/weight mixture. On the Ollama
Qwen3.5-9B LLM blob: 5.629 GB x 8 / 8.95B params = **~5.03 bits/weight average**.

Related types you may hear: `Q4_K_S` (small, fewer Q6_K promotions), `Q5_K_M`,
`Q6_K`, `Q8_0`, `IQ4_XS` (i-quants).

### Code to read

The block layouts live in llama.cpp `ggml/src/ggml-common.h`, pinned at commit
`5f85959287ca8e7e9bdeff2b03508be33e384010`:

- [ggml-common.h L100][llamacpp-qk] - `#define QK_K 256` (super-block size)
- [ggml-common.h L371][llamacpp-q4k] - `block_q4_K`
- [ggml-common.h L405][llamacpp-q6k] - `block_q6_K`

(vllm-mlx / MLX never reads GGUF - this is the Ollama llama.cpp path only.)

---

## Q3. What does "memory-mappable, no pickle" mean?

### Memory-mappable

A safetensors file is laid out as:

1. 8 bytes: header length (little-endian uint64).
2. JSON header: tensor names -> `{dtype, shape, data_offsets: [start, end]}`.
3. Raw tensor bytes, back to back, at the exact offsets in the header.

Because every tensor is at a known byte offset in the file, you can `mmap()` the
file and hand out array views that point directly into the mapped pages:

- **Lazy loading:** pages are faulted in from disk on first access, not read
  eagerly.
- **Zero copy:** no `read()` into a Python buffer then copy into an array; the
  array's storage points at the mapping.
- **Shared page cache:** several processes (or multiple model instances) mapping
  the same file share the same physical pages in the OS page cache.
- **Instant "load":** mapping is cheap; only touched tensors cost I/O.

### No pickle

Legacy PyTorch checkpoints (`.bin`, older `.pt`) use Python `pickle` (inside a
zip). Unpickling runs Python code to reconstruct objects - a malicious
`__reduce__` in an untrusted checkpoint means **arbitrary code execution**.
Pickle is also Python-version and class-layout fragile.

Safetensors replaces that with a strict JSON header + raw bytes. Loading parses
JSON and validates dtypes/shapes/offsets; there is no executable payload and no
object graph reconstruction. It is simple enough to parse from any language.

Nuance for the interview: "pickle-free" means the weight file itself cannot run
code on load. It does not mean the whole model is safe - running the model still
executes model code and chat templates.

### The nuance: who actually calls `mmap()`?

"Memory-mappable" describes the **format**, and the `safetensors` Python
library does map by default:

- `load_file(..., backend="mmap")` is the default
  ([safetensors/numpy.py L125-136][st-numpy-loadfile]).
- The Rust binding imports `memmap2::{Mmap, MmapOptions}`
  ([bindings/python/src/lib.rs L9][st-lib-mmap]), parses `"mmap"` vs `"pread"`
  backends ([lib.rs L411-426][st-lib-backend]), and maps the file with
  `MmapOptions::new().map_copy_read_only(&file)?`
  ([lib.rs L684][st-lib-mmap-call]).

But **`mx.load()` in MLX 0.33.0 does not use `mmap`.** Follow the path:

1. Python `mx.load(path)` -> `mlx_load_safetensor_helper` ->
   `mx::load_safetensors(file_str, s)`
   ([python/src/load.cpp L186-190][mlx-py-load]).
2. `load_safetensors` parses the 8-byte header length and JSON, validates the
   data offsets, and creates one array per tensor backed by a lazy `Load`
   primitive that stores the reader + byte offset
   ([mlx/io/safetensors.cpp L112-221][mlx-safetensors-load]; lazy arrays at
   L207-212). Nothing is read until the graph is evaluated.
3. For a path, it opens the file with `io::ParallelFileReader`
   ([safetensors.cpp L217-219][mlx-safetensors-load]).
4. `ParallelFileReader` keeps a pool of 4 threads and fills buffers with
   `pread()` ([mlx/io/load.cpp L441][mlx-load-parallel],
   [L518-560][mlx-load-pread]). There are zero matches for `mmap` in MLX
   v0.33.0's `mlx/io/load.cpp`, `mlx/io/safetensors.cpp`, `mlx/io.h`, and
   `mlx/io/load.h`.

So on the MLX path the right words are: **lazy + on-demand reads + OS page
cache**, not mmap. (mlx-vlm's `moe_offload.py` comments at L623 and L662 call
`mx.load()` "mmap, lazy" - that comment does not match MLX 0.33.0's reader; it
still gets the laziness right.)

### The load path for our model, in order

1. vllm-mlx classifies `mlx-community/Qwen3.5-9B-4bit` as an MLLM because
   `Qwen3.5-` / `qwen3_5` is in its MLLM list ([api/utils.py L366-367][vllm-src-mllm-list],
   `is_mllm_model` at [L491][vllm-src-ismllm]). `MLXMultimodalLM.load` then does
   `from mlx_vlm import load` and `load(self.model_name)`
   ([models/mllm.py L1785-1793][vllm-src-mllm-load]).
2. mlx-vlm's `load()` ([utils.py L899][mlxvlm-utils-load]) calls `load_model()`
   ([utils.py L390][mlxvlm-utils-loadmodel]).
3. `get_model_and_args` ([utils.py L273][mlxvlm-utils-getargs]) resolves the
   `qwen3_5` package, with `get_model_type` special-casing it at
   [utils.py L241][mlxvlm-utils-modtype].
4. Each shard (`for index, wf in enumerate(weight_files)` at L479-480) goes
   through `_load_safetensors(wf)`, which is `mx.load(path)`
   ([utils.py L824-830][mlxvlm-utils-loadst]) - the lazy `Load` path above.
5. `model = model_class.Model(model_config)` constructs the network
   ([utils.py L521][mlxvlm-utils-loadmodel]) - mlx-vlm's own `class Model`,
   [qwen3_5.py L48-56][mlxvlm-qwen35-model], not HF's
   `Qwen3_5ForConditionalGeneration`. The `quantization` block from `config.json`
   (`{group_size: 64, bits: 4, mode: "affine"}`) is carried in `model_config`
   (config/quant handling at [utils.py L515-553][mlxvlm-utils-loadmodel]).
6. `model.load_weights(list(weights.items()), strict=strict)`
   ([utils.py L804][mlxvlm-utils-loadweights]) assigns tensors to parameters.
7. `if not lazy: evaluate_model(...)` forces the lazy arrays to materialize
   ([utils.py L816-817][mlxvlm-utils-lazy]).

---

## Q3.1 What are tensors (to a software engineer)?

A tensor is an **n-dimensional typed array** - the same idea as `numpy.ndarray`:

```text
struct Tensor {
  storage: contiguous buffer of dtype (fp16, bf16, fp32, int8, packed uint32...)
  shape:   [dim_0, dim_1, ...]     // rank = number of dims
  strides: how many elements to step per dim
  dtype:   element type
  device:  where it lives (unified memory / GPU / CPU)
}
```

- Rank 0 = scalar, rank 1 = vector (`[4096]`), rank 2 = matrix
  (`[vocab, hidden] = [248320, 4096]`), rank 4 = batch of matrices
  (`[batch, heads, seq, head_dim]`).
- In an LLM, **parameters** (weights/biases) are tensors, and **activations**
  (intermediate values during the forward pass) are tensors.
- Deep learning is mostly tensor ops: `embedding lookup`, linear layer
  `y = x @ W.T + b`, attention `softmax(Q @ K.T / sqrt(d)) @ V`, norms, etc.
- A quantized weight tensor is still a tensor - just with a packed storage dtype
  (e.g. 4-bit values packed into `uint32`) plus scale/bias tensors that the
  quantized-matmul kernel uses to dequantize on the fly.

Why "tensors" and not "arrays"? NumPy is CPU-only and eager; ML tensors add
autograd (for training), arbitrary devices, batching, and accelerator kernels.
For an SDE, "typed n-dimensional array + a math library" is the right mental
model.

---

## Q3.2 "mlx-vlm instantiates classes and loads tensors into unified memory"

Break that sentence into three parts:

1. **Classes:** the model architecture is code - Python classes. On the runnable
   path that is mlx-vlm's `Model` ([qwen3_5.py L48][mlxvlm-qwen35-model]),
   `LanguageModel` ([language.py L1477][mlxvlm-qwen35-langmodel]), the
   `Qwen3_5Model` stack ([language.py L1295][mlxvlm-qwen35-model-call]),
   `Qwen3_5DecoderLayer`, `Qwen3_5Attention`, `Qwen3_5GatedDeltaNet`, plus the
   vision tower. (HF's `Qwen3_5ForConditionalGeneration` at
   [modeling_qwen3_5.py L1816][hf-qwen35] is the upstream-transformers
   equivalent, not what mlx-vlm loads.) Their `__init__` allocates parameter
   tensors with the right shapes/dtypes; their `__call__`/`forward` defines how
   tensors flow. vllm-mlx additionally applies its Qwen3.5 attention
   monkey-patch ([qwen3_5_mllm.py L170-292][vllm-src-patch-call]).
2. **Tensors:** the safetensors shards supply the actual numbers for those
   parameters. Loading = `mx.load()` each shard ([utils.py L824-830][mlxvlm-utils-loadst]),
   then `model.load_weights(...)` ([utils.py L804][mlxvlm-utils-loadweights]) to
   copy/map each named tensor into its parameter slot; `evaluate_model` forces
   the lazy arrays to materialize ([utils.py L816-817][mlxvlm-utils-lazy]).
3. **Unified memory:** on Apple Silicon, CPU and GPU share the same physical
   RAM pool. The GPU does not have separate VRAM; MLX arrays live in unified
   memory and Metal kernels read them directly. Compare a discrete NVIDIA GPU:
   weights usually sit in VRAM and inputs/intermediates get copied over PCIe.
   On Apple Silicon there is no host-to-device copy - one resident copy serves
   both. This is also why a model that fits in RAM + the GPU limit works, and why
   macOS RAM pressure affects inference directly.

---

## Q4. Prefill: `params x prompt_tokens` FLOPs, and what is a FLOP?

**FLOP** = floating-point operation: one floating-point add, multiply, etc.
A multiply-add (`a*b + c`, FMA) is usually counted as 2 FLOPs.
**FLOPs** = amount of work; **FLOP/s** = throughput (hardware speed).
Modern GPUs report TFLOP/s (10^12) or PFLOP/s (10^15).

During prefill the prompt is processed in parallel. Each token passes through
every weight, so a dense model costs, to first order:

```text
FLOPs(prefill) ≈ 2 x N_params x T_prompt
```

The 2 is multiply + add per weight use. The `x N_params x T` is the accepted
back-of-envelope; attention score matmuls add an `O(L x T^2 x d)` term that
matters for long prompts, and non-matmul ops (softmax, norms) add a little.

Example: Qwen3.5-9B has ~8.95B active params. A 1,000-token prompt:

```text
2 x 8.95e9 x 1000 ≈ 1.79e13 FLOPs ≈ 18 TFLOPs
```

Prefill is **compute-bound**: large matrix-matrix multiplies keep the GPU busy.
Its big side effect is filling the **KV cache** for all prompt tokens, plus
producing the first output token (the first logits). Prefill cost explains
**TTFT** (time to first token).

### Code to read (where prefill happens)

- [mllm_batch_generator.py L2132-2185][vllm-src-process-prompts] -
  `MLLMBatchGenerator._process_prompts()`: preprocess each request, run vision
  encoding per request with its own caches, then text prefill, then merge.
- [mllm_batch_generator.py L1725][vllm-src-chunked-prefill] -
  `_run_chunked_text_prefill()` (long prompts split into chunks so one prefill
  does not freeze decode for everyone).
- [mllm_batch_generator.py L1889][vllm-src-vision-encoding] -
  `_run_vision_encoding()` (per-request, images only).
- [language.py L1312][mlxvlm-qwen35-model-call] - `Qwen3_5Model.__call__`, the
  transformer stack the prefill pass actually executes.

---

## Q5. Decode: what does "one forward pass per token" mean?

Generation is autoregressive: each token depends on all previous tokens.

```text
prefill(prompt) -> first logits -> sample token_1
for t = 2..max_tokens:
    forward(token_{t-1}, KV cache) -> logits -> sample token_t
    append token_{t-1}'s K,V to KV cache
    stop if EOS / stop string / max_tokens
```

"One forward pass per token" means each decode step runs the entire model
(embedding -> 32 transformer layers -> lm_head) for **one new token per
sequence**, reading all the weights, using the cached K/V for context. For
batch size 1 those matmuls are matrix-vector products, so the GPU is mostly
waiting on memory bandwidth - decode is **memory-bandwidth-bound**.

That is also why decoding one token has a hard floor:

```text
time per decode step >= weight_bytes / memory_bandwidth
```

Speculative decoding is the exception that produces >1 token per target-model
forward pass (a draft model proposes, the target verifies in one pass).

### Code to read

- [mllm_batch_generator.py L2634-2715][vllm-src-step] - `MLLMBatchGenerator._step()`:
  takes `input_tokens` (`[batch, 1]`), calls the language model with the
  `BatchKVCache`, then applies per-request logits processors and samplers. Note
  the comment: decode calls the language model only (not the full VLM), with
  per-request MRoPE `rope_deltas` passed at every step.
- [mllm_batch_generator.py L593-630][vllm-src-mllmgen] - class docstring: vision
  encoding once per request, then "language model with BatchKVCache for batched
  generation".

---

## Q6. How is a 4-bit 9B model 5.6 GB, vs 6.6 GB in Ollama's GGUF blocks?

For the MLX file on disk: **5.350 GB + 0.600 GB = 5.95 GB decimal = 5.54 GiB**.

Back-of-envelope for MLX (`group_size: 64`, affine 4-bit):

```text
Naive 4 bits per param:        8.95e9 x 0.5 bytes  = 4.48 GB   (misses overhead)
MLX affine group of 64:        64 weights x 4 bits  = 32 bytes
                               + fp16 scale        =  2 bytes
                               + fp16 bias         =  2 bytes
                               = 36 bytes / 64 weights = 4.5 bits/weight
LLM weights:                   8.95e9 x 4.5/8     = 5.03 GB
Vision tower, not quantized:   0.456e9 x 2 bytes   = 0.91 GB (BF16)
Total:                         5.03 + 0.91        ≈ 5.95 GB decimal (5.54 GiB)
```

Small extras (norms/biases in fp16, tokenizer 20 MB, metadata) account for the
rest. Notice: the "4-bit" label is nominal - scales/biases add 0.5 bit/weight,
and the BF16 vision tower adds ~0.9 GB. Unit confusion matters too: 5.95 GB
(decimal, what Hugging Face shows) = 5.54 GiB (what `ls -lh`/`du` show), hence
the "~5.6 GB" figure.

Config behind those numbers: `config.json` has
`"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}`; mlx-vlm
carries that block in `model_config` when building the model
([utils.py L515-553][mlxvlm-utils-loadmodel]).

For Ollama's Q4_K_M (registry manifest):

```text
LLM blob (Q4_K_M)  = 5.629 GB decimal  -> 5.03 bits/weight average
Vision projector   = 0.922 GB decimal  (BF16 CLIP)
Total              = 6.551 GB decimal  ("~6.6 GB")
```

Why the GGUF LLM blob is slightly bigger than the MLX LLM part (5.63 vs 5.03 GB):

- k-quant blocks carry extra per-block overhead: fp16 super-block scale + min,
  packed 6-bit sub-block scales/mins ([ggml-common.h L371][llamacpp-q4k]).
- Q4_K_M intentionally promotes some tensors (e.g. `attn_v`, `ffn_down`) to
  Q6_K (6.56 bits/weight, [ggml-common.h L405][llamacpp-q6k]), raising the
  average to ~5.03 bits/weight instead of 4.5.
- Unquantized norms/embeddings/output layers add a bit.
- Different quantization algorithms -> not just different bit counts: MLX
  affine 4-bit vs ggml k-quants produce different weights and different
  accuracy/speed.

Both land in the same ballpark (~6 GB), which is why both fit in a 16-18 GB
unified-memory Mac with room for KV cache and apps.

---

## Q7. "Batching amortizes that weight read, which is why serving engines exist."

During decode, each step must read ~all weights (5.6 GB) to produce one token
per sequence. With batch size 1 on an M3 Pro (~150 GB/s memory bandwidth):

```text
ideal step time >= 5.6 GB / 150 GB/s ≈ 37 ms -> ~27 tok/s ceiling
```

The GPU compute units are mostly idle waiting on weight traffic. Now batch B
sequences in one forward pass:

- Weights are still read **once** per step, but multiplied against B token
  vectors: matrix-vector becomes matrix-matrix (better arithmetic intensity).
- That one weight read produces B tokens (one per sequence).
- Ideal aggregate throughput scales with B: ~27 x B tok/s (B=8 -> ~216 tok/s
  ceiling) until compute, KV-cache reads, or scheduling become the bottleneck.

Nuance worth saying in an interview: as context grows, KV-cache reads add to
memory traffic. With GQA (4 KV heads) and 8 full-attention layers, Qwen3.5-9B
needs ~32 KiB of KV per token. At 32k context that is ~1 GiB per sequence,
which is why KV-cache quantization, paged KV cache, prefix sharing and GQA
exist.

**Why serving engines exist:** with batch size 1, most of the hardware is
wasted, and real traffic is concurrent, asynchronous, and has shared prompt
prefixes. A serving engine (vLLM, vllm-mlx, SGLang, ...) adds:

- **Continuous batching**: schedule per decode iteration, not per request;
  new requests join the running batch each step, finished ones leave. No
  waiting for the slowest request in a static batch.
- **Paged KV cache / PagedAttention**: KV blocks allocated like virtual-memory
  pages via a block table; avoids preallocating max sequence length per request
  and reduces fragmentation.
- **Prefix caching**: share KV blocks for common prefixes (system prompts,
  agent scaffolding).
- **Chunked prefill and scheduling**: stop a long prefill from freezing decode
  latency for everyone; trade throughput vs TTFT/TPOT.
- **Sampling, tokenization, streaming, APIs, metrics, continuous batching
  policies** needed to run a real service.

That is the gap between `basic_vllm_mlx.py` (offline, one-shot, effectively
batch 1) and `vllm-mlx serve --continuous-batching` (online serving).

### Code to read (vllm-mlx 0.7.0)

- [server.py L1810-1840][vllm-src-server-build] - `_build_engine()`: returns
  `BatchedEngine(...)` when `use_batching` is true, otherwise `SimpleEngine(...)`.
- [server.py L8513-8516][vllm-src-flag] - `--continuous-batching` flag
  (`action="store_true"`); `use_batching=args.continuous_batching` is passed at
  [server.py L8439][vllm-src-flag-pass]. The CLI help says the quiet part:
  "Enable continuous batching for multiple concurrent users (slower for single
  user)" ([cli.py L1353-1355][vllm-src-cli-flag]).
  That is why our verified run, started without the flag, reported
  `engine_type: "simple"` in `/health`.
- [engine/batched.py L1-14][vllm-src-batched-engine], [class `BatchedEngine`
  at L172][vllm-src-batched-engine-class] - routes MLLM requests through
  `MLLMScheduler` / `MLLMBatchGenerator`.
- [mllm_batch_generator.py L593-630][vllm-src-mllmgen] - `MLLMBatchGenerator`,
  the continuous batching loop for multimodal requests.
- [mllm_batch_generator.py L2566-2576][vllm-src-merge] - per-request caches
  merged into batched caches (`per_request_caches[0][layer_idx].merge(...)`;
  in mlx-vlm, `KVCache.merge` returns `BatchKVCache.merge(caches)` at
  [cache.py L634-635][mlxvlm-cache-kvmerge] and `ArraysCache.merge` stacks the
  recurrent states at [cache.py L1455-1490][mlxvlm-cache-arraysmerge]).
- [paged_cache.py L493][vllm-src-paged] - `PagedCacheManager`.
- [prefix_cache.py L86][vllm-src-prefix] and [L418][vllm-src-prefix-block] -
  `PrefixCacheManager`, `BlockAwarePrefixCache`.
- [utils/mamba_cache.py L107-160][vllm-src-mamba] - `patch_mlx_lm_for_mamba` /
  `to_batch_cache` (LLM-side conversion `KVCache` -> `BatchKVCache(left_padding)`,
  `ArraysCache` gets `left_padding`; not the path our MLLM requests use).
- [mlx_lm/models/cache.py L15-39][mlxlm-make-prompt-cache] - `make_prompt_cache`
  defers to the model's own `make_cache()`.

---

## Quick-fire cheat sheet

| Question | One-liner |
|---|---|
| Q, K, V | Query = what I'm looking for; Key = what I offer; Value = what I pass on if attended to |
| Attention | `softmax(Q K^T / sqrt(d)) V` per head, causal mask, heads concatenated then `W_o` |
| GQA | 16 query heads share 4 KV heads here -> 4x smaller K/V and KV cache |
| Hybrid layers | `full_attention_interval: 4`: 24 linear-attention (GatedDeltaNet, fixed state) + 8 full-attention layers |
| KV cache | Cached K/V per layer per sequence: `[kv_heads, seq, head_dim]`; ~32 KiB/token here |
| Why cache K/V not Q | Q is used once; past K/V are reused by every future token |
| Batched KV cache | One cache for B sequences, left-padded, per-sequence `offset` array (`mx.array`) + causal/padding mask |
| `.safetensors` | Tensor container format (JSON header + raw bytes); not an engine |
| GGUF | llama.cpp's single-file model container (tensors + tokenizer + template + metadata) |
| `Q4_K_M` | k-quant 4-bit super-block mix; some tensors bumped to Q6_K; ~5.0 bits/weight average |
| MLX 4-bit | Affine 4-bit per group of 64; 4.5 bits/weight incl. scale+bias; vision tower BF16 |
| Memory-mappable | Format supports offsets -> mmap (safetensors lib's default); MLX `mx.load` is lazy + `pread`, not mmap |
| No pickle | No executable object graph on load; avoids pickle's arbitrary-code-execution risk |
| Tensor | Typed n-dimensional array: buffer + shape + strides + dtype + device |
| FLOP | One floating-point op; FMA = 2; prefill ≈ 2 x N x T FLOPs |
| Prefill | Parallel prompt pass; compute-bound; fills KV cache; determines TTFT |
| Decode | One forward pass per generated token using KV cache; memory-bandwidth-bound |
| Why patch Qwen3.5 attention | `BatchKVCache.offset` is an `mx.array`; patch converts it to int for mask slicing, keeps array for `update_and_fetch` |
| Batching win | One weight read serves B tokens; aggregate throughput scales ~B until other limits |

---

## Reference links (pinned)

### vllm-mlx `v0.7.0` (`waybarrios/vllm-mlx` @ `b3aa7e06451daf81b11077bdf59036404d582929`)

[vllm-src-mllm-list]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/api/utils.py#L366-L367
[vllm-src-ismllm]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/api/utils.py#L491
[vllm-src-mllm-load]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/models/mllm.py#L1785-L1793
[vllm-src-patch-offset]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/patches/qwen3_5_mllm.py#L33-L45
[vllm-src-patch-slice]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/patches/qwen3_5_mllm.py#L129-L143
[vllm-src-patch-call]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/patches/qwen3_5_mllm.py#L1-L292
[vllm-src-mllmgen]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L593-L630
[vllm-src-mllmgen-init]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L698-L705
[vllm-src-process-prompts]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L2132-L2185
[vllm-src-chunked-prefill]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L1725
[vllm-src-vision-encoding]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L1889
[vllm-src-merge]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L2566-L2576
[vllm-src-step]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/mllm_batch_generator.py#L2634-L2715
[vllm-src-batched-engine]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/engine/batched.py#L1-L14
[vllm-src-batched-engine-class]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/engine/batched.py#L172
[vllm-src-server-build]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/server.py#L1810-L1840
[vllm-src-flag]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/server.py#L8513-L8516
[vllm-src-flag-pass]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/server.py#L8439
[vllm-src-cli-flag]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/cli.py#L1353-L1355
[vllm-src-paged]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/paged_cache.py#L493
[vllm-src-prefix]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/prefix_cache.py#L86
[vllm-src-prefix-block]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/prefix_cache.py#L418
[vllm-src-mamba]: https://github.com/waybarrios/vllm-mlx/blob/b3aa7e06451daf81b11077bdf59036404d582929/vllm_mlx/utils/mamba_cache.py#L107-L160

### mlx-vlm `v0.8.6` (`Neywa-Labs/mlx-vlm`)

[mlxvlm-qwen35-attn]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L943-L1024
[mlxvlm-qwen35-prepare]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L1026-L1105
[mlxvlm-qwen35-gdn]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L1108
[mlxvlm-qwen35-layer]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L1254-L1260
[mlxvlm-qwen35-model-call]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L1312
[mlxvlm-qwen35-langmodel]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L1477
[mlxvlm-qwen35-makecache]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/language.py#L2048-L2049
[mlxvlm-qwen35-model]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/qwen3_5.py#L48-L56
[mlxvlm-qwen35-config]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/qwen3_5/config.py#L89
[mlxvlm-cache-mask]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L26-L45
[mlxvlm-cache-kvmerge]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L634-L635
[mlxvlm-cache-arraysmerge]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1455-L1490
[mlxvlm-cache-batchkv]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1713-L1741
[mlxvlm-cache-updatefetch]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1743-L1766
[mlxvlm-cache-makemask]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1818-L1821
[mlxvlm-cache-filter]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1823-L1843
[mlxvlm-cache-extract]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1889
[mlxvlm-cache-merge]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py#L1905
[mlxvlm-utils-modtype]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L241
[mlxvlm-utils-getargs]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L273
[mlxvlm-utils-loadmodel]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L390-L553
[mlxvlm-utils-loadweights]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L804
[mlxvlm-utils-lazy]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L816-L817
[mlxvlm-utils-loadst]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L824-L830
[mlxvlm-utils-load]: https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/utils.py#L899

### mlx-lm `v0.31.3` (`ml-explore/mlx-lm`)

[mlxlm-make-prompt-cache]: https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/cache.py#L15-L39
[mlxlm-cache-batchkv]: https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/cache.py#L912-L946

### MLX `v0.33.0` (`ml-explore/mlx`)

[mlx-py-load]: https://github.com/ml-explore/mlx/blob/v0.33.0/python/src/load.cpp#L186-L190
[mlx-safetensors-load]: https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/io/safetensors.cpp#L112-L221
[mlx-load-parallel]: https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/io/load.cpp#L441
[mlx-load-pread]: https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/io/load.cpp#L518-L560

### safetensors `v0.8.0` (`huggingface/safetensors`)

[st-numpy-loadfile]: https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/py_src/safetensors/numpy.py#L125-L136
[st-lib-mmap]: https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/src/lib.rs#L9
[st-lib-backend]: https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/src/lib.rs#L411-L426
[st-lib-mmap-call]: https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/src/lib.rs#L684

### transformers `v5.27.1` (`huggingface/transformers`)

[hf-qwen35]: https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1816

### llama.cpp (`ggml-org/llama.cpp` @ `5f85959287ca8e7e9bdeff2b03508be33e384010`)

[llamacpp-qk]: https://github.com/ggml-org/llama.cpp/blob/5f85959287ca8e7e9bdeff2b03508be33e384010/ggml/src/ggml-common.h#L100
[llamacpp-q4k]: https://github.com/ggml-org/llama.cpp/blob/5f85959287ca8e7e9bdeff2b03508be33e384010/ggml/src/ggml-common.h#L371
[llamacpp-q6k]: https://github.com/ggml-org/llama.cpp/blob/5f85959287ca8e7e9bdeff2b03508be33e384010/ggml/src/ggml-common.h#L405
