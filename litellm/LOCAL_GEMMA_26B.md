# LOCAL GEMMA 4 26B-A4B IT — TurboFieldfare + LiteLLM

This document explains how to run Gemma 4 26B‑A4B locally on Apple Silicon using **TurboFieldfare** (Swift + Metal) and how to expose it via **LiteLLM** proxy so any OpenAI‑compatible client can call it.

---

## 1. TurboFieldfare (Swift native inference)

| Step | Command |
|------|---------|
| **Download / install model** | `swift run -c release TurboFieldfareRepack --output scratch/gemma4.gturbo` |
| **Build the release player** | `swift build -c release --product TurboFieldfareServer` |
| **Start the loopback server** | `.build/release/TurboFieldfareServer --model scratch/gemma4.gturbo --port 10000 --max-context 16384` |
| **Health check** | `curl http://127.0.0.1:10000/health` → `{"status":"ok"}` |
| **List models** | `curl http://127.0.0.1:10000/v1/models` → lists `gemma-4-26b-a4b-it` |
| **Sanity chat** | ```bash curl -sS http://127.0.0.1:10000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Reply with exactly READY."}],"temperature":0,"max_completion_tokens":16}'``` → `"READY."` |

**Memory footprint** (at `--max-context 16384`): ~3.5‑4.5 GiB unified memory (common weights ~1.35 GiB + FP16 KV cache ~1.2 GiB at 16K + expert‑cache capacity ~1.5 GiB + scratch ~18 MiB). Your 16 GB Mac has ample room.

**Exit / cleanup**: Control‑C kills the server; the `.gturbo` directory is reusable.

---

## 2. LiteLLM proxy (Python‑based OpenAI‑compatible gateway)

### 2.1. Set up an isolated environment

```bash
# 1️⃣  Create the folder (once)
mkdir -p ~/litellm
cd ~/litellm

# 2️⃣  Create a venv with uv
uv venv .venv               # → .venv/ created
source .venv/bin/activate   # → activate the env

# 3️⃣  Install litellm with proxy extras
uv pip install 'litellm[proxy]'
# verify
python -c "import litellm; print('litellm loaded OK')"
```

### 2.2. Export environment variables (proxy auth / upstream key)

```bash
# "export anything" is a placeholder – replace with your real vars
export LITELM_ANYTHING=1          # (any name you like; litellm ignores unknown vars)
export OPENAI_API_KEY=sk-1234    # key sent to the proxy (any string works for local loopback)
```

> *The proxy does not require a real OpenAI key when running loopback only; any value is accepted.*

### 2.3. Start the LiteLLM proxy pointing at TurboFieldfare

```bash
# The `--model` flag sets the model alias visible to callers.
# `--api_base` points at the TurboFieldfare server (port 10000 here).
litellm \
  --model openai/gemma-4-26b-a4b-it \
  --api_base http://0.0.0.0:10000/v1
```

**Expected output**:

```
INFO: LiteLLM Proxy running on http://0.0.0.0:4000
```

*The proxy defaults to port 4000; the `--api_base` value tells it where to forward requests.*

### 2.4. Test the proxy from any OpenAI‑compatible client

```bash
# Using curl (or the OpenAI Python SDK with base_url + api_key)
curl -sS http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai/gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Reply with exactly READY."}],"temperature":0,"max_completion_tokens":16}'
```

Result:

```json
{"usage":{"total_tokens":21,"prompt_tokens":18,"completion_tokens":3,"prompt_tokens_details":{}}, "choices":[{"index":0,"finish_reason":"stop","message":{"content":"READY.","role":"assistant"}}],"id":"chatcmpl-...","model":"gemma-4-26b-a4b-it","object":"chat.completion","created":1787470505}
```

*Or via the Python SDK:*

```python
from openai import OpenAI
client = OpenAI(api_key="anything", base_url="http://127.0.0.1:4000")
resp = client.chat.completions.create(
    model="openai/gemma-4-26b-a4b-it",
    messages=[{"role":"user","content":"Reply with exactly READY."}],
    temperature=0,
    max_completion_tokens=16,
)
print(resp.choices[0].message.content)   # → READY.
```

---

## 3. Combining both worlds

| Component | Role | How it connects |
|-----------|------|-----------------|
| **TurboFieldfare** | Native Swift + Metal inference on Apple Silicon | Exposes a local Chat Completions API on `127.0.0.1:10000` |
| **LiteLLM proxy** | Python wrapper that makes any model look like OpenAI | Listens on `0.0.0.0:4000` and forwards `/v1/chat/completions` to the TurboFieldfare URL (`--api_base http://0.0.0.0:10000/v1`) |
| **Client (curl / Python / any SDK)** | Sends a normal OpenAI‑style request | Points at `http://127.0.0.1:4000` with `api_key="anything"` and `model="openai/gemma-4-26b-a4b-it"` |

**Typical workflow**

1. Start TurboFieldfare server (one‑time or after model download).
2. Start LiteLLM proxy in a separate terminal (it keeps the model loading state in sync).
3. Use your favourite OpenAI‑compatible client (Python `openai`, `litellm`, `langchain`, `curl`, etc.) pointing at `http://127.0.0.1:4000`.
4. Generation proceeds through TurboFieldfare’s Metal runtime; you get the same token output as the native Swift CLI, but through the broader OpenAI ecosystem.

---

## 4. Quick‑start cheat sheet

```bash
# --- TurboFieldfare ---
swift run -c release TurboFieldfareRepack --output scratch/gemma4.gturbo
.build/release/TurboFieldfareServer --model scratch/gemma4.gturbo --port 10000 --max-context 16384 &

# --- LiteLLM ---
cd ~/litellm
source .venv/bin/activate
uv pip install 'litellm[proxy]'
export LITELM_ANYTHING=1
export OPENAI_API_KEY=sk-test   # optional for local loopback

# If you want the proxy to forward chat completions to TurboFieldfare,
# the easiest way is to run it on the host network so that
# http://127.0.0.1:10000 is reachable directly:
#   network_mode: "host"   (add to docker-compose.yml litellm service)
litellm --model openai/gemma-4-26b-a4b-it --api_base http://0.0.0.0:10000/v1 &

# --- Test ---
curl -sS http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai/gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Say hello."}],"temperature":0.2}'
```
--- 


## 5. Podman‑Compose with PostgreSQL 16 (optional full‑featured gateway)

If you want the LiteLLM proxy to persist model metadata, provider keys, and spend‑logs, you can run it with a PostgreSQL 16 backend via Podman‑Compose.

### 5.1 Compose file

The file `docker-compose.yml` (already placed in this folder) defines two services. The LiteLLM model is declared in `config.yaml` and mounted into the container so it is visible in the admin UI:

```yaml
# config.yaml
model_list:
  - model_name: gemma-4-26b-a4b-it
    litellm_params:
      model: openai/gemma-4-26b-a4b-it
      api_base: http://host.docker.internal:10000/v1
      api_key: sk-1234

litellm_settings:
  set_verbose: false

general_settings:
  store_model_in_db: true
  store_prompts_in_spend_logs: true
```

```yaml
version: "3.8"

services:
  db:
    image: docker.io/library/postgres:16
    restart: unless-stopped
    environment:
      POSTGRES_DB: litellm
      POSTGRES_USER: litellm
      POSTGRES_PASSWORD: dbpassword9090
    volumes:
      - postgres-data:/var/lib/postgresql/data
    ports:
      - "5444:5432"          # optional – only if you want to query PG directly

  litellm:
    image: ghcr.io/berriai/litellm:latest
    restart: unless-stopped
    depends_on:
      - db
    environment:
      OPENAI_API_KEY: sk-1234          # any string works for loopback
      LITELLM_MASTER_KEY: sk-1234      # required for the admin UI
      DATABASE_URL: "postgresql://litellm:dbpassword9090@db:5432/litellm"
      LITELLM_SKIP_DB: "false"
    volumes:
      - ./config.yaml:/app/config.yaml
    ports:
      - "4000:4000"               # host → container OpenAI‑compatible API
    command: >
      --config /app/config.yaml

volumes:
  postgres-data:
    driver: local
```

### 5.2 Start the stack

```bash
# From the litellm folder (already has docker-compose.yml)
export PATH="/Users/smeet.kothari/Library/Python/3.9/bin:$PATH"
podman-compose up -d
```

Verify both containers are up:

```bash
podman-compose ps
# → litellm_db_1   Up (postgres)
#    litellm_litellm_1   Up (gateway)
```

### 5.3 Health‑check / basic API calls

| Endpoint | Command | Expected result |
|---|---|---|
| **List models** | `curl -sS http://127.0.0.1:4000/v1/models -H 'Authorization: Bearer sk-1234'` | `{"data":[{"id":"openai/gemma-4-26b-a4b-it",...}],"object":"list"}` |
| **Chat completion** *(requires the host network tip below)* | `curl -sS http://127.0.0.1:4000/v1/chat/completions -H 'Content-Type: application/json' -H 'Authorization: Bearer sk-1234' -d '{"model":"openai/gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Reply with exactly READY."}],"temperature":0,"max_completion_tokens":16}'` | `{"choices":[{"index":0,"finish_reason":"stop","message":{"content":"READY.","role":"assistant"}}],"id":"chatcmpl-...","model":"gemma-4-26b-a4b-it","object":"chat.completion","created":1787470505}` |

### 5.4 Make the upstream TurboFieldfare reachable

The proxy forwards requests to `http://host.docker.internal:10000` (defined in `config.yaml`), but inside Podman `host.docker.internal` does **not** resolve to the macOS host, so chat completions may get a “Connection error”. Two work‑arounds:

1. **Run LiteLLM on the host network** – add `network_mode: "host"` to the `litellm` service in `docker-compose.yml` and redeploy:

   ```yaml
   litellm:
     network_mode: "host"
     # ... rest stays the same
   ```

   With host networking the container shares the macOS network stack, so `http://127.0.0.1:10000` works directly.

2. **Alternatively**, expose the TurboFieldfare server on a bridge IP and change `api_base` in `config.yaml` to that IP (e.g. `http://172.20.0.1:10000`).

### 5.5 Shut down

```bash
podman-compose down      # stops & removes containers (keeps volumes)
```

---

**Enjoy local Gemma 4 26B‑A4B inference with the full OpenAI‑compatible tooling you already know!**