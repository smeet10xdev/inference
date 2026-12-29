"""vLLM's examples/basic/offline_inference/basic.py recipe, adapted to Apple Silicon.

Upstream vLLM's basic.py does:

    from vllm import LLM, SamplingParams
    llm = LLM(model="facebook/opt-125m")
    outputs = llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95))

vllm-mlx does not expose a `vllm.LLM` drop-in. It runs an MLX engine and
serves an OpenAI-compatible HTTP API at http://127.0.0.1:8000/v1.

Start the server in another terminal first:

    .venv/bin/vllm-mlx serve mlx-community/Qwen3.5-9B-4bit --host 127.0.0.1 --port 8000

Then run this script with the same virtualenv:

    .venv/bin/python basic_vllm_mlx.py
"""

import os

from openai import OpenAI

# Override these when the script runs somewhere other than this Mac, e.g. in a
# Docker container: OPENAI_BASE_URL=http://host.docker.internal:8000/v1
BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("MODEL", "mlx-community/Qwen3.5-9B-4bit")

# Same prompts as vLLM v0.36.0 examples/basic/offline_inference/basic.py
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# SamplingParams(temperature=0.8, top_p=0.95) -> OpenAI-compatible request fields.
# max_tokens caps the run so the Qwen model does not ramble (server default is 32768).
sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_tokens": 64}


def main():
    # The server plays the role of `llm`. No model is loaded in this process.
    client = OpenAI(base_url=BASE_URL, api_key="not-needed")

    # One request with a prompt list, analogous to llm.generate(prompts, sampling_params).
    # (The OpenAI SDK may print a DeprecationWarning for its legacy completions helper;
    # the endpoint is supported by vllm-mlx and the warning is harmless.)
    completion = client.completions.create(
        model=MODEL, prompt=prompts, **sampling_params
    )

    print("\nGenerated Outputs:\n" + "-" * 60)
    for prompt, choice in zip(prompts, completion.choices):
        generated_text = choice.text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
