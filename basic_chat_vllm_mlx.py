"""basic.py prompts via vllm-mlx's OpenAI-compatible CHAT endpoint.

Qwen3.5-9B is a chat/instruction model and thinks by default. The raw
`/v1/completions` endpoint used by basic_vllm_mlx.py feeds the prompts verbatim,
without the chat template, so the output can include  thinking text. For normal
use, send messages through /v1/chat/completions and turn thinking off when you
only want the final answer.

Start the server in another terminal first:

    .venv/bin/vllm-mlx serve mlx-community/Qwen3.5-9B-4bit --host 127.0.0.1 --port 8000

Then run:

    .venv/bin/python basic_chat_vllm_mlx.py
"""

import os

from openai import OpenAI

# Override these when the script runs somewhere other than this Mac, e.g. in a
# Docker container: OPENAI_BASE_URL=http://host.docker.internal:8000/v1
BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("MODEL", "mlx-community/Qwen3.5-9B-4bit")

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]


def main():
    client = OpenAI(base_url=BASE_URL, api_key="not-needed")

    print("\nGenerated Outputs:\n" + "-" * 60)
    for prompt in prompts:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            top_p=0.95,
            max_tokens=64,
            # Qwen3.5 chat-template switch: skip the hidden reasoning block.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        generated_text = response.choices[0].message.content
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
