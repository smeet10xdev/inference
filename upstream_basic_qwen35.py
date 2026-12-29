# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm v0.36.0 examples/basic/offline_inference/basic.py
#
# This version runs on upstream vLLM (Linux + NVIDIA/AMD GPU), NOT on macOS.
# The only real change from upstream is the model: facebook/opt-125m ->
# Qwen/Qwen3.5-9B. Qwen3.5-9B is natively multimodal (Qwen3_5ForConditionalGeneration)
# and vLLM 0.36.0 supports that architecture.
#
#   # on a Linux GPU machine with a CUDA toolkit and >= 24 GB VRAM:
#   python -m venv .venv && source .venv/bin/activate
#   pip install vllm==0.36.0
#   python upstream_basic_qwen35.py

from vllm import LLM, SamplingParams

# Sample prompts (same as upstream basic.py).
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=64)


def main():
    # Create an LLM. Qwen3.5-9B in bf16 is ~18 GB of weights before KV cache,
    # so cap the context and let vLLM use the rest of GPU memory.
    llm = LLM(
        model="Qwen/Qwen3.5-9B",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )
    # Generate texts from the prompts.
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
