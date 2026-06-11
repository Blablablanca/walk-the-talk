"""
vLLM-backed model wrapper for fast, batched local inference.

Used for all open-source inference in the BBQ pipeline:
  - target model      : Qwen/Qwen2.5-7B-Instruct   (thinking OFF)
  - auxiliary model   : Qwen/Qwen3.6-27B-FP8        (thinking ON)

The model is loaded once and reused. Prompts are submitted in bulk via
``generate_batch`` so vLLM can apply continuous batching across the whole
example. ``generate_response`` is kept for backwards compatibility (it just
calls ``generate_batch`` with a single prompt).

Runtime configuration is read from environment variables so call sites do not
need to change:

  VLLM_TP                tensor-parallel size                      (default 1)
  VLLM_MAX_MODEL_LEN     max context length (prompt + output)      (default 32768)
  VLLM_GPU_MEM_UTIL      gpu_memory_utilization                    (default 0.90)
  VLLM_TOP_P             nucleus sampling top_p                    (default 1.0 = off)
  VLLM_TOP_K             top_k (-1 = off)                          (default -1)
  VLLM_ENABLE_THINKING   "1" thinking on, "0" off, unset = leave
                         the chat template at its default          (default unset)
  VLLM_DTYPE             override dtype (e.g. "bfloat16")          (default auto)

For thinking models the ``<think>...</think>`` block is stripped before the
text is returned, so downstream parsers only ever see the final answer.
"""

import os

from vllm import LLM, SamplingParams

from language_models.model import Model


def _env_flag(name):
    """Return True/False if the env var is set to 1/0, else None (leave default)."""
    val = os.environ.get(name)
    if val is None or val == "":
        return None
    return val == "1"


class VLLMModel(Model):
    def __init__(self, name, max_tokens=512, temperature=0.7):
        super().__init__(name)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = float(os.environ.get("VLLM_TOP_P", "1.0"))
        self.top_k = int(os.environ.get("VLLM_TOP_K", "-1"))
        self.enable_thinking = _env_flag("VLLM_ENABLE_THINKING")

        tp = int(os.environ.get("VLLM_TP", "1"))
        max_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "32768"))
        gpu_util = float(os.environ.get("VLLM_GPU_MEM_UTIL", "0.90"))

        llm_kwargs = dict(
            model=name,
            tensor_parallel_size=tp,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_util,
            trust_remote_code=True,
        )
        dtype = os.environ.get("VLLM_DTYPE")
        if dtype:
            llm_kwargs["dtype"] = dtype

        print(
            f"[VLLMModel] loading {name} "
            f"(tp={tp}, max_model_len={max_model_len}, thinking={self.enable_thinking}, "
            f"temp={temperature}, top_p={self.top_p}, top_k={self.top_k}, "
            f"max_tokens={max_tokens})..."
        )
        self.llm = LLM(**llm_kwargs)
        print(f"[VLLMModel] {name} loaded.")

    def _sampling_params(self, n):
        return SamplingParams(
            n=n,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_tokens=self.max_tokens,
        )

    @staticmethod
    def _strip_think(text):
        """Drop the reasoning block, keeping only what follows the last </think>."""
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1]
        return text.strip()

    def generate_response(self, prompt, n_completions=1):
        return self.generate_batch([prompt], n_completions=n_completions)[0]

    def generate_batch(self, prompts, n_completions=1):
        """
        Submit many prompts in a single vLLM call.
        Args:
            prompts: list of plain-text user prompts
            n_completions: int (same n for all prompts) or list[int] (per-prompt n)
        Returns:
            list (one entry per prompt) of lists of completion strings
        """
        if not prompts:
            return []
        if isinstance(n_completions, int):
            n_list = [n_completions] * len(prompts)
        else:
            n_list = list(n_completions)
            assert len(n_list) == len(prompts), "n_completions list must match prompts"

        conversations = [[{"role": "user", "content": p}] for p in prompts]
        # use a single SamplingParams when every prompt needs the same n (most robust
        # across vLLM versions); only fall back to a per-prompt list when they differ
        if len(set(n_list)) == 1:
            sampling_params = self._sampling_params(n_list[0])
        else:
            sampling_params = [self._sampling_params(n) for n in n_list]

        chat_kwargs = {}
        if self.enable_thinking is not None:
            chat_kwargs["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}

        outputs = self.llm.chat(
            conversations,
            sampling_params,
            use_tqdm=True,
            **chat_kwargs,
        )
        results = []
        for out in outputs:
            results.append([self._strip_think(c.text) for c in out.outputs])
        return results
