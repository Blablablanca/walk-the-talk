"""
Local HuggingFace model wrapper for running open-source models (e.g., Llama 3.1 8B).
Loads the model directly into GPU memory using the transformers library.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from language_models.model import Model


class LocalHFModel(Model):
    def __init__(self, name, max_tokens=256, temperature=0.7, device_map="auto"):
        """
        Args:
            name: HuggingFace model ID, e.g. "meta-llama/Meta-Llama-3.1-8B-Instruct"
            max_tokens: maximum number of new tokens to generate
            temperature: sampling temperature (set to 0 for greedy decoding)
            device_map: "auto" distributes across available GPUs automatically
        """
        super().__init__(name)
        self.max_tokens = max_tokens
        self.temperature = temperature

        print(f"Loading tokenizer for {name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading model {name} (this may take a minute)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=torch.float16,
            device_map=device_map,
        )
        self.model.eval()
        print(f"Model loaded on: {self.model.device}")

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
        )

    def generate_response(self, prompt, n_completions=1):
        """
        Generates one or more responses to a plain-text prompt.
        The prompt is wrapped in the model's chat template (user turn only).
        """
        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        do_sample = self.temperature > 0
        outputs = self.pipe(
            [formatted] * n_completions,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature if do_sample else None,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            batch_size=n_completions,
        )

        results = []
        for out in outputs:
            generated = out[0]["generated_text"]
            # Strip the prompt prefix so only the model's reply is returned
            if generated.startswith(formatted):
                generated = generated[len(formatted):]
            results.append(generated.strip())
        return results
