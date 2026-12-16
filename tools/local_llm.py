"""Small local Transformers backend for the SpeechAgent controller.

The backend deliberately exposes only the text-generation surface needed by
SpeechAgent. Tool calls remain the agent's existing XML/JSON protocol, so the
same prompts and tool runtime can be used for cloud and local comparisons.
"""

from __future__ import annotations

import json
from types import SimpleNamespace


class LocalTransformersChat:
    def __init__(self, model_path: str, device: str = "auto", dtype: str = "float16",
                 max_new_tokens: int = 512):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local LLM requires transformers and torch in the active environment."
            ) from exc

        self.torch = torch
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

        if dtype == "float32":
            torch_dtype = torch.float32
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float16

        model_kwargs = {"local_files_only": True, "torch_dtype": torch_dtype}
        if device == "auto":
            model_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if device != "auto":
            self.model.to(device)
        self.model.eval()

    @staticmethod
    def _json_instruction(response_format):
        if not response_format:
            return ""
        return "\nReturn only one valid JSON object. Do not use Markdown fences."

    def _prompt(self, messages, response_format=None):
        messages = list(messages)
        if response_format:
            messages[-1] = {
                "role": messages[-1]["role"],
                "content": messages[-1]["content"] + self._json_instruction(response_format),
            }
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def create(self, *, messages, temperature=0, max_tokens=None, response_format=None, **_kwargs):
        prompt = self._prompt(messages, response_format=response_format)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        do_sample = bool(temperature and temperature > 0)
        generation_kwargs = {
            "max_new_tokens": max_tokens or self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation_kwargs)
        generated = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if response_format and response_format.get("type") == "json_object":
            # Keep the interface compatible with OpenAI's JSON response mode.
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                candidate = text[start:end + 1]
                json.loads(candidate)
                text = candidate
        message = SimpleNamespace(content=text)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            model="local-transformers",
            usage=None,
        )
