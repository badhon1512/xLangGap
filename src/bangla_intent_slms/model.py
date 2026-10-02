from __future__ import annotations

from typing import Any


def _load_kwargs(dtype, load_in_4bit: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"device_map": "auto", "dtype": dtype}
    if load_in_4bit:
        import torch
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return kwargs


def _prepare_tokenizer(tokenizer):
    # Cards show batch size one; batched decoder-only generation needs left padding.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


"""
Cards:
- https://huggingface.co/google/gemma-3-270m-it
- https://huggingface.co/google/gemma-3-1b-it
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/Qwen/Qwen3-1.7B
- https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
"""

class Gemma3:
    """Card: AutoModelForCausalLM.from_pretrained(model_id, device_map="auto"), bfloat16.

    Requires transformers>=4.50.0.
    """

    MODEL_IDS = ("google/gemma-3-270m-it", "google/gemma-3-1b-it")
    FAMILY = "gemma"

    @classmethod
    def load(cls, model_id: str, load_in_4bit: bool = False, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = _prepare_tokenizer(AutoTokenizer.from_pretrained(model_id, revision=revision))
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, **_load_kwargs(torch.bfloat16, load_in_4bit)
        )
        model.eval()
        return model, tokenizer


class Qwen3:
    """Card: AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto").

    Requires transformers>=4.51.0. Thinking is disabled for classification.
    """

    MODEL_IDS = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
    FAMILY = "qwen"

    @classmethod
    def load(cls, model_id: str, load_in_4bit: bool = False, revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = _prepare_tokenizer(AutoTokenizer.from_pretrained(model_id, revision=revision))
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, **_load_kwargs("auto", load_in_4bit)
        )
        model.eval()
        return model, tokenizer


class Llama32:
    """Card: native Llama chat template with AutoModelForCausalLM and device_map auto."""

    MODEL_IDS = ("meta-llama/Llama-3.2-1B-Instruct",)
    FAMILY = "llama"

    @classmethod
    def load(cls, model_id: str, load_in_4bit: bool = False, revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = _prepare_tokenizer(AutoTokenizer.from_pretrained(model_id, revision=revision))
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, **_load_kwargs("auto", load_in_4bit)
        )
        model.eval()
        return model, tokenizer


MODEL_CLASSES = {
    model_id: cls for cls in (Gemma3, Qwen3, Llama32) for model_id in cls.MODEL_IDS
}
