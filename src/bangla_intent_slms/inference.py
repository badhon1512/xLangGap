
from __future__ import annotations

from dataclasses import dataclass

from .prompts import Prompt


# Greedy decoding is selected only through do_sample=False. Inactive sampling
# parameters are not passed to Transformers.
GREEDY = {"do_sample": False}


def set_reproducible(seed: int) -> None:
    """Seed Python, NumPy, and torch, and request deterministic CUDA kernels.

    Call before the model is loaded: cuBLAS reads its workspace setting at initialization.
    """
    import os

    import torch
    from transformers import set_seed

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


QWEN_THINK_END_TOKEN_ID = 151668  # </think>


@dataclass(frozen=True)
class GenerationResult:
    """Decoded completion plus token-level metadata needed for analysis."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


def _end_token_ids(model, tokenizer) -> set[int]:
    configured = getattr(model.generation_config, "eos_token_id", None)
    if configured is None:
        configured_ids: set[int] = set()
    elif isinstance(configured, int):
        configured_ids = {configured}
    else:
        configured_ids = set(configured)
    if tokenizer.eos_token_id is not None:
        configured_ids.add(tokenizer.eos_token_id)
    return configured_ids


def _finish_reason(token_ids: list[int], end_token_ids: set[int], max_new_tokens: int) -> str:
    if any(token_id in end_token_ids for token_id in token_ids):
        return "eos"
    if len(token_ids) >= max_new_tokens:
        return "length"
    return "stopped"


def _completion_ids(row, input_width: int, tokenizer, end_token_ids: set[int]) -> list[int]:
    ids = row[input_width:].tolist()
    end_positions = [ids.index(token_id) for token_id in end_token_ids if token_id in ids]
    if end_positions:
        ids = ids[: min(end_positions) + 1]
    elif tokenizer.pad_token_id is not None:
        while ids and ids[-1] == tokenizer.pad_token_id:
            ids.pop()
    return ids


def gemma_inference(
    model, tokenizer, prompts: list[Prompt], max_new_tokens: int = 16
) -> list[GenerationResult]:
    """Gemma 3 270M-IT and 1B-IT card: apply_chat_template(tokenize=True) -> generate."""
    import torch

    conversations = [
        [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ]
        for prompt in prompts
    ]
    inputs = tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    input_width = inputs["input_ids"].shape[-1]
    end_token_ids = _end_token_ids(model, tokenizer)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **GREEDY
        )
    results = []
    for index, row in enumerate(outputs):
        output_ids = _completion_ids(row, input_width, tokenizer, end_token_ids)
        results.append(
            GenerationResult(
                text=tokenizer.decode(output_ids, skip_special_tokens=True),
                prompt_tokens=int(inputs["attention_mask"][index].sum().item()),
                completion_tokens=len(output_ids),
                finish_reason=_finish_reason(output_ids, end_token_ids, max_new_tokens),
            )
        )
    return results


def qwen_inference(
    model, tokenizer, prompts: list[Prompt], max_new_tokens: int = 16
) -> list[GenerationResult]:
    """Qwen3 0.6B and 1.7B card: render text with enable_thinking, generate, cut at </think>."""
    import torch

    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt in prompts
    ]
    model_inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    input_width = model_inputs.input_ids.shape[1]
    end_token_ids = _end_token_ids(model, tokenizer)
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **GREEDY,
        )
    contents = []
    for row_index, row in enumerate(generated_ids):
        output_ids = _completion_ids(row, input_width, tokenizer, end_token_ids)
        try:
            index = len(output_ids) - output_ids[::-1].index(QWEN_THINK_END_TOKEN_ID)
        except ValueError:
            index = 0
        contents.append(
            GenerationResult(
                text=tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n"),
                prompt_tokens=int(model_inputs.attention_mask[row_index].sum().item()),
                completion_tokens=len(output_ids),
                finish_reason=_finish_reason(output_ids, end_token_ids, max_new_tokens),
            )
        )
    return contents


def llama_inference(
    model, tokenizer, prompts: list[Prompt], max_new_tokens: int = 16
) -> list[GenerationResult]:
    """Llama 3.2 Instruct card: native chat template -> generate -> decode completion."""
    import torch

    conversations = [
        [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": prompt.user},
        ]
        for prompt in prompts
    ]
    inputs = tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        date_string="02 Oct 2026",
    ).to(model.device)
    input_width = inputs["input_ids"].shape[-1]
    end_token_ids = _end_token_ids(model, tokenizer)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **GREEDY
        )
    results = []
    for index, row in enumerate(outputs):
        output_ids = _completion_ids(row, input_width, tokenizer, end_token_ids)
        results.append(
            GenerationResult(
                text=tokenizer.decode(output_ids, skip_special_tokens=True),
                prompt_tokens=int(inputs["attention_mask"][index].sum().item()),
                completion_tokens=len(output_ids),
                finish_reason=_finish_reason(output_ids, end_token_ids, max_new_tokens),
            )
        )
    return results


INFERENCE_FUNCTIONS = {
    "gemma": gemma_inference,
    "qwen": qwen_inference,
    "llama": llama_inference,
}
