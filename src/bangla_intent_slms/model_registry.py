from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_REGISTRY_PATH = Path("configs/models.json")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    revision: str
    parameters: int
    bengali_status: str
    license: str
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, ModelSpec]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model registry not found: {path.resolve()}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: ModelSpec(key=key, **values)
        for key, values in raw.items()
    }


def resolve_model(key: str, path: str | Path = DEFAULT_REGISTRY_PATH) -> ModelSpec:
    registry = load_registry(path)
    if key not in registry:
        raise KeyError(f"Unknown model key {key!r}. Available: {', '.join(sorted(registry))}")
    return registry[key]


def load_tokenizer(spec: ModelSpec):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id, revision=spec.revision, use_fast=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer

