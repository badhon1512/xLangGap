#!/usr/bin/env python
"""Smoke-test controlled tokenizers against both random classifier architectures."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from langgap.models.classifier import _configure_model_vocabulary
from langgap.core.catalog import INTENT_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/controlled_tokenizer_random_multilingual.json"),
    )
    parser.add_argument("--require-cuda", action="store_true")
    return parser


def main() -> None:
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    args = build_parser().parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the controlled-tokenizer smoke test")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    locale_samples = {
        "bn-BD": "আগামীকাল সকাল সাতটায় একটি অ্যালার্ম দাও",
        "en-US": "set an alarm for seven tomorrow morning",
        "hi-IN": "कल सुबह सात बजे का अलार्म लगाओ",
    }
    tokenizers = {}
    for locale, path in config["controlled_tokenizer"]["paths"].items():
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        if len(tokenizer) != 4000:
            raise RuntimeError(f"{locale}: expected 4000 tokens, found {len(tokenizer)}")
        encoded = tokenizer(locale_samples[locale], return_tensors="pt")
        if tokenizer.unk_token_id in encoded["input_ids"]:
            raise RuntimeError(f"{locale}: controlled tokenizer produced an unknown token")
        tokenizers[locale] = tokenizer

    model_keys = (
        "gemma_3_270m_controlled_tokenizer_random_classifier",
        "qwen3_0_6b_controlled_tokenizer_random_classifier",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16 if torch.cuda.is_available() else torch.float32
    )
    tokenizer = tokenizers["bn-BD"]
    label_to_id = {label: index for index, label in enumerate(INTENT_NAMES)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    for model_key in model_keys:
        spec = config["pretrained_encoders"][model_key]
        model_config = AutoConfig.from_pretrained(
            spec["model_id"],
            revision=spec["revision"],
            num_labels=len(INTENT_NAMES),
            label2id=label_to_id,
            id2label=id_to_label,
        )
        _configure_model_vocabulary(model_config, tokenizer)
        if hasattr(model_config, "use_cache"):
            model_config.use_cache = False
        model = AutoModelForSequenceClassification.from_config(model_config)
        model = model.to(device=device, dtype=dtype).eval()
        batch = {
            key: value.to(device)
            for key, value in tokenizer(
                locale_samples["bn-BD"], return_tensors="pt"
            ).items()
        }
        with torch.no_grad():
            logits = model(**batch).logits
        if tuple(logits.shape) != (1, len(INTENT_NAMES)):
            raise RuntimeError(f"{model_key}: unexpected logits shape {tuple(logits.shape)}")
        del batch, logits, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("Controlled tokenizers and both random classifier architectures validated.")


if __name__ == "__main__":
    main()
