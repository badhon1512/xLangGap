"""Measure lost updates under pure bfloat16 training (no FP32 master weights). Measurement only; nothing is saved.

For one model family and one locale, and for each start (checkpoint / random weights with the released tokenizer /
random weights with the per-language 4k tokenizer) and learning rate (2e-5, 1e-4, 3e-4), the model is built exactly as
in the paper's runner (same configs, tokenizers, data, batch size 16, AdamW, weight decay 0.01, linear schedule with
180 warmup steps over 3,600 updates, gradient clipping 1.0, gradient checkpointing), but loaded in bfloat16 and
updated in place. For the first STEPS optimizer steps we count, per parameter group (input embeddings vs. all other
parameters), the elements that receive a nonzero gradient in that step and whose bfloat16 value nevertheless does not
change ("lost"). The Adam state gives the update each
element should have received (Adam's bias-corrected step, from the optimizer state after the step), so we also
report the share of the intended update magnitude that is lost.

Usage: bf16_lost_updates.py <family: gemma|qwen> <locale> <out.json> [steps]; env LU_START / LU_LR restrict to one setting
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = REPO_ROOT
from langgap.core.common import set_seed  # noqa: E402
from langgap.core.data import get_split, load_massive  # noqa: E402
from langgap.models import classifier as R  # noqa: E402

STEPS = 300
SEED = 42
LRS = (2e-5, 1e-4, 3e-4)
WARMUP, TOTAL = 180, 3600
STARTS = {  # start -> (config, model key per family)
    "checkpoint": ("configs/cluster/fp32/A.json", {"gemma": "gemma_3_270m_it_classifier", "qwen": "qwen3_0_6b_classifier"}),
    "random_released": ("configs/cluster/fp32/B.json", {"gemma": "gemma_3_270m_it_random_init_classifier",
                                                       "qwen": "qwen3_0_6b_random_init_classifier"}),
    "random_perlang": ("configs/cluster/fp32/C.json", {"gemma": "gemma_3_270m_controlled_tokenizer_random_classifier",
                                                     "qwen": "qwen3_0_6b_controlled_tokenizer_random_classifier"}),
    "random_perlang_ne": ("configs/cluster/fp32/C_ne.json", {"gemma": "gemma_3_270m_controlled_tokenizer_random_classifier",
                                                           "qwen": "qwen3_0_6b_controlled_tokenizer_random_classifier"}),
}


def build(cfg_path: str, model_key: str, locale: str):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    cfg = json.loads((ROOT / cfg_path).read_text(encoding="utf-8"))
    spec, shared = cfg["pretrained_encoders"][model_key], cfg["pretrained_encoders"]["shared"]
    preprocess, _ = R.build_text_preprocessor(model_key, spec)
    src, rev, fast = R._tokenizer_source(spec, locale)
    tok = AutoTokenizer.from_pretrained(src, revision=rev, use_fast=fast)
    names = R.LABEL_NAMES
    l2i = {n: i for i, n in enumerate(names)}
    mcfg = AutoConfig.from_pretrained(spec["model_id"], revision=spec.get("revision"), num_labels=len(names),
                                      label2id=l2i, id2label={i: n for n, i in l2i.items()})
    if spec.get("controlled_vocabulary_size") is not None:
        R._configure_model_vocabulary(mcfg, tok)
    if getattr(mcfg, "pad_token_id", None) is None and tok.pad_token_id is not None:
        mcfg.pad_token_id = tok.pad_token_id
    if spec.get("weight_initialization", "pretrained") == "pretrained":
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["model_id"], revision=spec.get("revision"), config=mcfg, dtype=torch.bfloat16)
    else:
        model = AutoModelForSequenceClassification.from_config(mcfg).to(dtype=torch.bfloat16)
    assert next(model.parameters()).dtype == torch.bfloat16
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.gradient_checkpointing_enable()
    return model, tok, preprocess, shared, DataCollatorWithPadding(tokenizer=tok)


def measure(model, tok, preprocess, shared, collate, rows, lr: float, device: str) -> dict:
    model.to(device).train()
    ds = R.EncoderDataset(rows, tok, int(shared["max_length"]), preprocess=preprocess)
    g = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, generator=g, collate_fn=collate)
    emb = model.get_input_embeddings().weight
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / WARMUP if s < WARMUP else max(0.0, (TOTAL - s) / (TOTAL - WARMUP)))
    groups = {"embedding": [emb], "other": [p for p in model.parameters() if p is not emb and p.requires_grad]}
    tot = {(ph, k): {"active": 0, "lost": 0, "intended_abs": 0.0, "lost_abs": 0.0}
           for ph in ("warmup", "after_warmup") for k in groups}
    losses, step = [], 0
    while step < STEPS:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = {k: [p.detach().float().clone() for p in ps] for k, ps in groups.items()}
            grads = {k: [None if p.grad is None else (p.grad != 0) for p in ps] for k, ps in groups.items()}
            lr_t = opt.param_groups[0]["lr"]  # learning rate used by this step
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            ph = "warmup" if step < WARMUP else "after_warmup"
            for k, ps in groups.items():
                for p, b, active in zip(ps, before[k], grads[k]):
                    if active is None:
                        continue
                    after = p.detach().float()
                    state = opt.state[p]
                    # Adam's intended step for this element (bias-corrected), plus decoupled weight decay
                    t = state["step"].item() if torch.is_tensor(state["step"]) else state["step"]
                    m = state["exp_avg"].float() / (1 - 0.9 ** t)
                    v = state["exp_avg_sq"].float() / (1 - 0.999 ** t)
                    intended = lr_t * m / (v.sqrt() + 1e-8)
                    unchanged = (after == b) & active
                    tot[ph, k]["active"] += int(active.sum())
                    tot[ph, k]["lost"] += int(unchanged.sum())
                    tot[ph, k]["intended_abs"] += float(intended[active].abs().sum())
                    tot[ph, k]["lost_abs"] += float(intended[unchanged].abs().sum())
            losses.append(float(loss.detach()))
            step += 1
            if step >= STEPS:
                break
    out = {f"{ph}|{k}": {"lost_pct": round(100 * v["lost"] / max(v["active"], 1), 3),
                        "lost_magnitude_pct": round(100 * v["lost_abs"] / max(v["intended_abs"], 1e-30), 3),
                        "active_elements": v["active"]} for (ph, k), v in tot.items()}
    out["loss_first10"] = round(sum(losses[:10]) / 10, 4)
    out["loss_last10"] = round(sum(losses[-10:]) / 10, 4)
    return out


def main() -> None:
    family, locale, out_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    global STEPS
    if len(sys.argv) > 4:
        STEPS = int(sys.argv[4])  # smoke tests
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    import os
    only_start, only_lr = os.environ.get("LU_START"), os.environ.get("LU_LR")
    for start, (cfg_path, keys) in STARTS.items():
        if only_start and start != only_start:
            continue
        train_rows = get_split(load_massive(ROOT / "data/processed/massive8" / f"{locale}.jsonl"), "train")
        assert len(train_rows) == 11514, len(train_rows)
        for lr in LRS:
            if only_lr and abs(lr - float(only_lr)) > 1e-12:
                continue
            key = f"{family}|{start}|{lr:g}|{locale}"
            if key in result:
                continue
            set_seed(SEED)
            t0 = time.time()
            model, tok, pre, shared, collate = build(cfg_path, keys[family], locale)
            result[key] = measure(model, tok, pre, shared, collate, train_rows, lr, device)
            result[key]["seconds"] = round(time.time() - t0, 1)
            result[key]["steps"] = STEPS
            print(key, result[key], flush=True)
            out_path.write_text(json.dumps(result, indent=1))
            del model
            if device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
