"""Diagnostic: gaps with one learning rate shared by all languages instead of per-language selection.

For Gemma and Qwen3 under A+ and B+ (full splits, original grids), every learning rate of the grid was trained with
seed 42 during selection, and the best-development checkpoint of each was kept (tuning/lr*/best_model). We score the
unselected ones once on the test split ("predict"), then compute, for each shared learning rate, the English-minus-
target gaps of seed 42 and compare them with the per-language selection of seed 42 ("analyze"; paired intent-stratified
bootstrap). Outputs: results/cluster/shared_lr/... and results/cluster/stats/shared_lr.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

import numpy as np

ROOT = REPO_ROOT
from langgap.stats import bootstrap_gaps as bg  # noqa: E402

KEYS = {("gemma", "A_plus"): "gemma_3_270m_it_classifier", ("gemma", "B_plus"): "gemma_3_270m_it_random_init_classifier",
        ("qwen", "A_plus"): "qwen3_0_6b_classifier", ("qwen", "B_plus"): "qwen3_0_6b_random_init_classifier"}
LOCS = [bg.EN, *bg.SOUTH_ASIAN]
OUT = ROOT / "results/cluster/shared_lr"


def run_dir(fam, cond, loc):
    return ROOT / "results/cluster/full" / cond / loc / fam / KEYS[fam, cond]


def lrs(fam, cond):
    return sorted(p.name[2:] for p in (run_dir(fam, cond, bg.EN) / "tuning").glob("lr*"))


def selected(fam, cond, loc):
    return json.loads((run_dir(fam, cond, loc) / "selected_config.json").read_text())["learning_rate"]


def pred_path(fam, cond, loc, lr):
    if float(lr) == float(selected(fam, cond, loc)):
        return run_dir(fam, cond, loc) / "final/seed42/test_predictions.jsonl"
    return OUT / cond / loc / fam / f"lr{lr}" / "test_predictions.jsonl"


def predict() -> None:
    from langgap.core.common import load_protocol_data
    from langgap.models.classifier import _predict_encoder
    for (fam, cond), key in KEYS.items():
        config = json.loads((ROOT / f"configs/cluster/full/{cond}.json").read_text())
        spec = config["pretrained_encoders"][key]
        shared = config["pretrained_encoders"]["shared"]
        for loc in LOCS:
            rows = load_protocol_data(ROOT / f"data/processed/massive8/{loc}.jsonl", config).test
            for lr in lrs(fam, cond):
                target = pred_path(fam, cond, loc, lr)
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                _predict_encoder(run_dir(fam, cond, loc) / "tuning" / f"lr{lr}" / "best_model", rows,
                                 shared["max_length"], 32, key, spec, 42, target.parent)
                print("predicted", fam, cond, loc, lr, flush=True)


def analyze() -> None:
    rng = np.random.default_rng(bg.SEED + 53)
    ref = bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{bg.EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"selected_lr": {}, "gap": {}, "diff": {}}
    for (fam, cond) in KEYS:
        grid = lrs(fam, cond)
        enc = {(lr, l): bg.encode_seeds(sc, [bg.read(pred_path(fam, cond, l, lr))]) for lr in grid for l in LOCS}
        sel = {l: next(lr for lr in grid if float(lr) == float(selected(fam, cond, l))) for l in LOCS}
        out["selected_lr"][f"{fam}|{cond}"] = sel
        f1 = lambda lr, l, r: bg.seed_mean_f1(sc, enc[lr, l], r)
        gap_sel = lambda l, r: f1(sel[bg.EN], bg.EN, r) - f1(sel[l], l, r)
        mean = lambda fn: (lambda r: np.mean([fn(l, r) for l in bg.SOUTH_ASIAN], axis=0))
        out["gap"][f"{fam}|{cond}|selected|mean"] = sc.stat(mean(gap_sel))
        for lr in grid:
            gap_sh = lambda l, r, lr=lr: f1(lr, bg.EN, r) - f1(lr, l, r)
            out["gap"][f"{fam}|{cond}|shared{lr}|mean"] = sc.stat(mean(gap_sh))
            for l in bg.SOUTH_ASIAN:
                out["gap"][f"{fam}|{cond}|shared{lr}|{l}"] = sc.stat(lambda r, l=l, g=gap_sh: g(l, r))
            out["diff"][f"{fam}|{cond}|selected-shared{lr}"] = sc.stat(mean(lambda l, r, g=gap_sh: gap_sel(l, r) - g(l, r)))
        print(fam, cond, sel, {k: v["point"] for k, v in out["gap"].items() if k.startswith(f"{fam}|{cond}") and k.endswith("mean")}, flush=True)
    (ROOT / "results/cluster/stats/shared_lr.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"predict": predict, "analyze": analyze}[sys.argv[1]]()
