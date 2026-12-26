"""Tokenizer contrast on one learning-rate grid: B+ (common grid {2e-5, 1e-4, 3e-4}) minus C+NE (same grid).

Mean over seven languages and per language, with item-only and seed-aware paired bootstrap intervals (5,000
replicates), and Holm correction over the 14 per-language tests (two models x seven languages; two-sided p from the
bootstrap). CPU only, existing predictions. Output: results/cluster/stats/tokenizer_cg.json (relative to ROOT).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN


def run(seed_aware: bool) -> dict:
    bg.SEED_BOOT = seed_aware
    bg._SEED_W.clear()
    rng = np.random.default_rng(bg.SEED + 191)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out = {}
    for fam in ("gemma", "qwen"):
        e = {(c, l): bg.encode_seeds(sc, bg.neural_preds("fp32", c, l, fam))
             for c in ("B_plus_cg", "C_plus_ne") for l in [EN, *SA]}
        gap = lambda c, l: (lambda r: bg.seed_mean_f1(sc, e[c, EN], r) - bg.seed_mean_f1(sc, e[c, l], r))
        diff = {l: (lambda r, l=l: gap("B_plus_cg", l)(r) - gap("C_plus_ne", l)(r)) for l in SA}
        out[f"{fam}|mean"] = sc.stat(lambda r: np.mean([diff[l](r) for l in SA], axis=0))
        for l in SA:
            out[f"{fam}|{l}"] = sc.stat(diff[l])
    tests = [k for k in out if not k.endswith("|mean")]
    p2 = {k: min(1.0, 2 * min(out[k]["p_le_0"], 1 - out[k]["p_le_0"])) for k in tests}
    order = sorted(tests, key=lambda k: p2[k])
    reject, m = True, len(order)
    for i, k in enumerate(order):
        reject = reject and p2[k] <= 0.05 / (m - i)
        out[k]["p_two_sided"] = round(p2[k], 4)
        out[k]["holm_significant"] = bool(reject)
    return out


def main() -> None:
    res = {"item_only": run(False), "seed_aware": run(True)}
    for mode, d in res.items():
        for k, v in d.items():
            print(mode, k, v, flush=True)
    path = bg.ROOT / "results/cluster/stats/tokenizer_cg.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
