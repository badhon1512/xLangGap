"""FP32 (FP32 master weights) analyses of the secondary experiments, mirroring the bf16 analyses of the paper.

delex: slot values replaced by <slotname> in every language (data/processed/massive8_delex); gap on delexicalized
       data vs the original FP32 gap, A+ and B+, Gemma and Qwen3 (same test IDs, paired bootstrap).
lc:    checkpoint-minus-random (A+ - B+) gap difference at 25%, 50% (lc25/lc50) and 100% of the training data.
cg:    common learning-rate grid {2e-5, 1e-4, 3e-4}: A+ - B+ (A_plus_cg - B_plus_cg).
All: three seeds averaged, intent-stratified paired bootstrap (B = 5000). Output: results/cluster/stats/fp32_blocks.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
FAMS = ("gemma", "qwen")


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 111)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    cache: dict = {}

    def enc(scope, cond, loc, fam):
        k = (scope, cond, loc, fam)
        if k not in cache:
            p = bg.neural_preds(scope, cond, loc, fam)
            cache[k] = None if p is None else bg.encode_seeds(sc, p)
        return cache[k]

    def gap_fn(scope, cond, fam, langs):
        e = {l: enc(scope, cond, l, fam) for l in [EN, *langs]}
        if any(v is None for v in e.values()):
            return None
        return lambda r: np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in langs], axis=0)

    out: dict = {"seeds": list(bg.RUN_SEEDS), "delex": {}, "lc": {}, "cg": {}}
    for fam in FAMS:
        for cond in ("A_plus", "B_plus"):
            g_full, g_dx = gap_fn("fp32", cond, fam, SA), gap_fn("fp32/delex", cond, fam, SA)
            if g_full and g_dx:
                out["delex"][f"{fam}|{cond}"] = {"original": sc.stat(g_full), "delex": sc.stat(g_dx),
                                                 "original_minus_delex": sc.stat(lambda r: g_full(r) - g_dx(r))}
                print("delex", fam, cond, {k: v["point"] for k, v in out["delex"][f"{fam}|{cond}"].items()}, flush=True)
        for size, scope in (("25", "fp32/lc25"), ("50", "fp32/lc50"), ("100", "fp32")):
            a, b = gap_fn(scope, "A_plus", fam, SA), gap_fn(scope, "B_plus", fam, SA)
            if a and b:
                out["lc"][f"{fam}|{size}"] = {"A_plus": sc.stat(a), "B_plus": sc.stat(b),
                                             "A_plus_minus_B_plus": sc.stat(lambda r: a(r) - b(r))}
                print("lc", fam, size, {k: v["point"] for k, v in out["lc"][f"{fam}|{size}"].items()}, flush=True)
        a, b = gap_fn("fp32", "A_plus_cg", fam, SA), gap_fn("fp32", "B_plus_cg", fam, SA)
        if a and b:
            out["cg"][fam] = {"A_plus_cg": sc.stat(a), "B_plus_cg": sc.stat(b), "A_plus_minus_B_plus": sc.stat(lambda r: a(r) - b(r))}
            print("cg", fam, {k: v["point"] for k, v in out["cg"][fam].items()}, flush=True)
    (bg.ROOT / "results/cluster/stats/fp32_blocks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
