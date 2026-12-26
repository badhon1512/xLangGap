"""Log-odds gaps on accuracy (a true proportion) instead of Macro-F1, with seed-aware intervals.

Gap = mean over the seven languages of logit(acc_EN) - logit(acc_l). Learners: Gemma/Qwen3 (FP32, original grids;
A, B, A+, B+), XLM-R/MuRIL (A+, B+, common grid). Contrasts: A+ - B+ for all four models, A - B for the decoders;
also the Macro-F1-point contrast A+ - B+ for the encoders (seed-aware).
Output: results/cluster/stats/accuracy_logodds.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 971)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold

    def enc(fam, cond):
        if fam in ("gemma", "qwen"):
            bg.FIXED = False
            p = {l: bg.neural_preds("fp32", cond, l, fam) for l in LOCS}
        else:
            bg.FIXED = True
            p = {l: bg.neural_preds("full", cond, l, fam) for l in LOCS}
        bg.FIXED = False
        assert all(v is not None for v in p.values()), (fam, cond)
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def acc(e, r):
        """Seed-mean accuracy (percent) per replicate, with the seed-aware weights of bootstrap_gaps."""
        correct = (e == gold).astype(float)  # seeds x items
        rows = np.arange(len(gold))[None, :] if r is None else r
        per_seed = np.stack([c[rows].mean(1) * 100 for c in correct])  # seeds x replicates
        if bg.SEED_BOOT and r is not None:
            return (bg._seed_weights(e, per_seed.shape[1]).T * per_seed).sum(0)
        return per_seed.mean(0)

    logit = lambda a: np.log(a / (100.0 - a))
    out: dict = {"gap": {}, "contrast": {}, "f1_contrast": {}}
    E = {}
    for fam, conds in (("gemma", ("A", "B", "A_plus", "B_plus")), ("qwen", ("A", "B", "A_plus", "B_plus")),
                       ("xlmr", ("A_plus", "B_plus")), ("muril", ("A_plus", "B_plus"))):
        for cond in conds:
            E[fam, cond] = enc(fam, cond)

    def lo_gap(e):
        return lambda r: np.mean([logit(acc(e[EN], r)) - logit(acc(e[l], r)) for l in SA], axis=0)

    def f1_gap(e):
        return lambda r: np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA], axis=0)

    G = {k: lo_gap(v) for k, v in E.items()}
    for k in E:
        out["gap"]["|".join(k)] = sc.stat(G[k])
    for fam in ("gemma", "qwen", "xlmr", "muril"):
        out["contrast"][f"{fam}|A_plus-B_plus"] = sc.stat(lambda r, f=fam: G[f, "A_plus"](r) - G[f, "B_plus"](r))
    for fam in ("gemma", "qwen"):
        out["contrast"][f"{fam}|A-B"] = sc.stat(lambda r, f=fam: G[f, "A"](r) - G[f, "B"](r))
    for fam in ("xlmr", "muril"):
        fa, fb = f1_gap(E[fam, "A_plus"]), f1_gap(E[fam, "B_plus"])
        out["f1_contrast"][f"{fam}|A_plus-B_plus"] = sc.stat(lambda r, a=fa, b=fb: a(r) - b(r))
    print(json.dumps(out, indent=1), flush=True)
    path = bg.ROOT / "results/cluster/stats/accuracy_logodds.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
