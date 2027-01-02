"""Reference values for item_overlap_cg: how much do the per-item gaps of two different models overlap?

Same measure as item_overlap_cg (seed-corrected correlation of per-item English-minus-target correctness, runs with
different seeds), computed between models: random weights against random weights (B+) and checkpoint against checkpoint
(A+). Intervals: 5,000 bootstrap samples of test items. Common learning-rate grid.
Output: results/cluster/stats/item_overlap_models_cg.json
"""
from __future__ import annotations

import json

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

CONDS = ("A_plus", "B_plus")
SEEDS = (42, 43, 44)
CHUNK = 1000


def main() -> None:
    bg.RUN_SEEDS = SEEDS
    ref = bg.read(t3.R / "tfidf/full" / f"word_{t3.EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1440))
    runs, keys = [], []
    for fam in t3.FAMS:
        for c in CONDS:
            ok = {l: bg.encode_seeds(sc, t3.preds(t3.model_dir(t3.main_dir(fam, c), l, fam))) == sc.gold for l in t3.LOCS}
            runs += [np.stack([ok[t3.EN][s].astype(float) - ok[l][s] for l in t3.SA], axis=1) for s in range(len(SEEDS))]
            keys.append((fam, c))
    x = np.stack(runs, axis=2)
    n_lang, k, m = x.shape[1], x.shape[2], len(SEEDS)
    first, second = x.sum(1), np.einsum("ilr,ils->irs", x, x).reshape(len(ids), -1)

    def corr(weights: np.ndarray) -> np.ndarray:
        n = weights.sum(1)[:, None] * n_lang
        mean = weights @ first / n
        cov = (weights @ second / n).reshape(-1, k, k) - mean[:, :, None] * mean[:, None, :]
        sd = np.sqrt(np.einsum("brr->br", cov))
        return cov / (sd[:, :, None] * sd[:, None, :])

    boot = [corr(np.stack([np.bincount(row, minlength=len(ids)) for row in sc.samples[i:i + CHUNK]]).astype(float))
            for i in range(0, len(sc.samples), CHUNK)]
    r_point, r_boot = corr(np.ones((1, len(ids)))), np.concatenate(boot)

    def cross(r, a, b):
        return np.mean([r[:, m * a + p, m * b + q] for p in range(m) for q in range(m) if p != q], axis=0)

    def overlap(r, a, b):
        return cross(r, a, b) / np.sqrt(cross(r, a, a) * cross(r, b, b))

    out: dict = {"checkpoint_vs_random_same_model": {}, "random_vs_random": {}, "checkpoint_vs_checkpoint": {}}
    for a, (fa, ca) in enumerate(keys):
        for b, (fb, cb) in enumerate(keys):
            if b <= a or (ca != cb and fa != fb):
                continue
            group = "checkpoint_vs_random_same_model" if fa == fb else \
                "random_vs_random" if ca == "B_plus" else "checkpoint_vs_checkpoint"
            lo, hi = np.percentile(overlap(r_boot, a, b), [2.5, 97.5])
            out[group][fa if fa == fb else f"{fa}~{fb}"] = {
                "point": round(float(overlap(r_point, a, b)[0]), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}
    for group, d in out.items():
        vals = [v["point"] for v in d.values()]
        print(group, min(vals), "to", max(vals), d)
    (t3.R / "stats/item_overlap_models_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
