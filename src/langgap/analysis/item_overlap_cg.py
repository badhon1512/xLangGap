"""Do the checkpoint gap (A+) and the random-weight gap (B+) come from the same items?

The per-item gap of a run is English minus target correctness, pooled over the seven targets. Runs with the same seed can
share their initialization and data order, so only runs with different seeds are compared. The correlation between two
conditions is divided by the geometric mean of the two within-condition correlations (correction for attenuation); 1 would
mean the same items up to seed noise. Reference: the two random-weight schedules (B and B+). Common learning-rate grid.
Intervals: 5,000 bootstrap samples of test items (an item carries all languages and seeds).
Output: results/cluster/stats/item_overlap_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

CONDS = ("A_plus", "B", "B_plus")
SEEDS = (42, 43, 44)


def one_model(fam: str) -> dict:
    bg.RUN_SEEDS = SEEDS
    ref = bg.read(t3.R / "tfidf/full" / f"word_{t3.EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1440))
    runs = []  # one items x languages array per run, ordered by condition and seed
    for c in CONDS:
        ok = {l: bg.encode_seeds(sc, t3.preds(t3.model_dir(t3.main_dir(fam, c), l, fam))) == sc.gold for l in t3.LOCS}
        runs += [np.stack([ok[t3.EN][s].astype(float) - ok[l][s] for l in t3.SA], axis=1) for s in range(len(SEEDS))]
    x = np.stack(runs, axis=2)  # items x languages x runs
    n_lang, k = x.shape[1], x.shape[2]
    first = x.sum(1)
    second = np.einsum("ilr,ils->irs", x, x).reshape(len(ids), -1)

    def corr(weights: np.ndarray) -> np.ndarray:
        n = weights.sum(1)[:, None] * n_lang
        m = weights @ first / n
        cov = (weights @ second / n).reshape(-1, k, k) - m[:, :, None] * m[:, None, :]
        sd = np.sqrt(np.einsum("brr->br", cov))
        return cov / (sd[:, :, None] * sd[:, None, :])

    weights = np.stack([np.bincount(row, minlength=len(ids)) for row in sc.samples]).astype(float)
    r_point, r_boot = corr(np.ones((1, len(ids)))), corr(weights)
    run = {c: range(i * len(SEEDS), (i + 1) * len(SEEDS)) for i, c in enumerate(CONDS)}

    def cross(r, a, b):  # mean correlation over pairs of runs with different seeds
        return np.mean([r[:, i, j] for p, i in enumerate(run[a]) for q, j in enumerate(run[b]) if p != q], axis=0)

    def overlap(r, a, b):
        return cross(r, a, b) / np.sqrt(cross(r, a, a) * cross(r, b, b))

    def stat(fn) -> dict:
        lo, hi = np.percentile(fn(r_boot), [2.5, 97.5])
        return {"point": round(float(fn(r_point)[0]), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}

    return {"checkpoint_vs_random": stat(lambda r: overlap(r, "A_plus", "B_plus")),
            "random_schedules": stat(lambda r: overlap(r, "B", "B_plus")),
            "difference": stat(lambda r: overlap(r, "B", "B_plus") - overlap(r, "A_plus", "B_plus")),
            "raw_different_seeds": {f"{a}~{b}": round(float(cross(r_point, a, b)[0]), 2)
                                    for a, b in (("A_plus", "A_plus"), ("B", "B"), ("B_plus", "B_plus"),
                                                 ("A_plus", "B_plus"), ("B", "B_plus"))}}


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        out = dict(zip(t3.FAMS, pool.map(one_model, t3.FAMS)))
    path = t3.R / "stats/item_overlap_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for fam, d in out.items():
        print(fam, d)


if __name__ == "__main__":
    main()
