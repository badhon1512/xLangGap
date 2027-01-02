"""Checkpoint contrast (A+ minus B+) of the mean gap on delexicalized data, common learning-rate grid, four models.

For each model: the contrast on the original data, on data with every slot value replaced by its type, and the
difference between the two contrasts. Mean over the seven targets, seed-aware 95% intervals (B = 5000), same item
resamples for both data versions. Each model has its own bootstrap draw.
Output: results/cluster/stats/delex_checkpoint_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R


def one_model(fam: str) -> dict:
    bg.SEED_BOOT = True
    k = t3.FAMS.index(fam)
    bg._SEED_RNG = np.random.default_rng([bg.SEED + 1301, k])
    rng = np.random.default_rng([bg.SEED + 1300, k])
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    value = {}
    for data in ("original", "delex"):
        for c in ("A_plus", "B_plus"):
            rel = t3.main_dir(fam, c) if data == "original" else f"fp32/delex/{c}_cg"
            for l in LOCS:
                p = t3.preds(R / rel / l / fam)
                assert p is not None, (rel, l, fam)
                e = bg.encode_seeds(sc, p)
                value[data, c, l] = tuple(bg.seed_mean_f1(sc, e, r) for r in (None, sc.samples))

    def contrast(data, r):
        i = 0 if r is None else 1
        gap = {c: np.mean([value[data, c, EN][i] - value[data, c, l][i] for l in SA], axis=0)
               for c in ("A_plus", "B_plus")}
        return gap["A_plus"] - gap["B_plus"]

    return {"original": sc.stat(lambda r: contrast("original", r)),
            "delex": sc.stat(lambda r: contrast("delex", r)),
            "delex_minus_original": sc.stat(lambda r: contrast("delex", r) - contrast("original", r))}


def main() -> None:
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip(t3.FAMS, pool.map(one_model, t3.FAMS)))
    path = R / "stats/delex_checkpoint_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for fam, d in out.items():
        for k, s in d.items():
            print(fam, k, s)
    print("wrote", path)


if __name__ == "__main__":
    main()
