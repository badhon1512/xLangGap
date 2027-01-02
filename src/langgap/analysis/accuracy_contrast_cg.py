"""Checkpoint contrast (A+ minus B+) of the mean gap for both metrics on both scales, common learning-rate grid.

Table 3 reports the contrast in Macro-F1 points and in log-odds of accuracy, which changes the metric and the scale
together. This script adds accuracy points and log-odds of Macro-F1, so the two changes can be separated. Same runs,
seeds, item strata and seed-aware bootstrap as langgap.stats.table3_cg; each model has its own bootstrap draw.
Output: results/cluster/stats/accuracy_contrast_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R


def logit(x):
    return np.log(x / (100.0 - x))


def one_model(fam: str) -> dict:
    bg.SEED_BOOT = True
    k = t3.FAMS.index(fam)
    bg._SEED_RNG = np.random.default_rng([bg.SEED + 1229, k])  # own seed draws, whichever worker runs the model
    rng = np.random.default_rng([bg.SEED + 1228, k])
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold

    def acc(e, r):
        correct = (e == gold).astype(float)
        if r is None:
            return np.array([100 * correct.mean()])
        per_seed = np.stack([c[r].mean(1) * 100 for c in correct])
        return (bg._seed_weights(e, per_seed.shape[1]).T * per_seed).sum(0)

    # each run is scored once: value[metric, condition, language] = (point, replicates)
    value = {}
    for c in ("A_plus", "B_plus"):
        for l in LOCS:
            e = bg.encode_seeds(sc, t3.preds(t3.model_dir(t3.main_dir(fam, c), l, fam)))
            value["f1", c, l] = tuple(bg.seed_mean_f1(sc, e, r) for r in (None, sc.samples))
            value["accuracy", c, l] = tuple(acc(e, r) for r in (None, sc.samples))

    out = {}
    for metric in ("f1", "accuracy"):
        for sname, scale in (("points", lambda x: x), ("logodds", logit)):
            def gap(c, r):
                i = 0 if r is None else 1
                return np.mean([scale(value[metric, c, EN][i]) - scale(value[metric, c, l][i]) for l in SA], axis=0)

            out[f"{metric}_{sname}"] = {
                "A_plus": sc.stat(lambda r: gap("A_plus", r)), "B_plus": sc.stat(lambda r: gap("B_plus", r)),
                "A_plus-B_plus": sc.stat(lambda r: gap("A_plus", r) - gap("B_plus", r))}
    return out


def main() -> None:
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip(t3.FAMS, pool.map(one_model, t3.FAMS)))
    path = R / "stats/accuracy_contrast_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for fam, d in out.items():
        for k, v in d.items():
            print(fam, k, {c: (s["point"], s["lo"], s["hi"]) for c, s in v.items()})
    print("wrote", path)


if __name__ == "__main__":
    main()
