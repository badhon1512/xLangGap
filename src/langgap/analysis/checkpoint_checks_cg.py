"""Two checks of the checkpoint contrast (A+ minus B+) of the mean Macro-F1 gap on the common learning-rate grid.

(1) without_tuning_seed: seeds 43 and 44 only, all four models, item-only intervals. seed_exclusion_checks.py does this
    for the decoders on their original grids, where Qwen3 B+ selects another learning rate for some languages.
(2) between_models: difference of the contrast between two models, seed-aware, with every model scored on the same item
    resamples. Two-sided bootstrap p-values with Holm's correction over the six pairs.
Output: results/cluster/stats/checkpoint_checks_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
MODES = {"without_tuning_seed": ((43, 44), False), "all_seeds": ((42, 43, 44), True)}


def contrast(task: tuple[str, str]):
    """Point estimate and replicates of the contrast for one model; the item draws are the same for all models."""
    fam, mode = task
    bg.RUN_SEEDS, bg.SEED_BOOT = MODES[mode]
    bg._SEED_W.clear()  # weights are keyed by object id, so arrays of an earlier task must not be reused
    bg._SEED_RNG = np.random.default_rng([bg.SEED + 1331, t3.FAMS.index(fam)])
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1330))
    keep, gap = [], {}  # keep holds the arrays alive while their ids are in use
    for c in ("A_plus", "B_plus"):
        f1 = {}
        for l in LOCS:
            e = bg.encode_seeds(sc, t3.preds(t3.model_dir(t3.main_dir(fam, c), l, fam)))
            keep.append(e)
            f1[l] = [bg.seed_mean_f1(sc, e, r) for r in (None, sc.samples)]
        gap[c] = [np.mean([f1[EN][i] - f1[l][i] for l in SA], axis=0) for i in (0, 1)]
    return float((gap["A_plus"][0] - gap["B_plus"][0])[0]), gap["A_plus"][1] - gap["B_plus"][1]


def stat(point: float, reps: np.ndarray) -> dict:
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))
    return {"point": round(point, 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2), "p_two_sided": round(float(p), 4)}


def main() -> None:
    tasks = [(f, m) for m in MODES for f in t3.FAMS]
    with ProcessPoolExecutor(4) as pool:
        res = dict(zip(tasks, pool.map(contrast, tasks)))
    out: dict = {"without_tuning_seed": {f: stat(*res[f, "without_tuning_seed"]) for f in t3.FAMS},
                 "all_seeds": {f: stat(*res[f, "all_seeds"]) for f in t3.FAMS}}
    pairs = {f"{a}-{b}": stat(res[a, "all_seeds"][0] - res[b, "all_seeds"][0], res[a, "all_seeds"][1] - res[b, "all_seeds"][1])
             for a, b in combinations(t3.FAMS, 2)}
    still = True
    for rank, k in enumerate(sorted(pairs, key=lambda k: pairs[k]["p_two_sided"])):
        still = still and pairs[k]["p_two_sided"] <= 0.05 / (len(pairs) - rank)
        pairs[k]["holm"] = still
    out["between_models"] = pairs
    path = R / "stats/checkpoint_checks_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
