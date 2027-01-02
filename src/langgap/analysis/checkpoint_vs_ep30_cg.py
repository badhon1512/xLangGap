"""Checkpoint contrast against the longer-trained random-weight baseline: gap of A+ (15 epochs) minus gap of B+ (30 epochs).

Mean Macro-F1 gap over the seven targets, common learning-rate grid, seed-aware intervals, all four models, with the
15-epoch contrast from the same item and seed draws next to it. A+ has no 30-epoch runs.
Output: results/cluster/stats/checkpoint_vs_ep30_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.analysis.checkpoint_checks_cg import stat
from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R


def run_model(fam: str) -> dict:
    bg.SEED_BOOT = True
    bg._SEED_RNG = np.random.default_rng([bg.SEED + 1331, t3.FAMS.index(fam)])
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1330))
    dirs = {"A_plus": lambda l: t3.model_dir(t3.main_dir(fam, "A_plus"), l, fam),
            "B_plus": lambda l: t3.model_dir(t3.main_dir(fam, "B_plus"), l, fam),
            "B_plus_ep30": lambda l: R / "fp32/ep30/B_plus_cg" / l / fam}
    keep, gap = [], {}  # keep holds the arrays alive while the seed weights are keyed by their ids
    for c, path in dirs.items():
        f1 = {}
        for l in LOCS:
            p = t3.preds(path(l))
            assert p is not None, (fam, c, l)
            e = bg.encode_seeds(sc, p)
            keep.append(e)
            f1[l] = [bg.seed_mean_f1(sc, e, r) for r in (None, sc.samples)]
        gap[c] = [np.mean([f1[EN][i] - f1[l][i] for l in SA], axis=0) for i in (0, 1)]
    diff = lambda a, b: stat(float((gap[a][0] - gap[b][0])[0]), gap[a][1] - gap[b][1])
    return {"A_plus-B_plus": diff("A_plus", "B_plus"), "A_plus-B_plus_ep30": diff("A_plus", "B_plus_ep30")}


def main() -> None:
    with ProcessPoolExecutor(2) as pool:  # about 0.5 GB per model
        out = dict(zip(t3.FAMS, pool.map(run_model, t3.FAMS)))
    path = R / "stats/checkpoint_vs_ep30_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
