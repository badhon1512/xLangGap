"""Checkpoint contrast (A+ minus B+) of the mean gap by intent frequency.

The intents are split into thirds by training count (identical across languages). Per-intent F1 is computed on all test
items; each gap averages it over the intents of one third. Seed-aware intervals: every replicate resamples the test items
within intents and the three seeds of each run. Common learning-rate grid.
Output: results/cluster/stats/checkpoint_by_frequency_cg.json
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

CONDS = ("A_plus", "B_plus")
SEEDS = (42, 43, 44)
CHUNK = 500


def one_model(fam: str) -> dict:
    ref = bg.read(t3.R / "tfidf/full" / f"word_{t3.EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1450))
    seed_rng = np.random.default_rng(bg.SEED + 1451)
    counts: dict[str, int] = {}
    with (bg.ROOT / "data/processed/massive8" / f"{t3.EN}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["partition"] == "train":
                counts[r["intent"]] = counts.get(r["intent"], 0) + 1
    thirds = np.array_split(np.array(sorted(sc.index, key=lambda lab: (counts.get(lab, 0), lab))), 3)
    groups = {n: np.array([sc.index[lab] for lab in t]) for n, t in zip(("rare", "mid", "frequent"), thirds)}
    groups["all"] = np.arange(sc.k)

    def group_f1(encoded, rows) -> dict[str, np.ndarray]:
        f1, present = bg.per_class_f1(sc, encoded, rows)
        return {n: (f1[:, m] * present[:, m]).sum(1) / present[:, m].sum(1) for n, m in groups.items()}

    def score(cond: str, loc: str) -> dict:
        encoded = bg.encode_seeds(sc, t3.preds(t3.model_dir(t3.main_dir(fam, cond), loc, fam)))
        assert encoded.shape[0] == len(SEEDS), (fam, cond, loc, encoded.shape)
        weights = seed_rng.multinomial(len(SEEDS), [1 / len(SEEDS)] * len(SEEDS), size=len(sc.samples)) / len(SEEDS)
        point = [group_f1(e, None) for e in encoded]
        reps = [[group_f1(e, sc.samples[i:i + CHUNK]) for i in range(0, len(sc.samples), CHUNK)] for e in encoded]
        return {n: (np.mean([p[n][0] for p in point]),
                    (weights.T * np.stack([np.concatenate([c[n] for c in r]) for r in reps])).sum(0)) for n in groups}

    f1 = {(c, l): score(c, l) for c in CONDS for l in t3.LOCS}

    def gap(cond: str, n: str, i: int):
        return f1[cond, t3.EN][n][i] - np.mean([f1[cond, l][n][i] for l in t3.SA], axis=0)

    def stat(point: float, reps: np.ndarray) -> dict:
        lo, hi = np.percentile(reps, [2.5, 97.5])
        return {"point": round(float(point), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    out: dict = {"groups": {n: {"intents": len(t), "train_min": counts[str(t[0])], "train_max": counts[str(t[-1])],
                                "test_items": int(np.isin(sc.gold, groups[n]).sum())}
                            for n, t in zip(("rare", "mid", "frequent"), thirds)}}
    for n in groups:
        out[n] = {c: stat(gap(c, n, 0), gap(c, n, 1)) for c in CONDS}
        out[n]["checkpoint"] = stat(gap("A_plus", n, 0) - gap("B_plus", n, 0), gap("A_plus", n, 1) - gap("B_plus", n, 1))
    return out


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        out = dict(zip(t3.FAMS, pool.map(one_model, t3.FAMS)))
    (t3.R / "stats/checkpoint_by_frequency_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for fam, d in out.items():
        for n in ("rare", "mid", "frequent", "all"):
            print(fam, n, d[n]["A_plus"]["point"], d[n]["B_plus"]["point"], d[n]["checkpoint"])
    print(out[t3.FAMS[0]]["groups"])


if __name__ == "__main__":
    main()
