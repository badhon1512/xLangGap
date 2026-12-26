"""Learning curve over training-set size: gaps at 25%, 50%, and 100% of the training split (A+ and B+, Gemma and
Qwen3, three seeds; original condition-specific LR grids, as in the main results).

Statistics (paired intent-stratified bootstrap over test items, seeds averaged, as in the main results):
  gap[fam|cond|frac|lang], gap[...|mean]; English and mean target Macro-F1 per fraction;
  change[fam|cond|frac-100|mean] = gap at frac minus gap at 100%;
  ckpt[fam|frac|mean] = A+ gap minus B+ gap at each fraction; relative gap (100-F1_t)/(100-F1_en) means.
Output: results/cluster/stats/learning_curve.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
FAMS = ("gemma", "qwen")
CONDS = ("A_plus", "B_plus")
FRACS = {25: "lc25", 50: "lc50", 100: "full"}
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 37)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"seeds": list(bg.RUN_SEEDS), "gap": {}, "f1": {}, "change": {}, "ckpt": {}, "relative": {},
                 "lr": {}}
    enc = {}
    for fam in FAMS:
        for cond in CONDS:
            for frac, scope in FRACS.items():
                for l in [EN, *LANGS]:
                    p = bg.neural_preds(scope, cond, l, fam)
                    assert p is not None, (scope, cond, l, fam)
                    enc[fam, cond, frac, l] = bg.encode_seeds(sc, p)
                    hits = list((bg.ROOT / "results/cluster" / scope / cond / l / fam).glob("*/selected_config.json"))
                    if hits:
                        out["lr"][f"{fam}|{cond}|{frac}|{l}"] = json.loads(hits[0].read_text())["learning_rate"]
    f1 = lambda k, r: bg.seed_mean_f1(sc, enc[k], r)
    gap = lambda fam, cond, frac, l, r: f1((fam, cond, frac, EN), r) - f1((fam, cond, frac, l), r)
    mgap = lambda fam, cond, frac, r: np.mean([gap(fam, cond, frac, l, r) for l in LANGS], axis=0)
    rel = lambda fam, cond, frac, r: np.mean(
        [(100 - f1((fam, cond, frac, l), r)) / (100 - f1((fam, cond, frac, EN), r)) for l in LANGS], axis=0)
    for fam in FAMS:
        for cond in CONDS:
            for frac in FRACS:
                for l in LANGS:
                    out["gap"][f"{fam}|{cond}|{frac}|{l}"] = sc.stat(lambda r, a=(fam, cond, frac, l): gap(*a, r))
                out["gap"][f"{fam}|{cond}|{frac}|mean"] = sc.stat(lambda r, a=(fam, cond, frac): mgap(*a, r))
                out["relative"][f"{fam}|{cond}|{frac}"] = sc.stat(lambda r, a=(fam, cond, frac): rel(*a, r))
                out["f1"][f"{fam}|{cond}|{frac}|en"] = round(float(f1((fam, cond, frac, EN), None)[0]), 2)
                out["f1"][f"{fam}|{cond}|{frac}|target_mean"] = round(float(np.mean(
                    [f1((fam, cond, frac, l), None)[0] for l in LANGS])), 2)
            for frac in (25, 50):
                out["change"][f"{fam}|{cond}|{frac}-100|mean"] = sc.stat(
                    lambda r, a=(fam, cond): mgap(*a, frac, r) - mgap(*a, 100, r))
                for l in LANGS:
                    out["change"][f"{fam}|{cond}|{frac}-100|{l}"] = sc.stat(
                        lambda r, a=(fam, cond), l=l, fr=frac: gap(*a, fr, l, r) - gap(*a, 100, l, r))
        for frac in FRACS:
            out["ckpt"][f"{fam}|{frac}|mean"] = sc.stat(
                lambda r, fr=frac: mgap(fam, "A_plus", fr, r) - mgap(fam, "B_plus", fr, r))
        print("done", fam, {k: v["point"] for k, v in out["gap"].items() if k.startswith(fam) and k.endswith("mean")},
              flush=True)
    target = bg.ROOT / "results/cluster/stats/learning_curve.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
