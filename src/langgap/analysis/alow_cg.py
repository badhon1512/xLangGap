"""A+ robustness check: learning-rate grid extended by 1e-5, four models.

A+ with the grid {1e-5, 2e-5, 1e-4, 3e-4} (selection on dev Macro-F1 with seed 42, as in the main runs) against A+ on
the common grid {2e-5, 1e-4, 3e-4}. Per model: English and mean target Macro-F1, mean English-minus-target gap with
seed-aware 95% interval, the change in the gap (extended minus common grid) with its interval, and how many of the
eight languages select 1e-5.
Output: results/cluster/stats/alow_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS, DEC = t3.R, t3.EN, t3.SA, t3.LOCS, t3.DEC


def lo_dir(fam: str) -> str:
    return "fp32/A_plus_cglo" if fam in DEC else "full/A_plus_cglo"


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1205)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def enc(rel, fam):
        p = {l: t3.preds(t3.model_dir(rel, l, fam)) for l in LOCS}
        assert all(v is not None for v in p.values()), (rel, fam)
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def gap(e, r):
        return np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA], axis=0)

    out = {}
    for fam in t3.FAMS:
        cur, lo = enc(t3.main_dir(fam, "A_plus"), fam), enc(lo_dir(fam), fam)
        lrs = {l: t3.selected(t3.model_dir(lo_dir(fam), l, fam)) for l in LOCS}
        res = {"n_select_1e-5": sum(1 for v in lrs.values() if v is not None and abs(v - 1e-5) < 1e-12),
               "selected": lrs}
        for name, e in (("common", cur), ("extended", lo)):
            res[name] = {"en": round(float(bg.seed_mean_f1(sc, e[EN], None)[0]), 2),
                         "tgt": round(float(np.mean([bg.seed_mean_f1(sc, e[l], None)[0] for l in SA])), 2),
                         "gap": sc.stat(lambda r, e=e: gap(e, r))}
        res["change"] = sc.stat(lambda r: gap(lo, r) - gap(cur, r))
        out[fam] = res
        print(fam, res["n_select_1e-5"], res["common"]["gap"]["point"], res["extended"]["en"], res["extended"]["gap"],
              res["change"], flush=True)
    path = R / "stats/alow_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
