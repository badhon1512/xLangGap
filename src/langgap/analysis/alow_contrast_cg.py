"""Checkpoint contrast with the A+ learning-rate grid extended by 1e-5.

A+ (grid {1e-5, 2e-5, 1e-4, 3e-4}) minus B+ (common grid) mean English-minus-target gap, seed-aware 95% interval
(B = 5000), for the four models, next to the contrast on the common grid (A+ and B+ both on the common grid),
computed in the same bootstrap. Also reports which B+ languages select the lowest common-grid rate (2e-5), i.e.
where extending the B+ grid could change the selection.
Output: results/cluster/stats/alow_contrast_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.analysis import alow_cg as al  # noqa: E402
from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1208)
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
        a, alo, b = (enc(t3.main_dir(fam, "A_plus"), fam), enc(al.lo_dir(fam), fam),
                     enc(t3.main_dir(fam, "B_plus"), fam))
        bsel = {l: t3.selected(t3.model_dir(t3.main_dir(fam, "B_plus"), l, fam)) for l in LOCS}
        out[fam] = {"contrast_common": sc.stat(lambda r: gap(a, r) - gap(b, r)),
                    "contrast_extended_A": sc.stat(lambda r: gap(alo, r) - gap(b, r)),
                    "B_plus_at_2e-5": [l for l, v in bsel.items() if v is not None and abs(v - 2e-5) < 1e-12]}
        print(fam, out[fam], flush=True)
    path = R / "stats/alow_contrast_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
