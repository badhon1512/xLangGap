"""Fill the missing 30-epoch cells of Table 2 without recomputing the other cells.

Computes the B+ 30-epoch summary (common grid) only for models whose cell in table2_cg.json is empty, with the same
Scorer setup as table2_cg.py, and writes results/cluster/stats/table2_cg_final.json (table2_cg.json is not changed).
The 30-epoch column shows point estimates, which do not depend on the bootstrap draw; intervals are stored as well.
Then rebuilds tables_sa/learners_cg.tex from the merged file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.paper import table2_cg as t2  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS


def main() -> None:
    old = json.loads((R / "stats/table2_cg.json").read_text(encoding="utf-8"))
    missing = [f for f in t3.FAMS if old.get(f"{f}|B_plus_ep30") is None]
    print("missing 30-epoch cells:", missing)
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1202)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out = dict(old)
    for fam in missing:
        p = {l: t3.preds(R / "fp32/ep30/B_plus_cg" / l / fam) for l in LOCS}
        if any(v is None for v in p.values()):
            print(fam, "incomplete, left empty")
            continue
        e = {l: bg.encode_seeds(sc, v) for l, v in p.items()}
        en = float(bg.seed_mean_f1(sc, e[EN], None)[0])
        tgt = float(np.mean([bg.seed_mean_f1(sc, e[l], None)[0] for l in SA]))
        gap = sc.stat(lambda r: np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA],
                                        axis=0))
        out[f"{fam}|B_plus_ep30"] = {"en": round(en, 2), "tgt": round(tgt, 2), "gap": gap}
        print(fam, out[f"{fam}|B_plus_ep30"])
    path = R / "stats/table2_cg_final.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)
    t2.write_tex(out)


if __name__ == "__main__":
    main()
