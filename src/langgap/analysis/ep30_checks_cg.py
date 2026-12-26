"""30-epoch checks on the common learning-rate grid, four models.

For B+ and C+ (decoders: C+ without end token; encoders: C+ common grid), counts the final runs whose best dev
checkpoint is in one of the last three epochs (28-30), and compares the 30-epoch mean English-minus-target gap with
the 15-epoch gap (point estimates from test_metrics.json, mean over three seeds).
Output: results/cluster/stats/ep30_checks_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS, DEC = t3.R, t3.EN, t3.SA, t3.LOCS, t3.DEC
SEEDS = (42, 43, 44)


def ep30_dir(fam: str, cond: str) -> str:
    if cond == "B_plus":
        return "fp32/ep30/B_plus_cg"
    return "fp32/ep30/C_plus_ne" if fam in DEC else "fp32/ep30/C_plus_cg"


def runs(base: Path):
    """Per seed: (macro_f1 in points, best epoch) or None if a seed is missing."""
    out = []
    for s in SEEDS:
        tm = list(base.glob(f"*/final/seed{s}/test_metrics.json"))
        if not tm:
            return None
        f1 = json.loads(tm[0].read_text(encoding="utf-8"))
        f1 = f1.get("macro_f1", f1.get("test_macro_f1"))
        man = json.loads((tm[0].parent / "run_manifest.json").read_text(encoding="utf-8"))
        out.append((100 * f1 if f1 <= 1 else f1, float(man["best"]["epoch"])))
    return out


def gap(rel: str, fam: str):
    r = {l: runs(R / rel / l / fam) for l in LOCS}
    if any(v is None for v in r.values()):
        return None, None
    m = {l: np.mean([x[0] for x in v]) for l, v in r.items()}
    return float(m[EN] - np.mean([m[l] for l in SA])), r


def main() -> None:
    out, late, total = {}, 0, 0
    for cond in ("B_plus", "C_plus"):
        for fam in t3.FAMS:
            g30, r30 = gap(ep30_dir(fam, cond), fam)
            g15, _ = gap(t3.main_dir(fam, cond), fam)
            n_late = None
            if r30:
                eps = [x[1] for v in r30.values() for x in v]
                n_late = int(sum(e >= 28 for e in eps))
                late += n_late
                total += len(eps)
            out[f"{fam}|{cond}"] = {"gap_ep30": None if g30 is None else round(g30, 2),
                                    "gap_ep15": None if g15 is None else round(g15, 2),
                                    "diff": None if g30 is None or g15 is None else round(g30 - g15, 2),
                                    "runs_best_in_last3": n_late}
            print(cond, fam, out[f"{fam}|{cond}"])
    out["total"] = {"runs": total, "best_in_last3": late,
                    "max_abs_diff": max(abs(v["diff"]) for k, v in out.items() if k != "total" and v["diff"] is not None)}
    print(out["total"])
    path = R / "stats/ep30_checks_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
