"""Is English an outlier or one end of a continuum?

For each of the 23 full-data settings (four models x A, B, A+, B+, C, C+; MuRIL under A excluded), compare
English's lead over the closest target (smallest gap) with the spread among the seven targets (largest minus smallest
gap), from the per-language point gaps in results/cluster/stats/appendix_d_cg.json. Point estimates only.
Output: results/cluster/stats/between_targets_cg.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

import numpy as np

R = REPO_ROOT / "results/cluster"
LANGS = ("hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN")


def main() -> None:
    gaps = json.loads((R / "stats/appendix_d_cg.json").read_text(encoding="utf-8"))["gap"]
    settings = sorted({tuple(k.split("|")[:2]) for k in gaps if k.split("|")[2] in LANGS})
    settings = [s for s in settings if s != ("muril", "A")]
    rows = {}
    for s in settings:
        g = np.array([gaps[f"{s[0]}|{s[1]}|{l}"]["point"] for l in LANGS])
        rows["|".join(s)] = {"min_gap": round(float(g.min()), 2), "spread": round(float(g.max() - g.min()), 2),
                            "lead_exceeds_spread": bool(g.min() > g.max() - g.min())}
    mins = [v["min_gap"] for v in rows.values()]
    spreads = [v["spread"] for v in rows.values()]
    out = {"settings": rows, "n": len(rows),
           "lead_exceeds_spread": sum(v["lead_exceeds_spread"] for v in rows.values()),
           "median_min_gap": round(float(np.median(mins)), 2), "median_spread": round(float(np.median(spreads)), 2),
           "min_gap_range": [min(mins), max(mins)], "spread_range": [min(spreads), max(spreads)]}
    (R / "stats/between_targets_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "settings"}, indent=1))


if __name__ == "__main__":
    main()
