"""Which detectable checkpoint estimates of Table 3 survive wider seed-aware intervals?

Resampling n=3 seeds with replacement gives, on average, only (n-1)/n = 2/3 of the seed variance. As an upper bound for the
correction, the whole variance (items and seeds) is multiplied by 3/2, i.e. each interval half-width by sqrt(3/2).
Rows with item-only intervals are not covered. Output: results/cluster/stats/seed_interval_check_cg.json
"""
from __future__ import annotations

import json

from langgap.stats import table3_cg as t3

STATS = t3.R / "stats"
FAMS = t3.FAMS


def load(name: str) -> dict:
    return json.loads((STATS / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    main_rows, blow, pref, acc = load("table3_cg_final")["rows"], load("blow_contrast_cg"), load("preferred_schedule_cg"), load("accuracy_contrast_cg")
    rows: dict = {}
    for key, s in main_rows.items():  # keys are "row|model"
        label, fam = key.split("|")
        if label in ("ckpt", "short", "shared", "logodds"):
            rows.setdefault(label, {})[fam] = s
    rows["grids with 1e-5"] = {f: blow[f]["contrast_extended_both"] for f in FAMS}
    rows["preferred schedule"] = pref["contrast"]
    rows["accuracy points"] = {f: acc[f]["accuracy_points"]["A_plus-B_plus"] for f in FAMS}
    same = load("checkpoint_language_effects_cg")["source_matched"]
    rows["same content"] = {f: same[f"{f}|all"]["mean"] for f in FAMS}
    rows["against 30 epochs"] = {f: load("checkpoint_vs_ep30_cg")[f]["A_plus-B_plus_ep30"] for f in FAMS}
    delex = load("delex_checkpoint_cg")
    rows["slot values replaced"] = {f: delex[f]["delex"] for f in FAMS}
    rows["slot values replaced minus original"] = {f: delex[f]["delex_minus_original"] for f in FAMS}
    rows["difference between models"] = {"gemma-xlmr": load("checkpoint_checks_cg")["between_models"]["gemma-xlmr"]}
    rows["original grid"] = {"xlmr": load("xlmr_original_grid_cg")["contrast"]["original"]}
    out = {}
    for label, cells in rows.items():
        for fam, s in cells.items():
            if not isinstance(s, dict) or "lo" not in s or s["lo"] * s["hi"] <= 0:
                continue
            w = 1.5 ** 0.5
            lo, hi = s["point"] - w * (s["point"] - s["lo"]), s["point"] + w * (s["hi"] - s["point"])
            out[f"{label}|{fam}"] = {"point": s["point"], "lo": round(lo, 2), "hi": round(hi, 2), "survives": lo * hi > 0}
    (STATS / "seed_interval_check_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
