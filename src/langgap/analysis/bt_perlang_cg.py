"""Per-language back-translation summaries on the common learning-rate grid, four models.

Point estimates from test_metrics.json (mean over three seeds):
  EN-BT per language, averaged over 4 models x {A+, B+}; its mean for Dravidian vs Indo-Aryan languages;
  Spearman correlation of the per-language EN-BT with the chrF of back-translated vs original English
  (analysis/southasian_fp32/bt_quality.json);
  BT-target per language, model and condition (range and the largest cells).
Output: results/cluster/stats/bt_perlang_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA = t3.R, t3.EN, t3.SA
DRAV, IA = ("ta-IN", "te-IN", "kn-IN", "ml-IN"), ("hi-IN", "bn-BD", "ur-PK")


def f1(d: Path) -> float:
    vals = []
    for s in (42, 43, 44):
        tm = list(d.glob(f"*/final/seed{s}/test_metrics.json"))
        assert tm, d
        x = json.loads(tm[0].read_text(encoding="utf-8"))["macro_f1"]
        vals.append(100 * x if x <= 1 else x)
    return float(np.mean(vals))


def main() -> None:
    cells = {}
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            en = f1(t3.model_dir(t3.main_dir(fam, cond), EN, fam))
            for l in SA:
                tgt = f1(t3.model_dir(t3.main_dir(fam, cond), l, fam))
                bt = f1(R / f"fp32/bt/{cond}_cg" / l / fam)
                cells[f"{fam}|{cond}|{l}"] = {"en_bt": round(en - bt, 2), "bt_target": round(bt - tgt, 2)}
    en_bt = {l: float(np.mean([v["en_bt"] for k, v in cells.items() if k.endswith(l)])) for l in SA}
    chrf = {l: v["chrf"] for l, v in json.loads(
        (t3.bg.ROOT / "analysis/southasian_fp32/bt_quality.json").read_text(encoding="utf-8")).items()}
    rho = spearmanr([chrf[l] for l in SA], [en_bt[l] for l in SA]).statistic
    bt_t = sorted(((v["bt_target"], k) for k, v in cells.items()), reverse=True)
    out = {"en_bt_per_lang": {l: round(v, 2) for l, v in en_bt.items()},
           "en_bt_dravidian": round(float(np.mean([en_bt[l] for l in DRAV])), 2),
           "en_bt_indo_aryan": round(float(np.mean([en_bt[l] for l in IA])), 2),
           "chrf": chrf, "spearman_chrf_en_bt": round(float(rho), 2),
           "bt_target_range": [bt_t[-1][0], bt_t[0][0]], "bt_target_top5": bt_t[:5], "bt_target_bottom3": bt_t[-3:],
           "cells": cells}
    for k in ("en_bt_per_lang", "en_bt_dravidian", "en_bt_indo_aryan", "spearman_chrf_en_bt", "bt_target_range",
              "bt_target_top5", "bt_target_bottom3"):
        print(k, out[k])
    path = R / "stats/bt_perlang_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
