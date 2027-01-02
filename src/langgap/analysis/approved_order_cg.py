"""Language order on all vs judge-approved test items, informative settings only.

Settings with all seven languages on the common grid, excluding MuRIL under A (which does not train): A for Gemma,
Qwen3, XLM-R and C+ for all four models (decoders: C+ without end token) = 7 settings. Per setting and language, the
English-minus-target Macro-F1 gap (seed mean) on all test items and on the language's judge-approved items (English
scored on the same items). Reports shrink counts, mean gaps, the median Spearman correlation between the full and
approved orders, and Kendall's W across settings for both orders.
Macro-F1 averages over the intents present in the scored items, as in langgap.stats.bootstrap_gaps.Scorer.
Output: results/cluster/stats/approved_order_cg_v2.json
With --all: all 23 settings of the ranking analysis (4 models x 6 conditions, MuRIL A excluded);
output results/cluster/stats/approved_order_all_cg_v2.json
(the files without _v2 also averaged over intents that were predicted but absent from the scored items)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA = t3.R, t3.EN, t3.SA


def kendall_w(ranks: np.ndarray) -> float:
    m, n = ranks.shape
    s = float(((ranks.sum(0) - m * (n + 1) / 2) ** 2).sum())
    return 12 * s / (m ** 2 * (n ** 3 - n))


def f1(runs, ids) -> float:
    gold = [runs[0][i][0] for i in ids]
    labels = sorted(set(gold))
    return float(np.mean([100 * f1_score(gold, [r[i][1] for i in ids], labels=labels, average="macro", zero_division=0)
                          for r in runs]))


def main() -> None:
    sub = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    all_mode = "--all" in sys.argv
    if all_mode:
        settings = [(f, c) for f in t3.FAMS for c in ("A", "A_plus", "B", "B_plus", "C", "C_plus")
                    if not (f == "muril" and c == "A")]
    else:
        settings = [(f, "A") for f in ("gemma", "qwen", "xlmr")] + [(f, "C_plus") for f in t3.FAMS]
    G, A = {}, {}
    for fam, cond in settings:
        rel = (("fp32/C_ne" if fam in t3.DEC else "full/C") if cond == "C" else t3.main_dir(fam, cond))
        runs = {l: t3.preds(t3.model_dir(rel, l, fam)) for l in [EN, *SA]}
        all_ids = sorted(runs[EN][0])
        G[fam, cond] = np.array([f1(runs[EN], all_ids) - f1(runs[l], all_ids) for l in SA])
        A[fam, cond] = np.array([f1(runs[EN], sorted(set(sub[l]["strict"]) & set(all_ids)))
                                 - f1(runs[l], sorted(set(sub[l]["strict"]) & set(all_ids))) for l in SA])
    full, appr = np.stack([G[s] for s in settings]), np.stack([A[s] for s in settings])
    out = {"settings": [f"{f}|{c}" for f, c in settings],
           "shrink": int((appr < full).sum()), "cases": int(full.size),
           "mean_full": round(float(full.mean()), 2), "mean_approved": round(float(appr.mean()), 2),
           "shrink_by_lang": {l: round(float((full[:, i] - appr[:, i]).mean()), 2) for i, l in enumerate(SA)},
           "median_spearman": round(float(np.median([spearmanr(full[k], appr[k]).statistic
                                                     for k in range(len(settings))])), 2),
           "W_full": round(kendall_w(np.stack([rankdata(x) for x in full])), 2),
           "W_approved": round(kendall_w(np.stack([rankdata(x) for x in appr])), 2)}
    print(json.dumps(out, indent=1))
    name = "approved_order_all_cg_v2.json" if all_mode else "approved_order_cg_v2.json"
    (R / "stats" / name).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
