"""Precision check: compare the bfloat16 decoder runs (results/cluster/full) with the FP32-master-weight reruns
(results/cluster/fp32) on the full splits. For every condition with complete runs in both precisions (3 seeds, all
8 locales) we report, per model: English and mean target Macro-F1, the mean English-minus-target gap, and the
fp32-minus-bf16 change of the gap; and, for every contrast whose two conditions are complete, the contrast in both
precisions (paired intent-stratified bootstrap, B = 5000, seeds averaged).
Output: results/cluster/stats/precision_compare.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
LANGS, EN = bg.SOUTH_ASIAN, bg.EN
FAMS = ("gemma", "qwen")
CONDS = ("A", "A_lr1e4", "A_plus", "B", "B_plus", "C", "C_plus", "C_ne", "C_plus_ne")
CONTRASTS = (("A", "A_lr1e4"), ("A", "A_plus"), ("A_lr1e4", "A_plus"), ("A_plus", "B_plus"), ("B_plus", "C_plus"),
             ("B_plus", "C_plus_ne"), ("A_plus", "C_plus"), ("C", "C_plus"), ("B", "B_plus"), ("C_plus", "C_plus_ne"))
SCOPES = {"bf16": "full", "fp32": "fp32"}


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 101)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"seeds": list(bg.RUN_SEEDS), "conditions": {}, "contrasts": {}}
    for fam in FAMS:
        enc = {}
        for prec, scope in SCOPES.items():
            for c in CONDS:
                preds = {l: bg.neural_preds(scope, c, l, fam) for l in [EN, *LANGS]}
                if all(p is not None for p in preds.values()):
                    enc[prec, c] = {l: bg.encode_seeds(sc, p) for l, p in preds.items()}
        f1 = lambda prec, c, l, r: bg.seed_mean_f1(sc, enc[prec, c][l], r)
        gap = lambda prec, c, r: np.mean([f1(prec, c, EN, r) - f1(prec, c, l, r) for l in LANGS], axis=0)
        for c in CONDS:
            if ("bf16", c) not in enc or ("fp32", c) not in enc:
                continue
            row = {}
            for prec in SCOPES:
                row[prec] = {"en_f1": round(float(f1(prec, c, EN, None)[0]), 2),
                             "target_f1": round(float(np.mean([f1(prec, c, l, None)[0] for l in LANGS])), 2),
                             "gap": sc.stat(lambda r, prec=prec: gap(prec, c, r))}
            row["fp32_minus_bf16_gap"] = sc.stat(lambda r: gap("fp32", c, r) - gap("bf16", c, r))
            out["conditions"][f"{fam}|{c}"] = row
            print(fam, c, {p: (row[p]["en_f1"], row[p]["target_f1"], row[p]["gap"]["point"]) for p in SCOPES},
                  "diff", row["fp32_minus_bf16_gap"]["point"], flush=True)
        for a, b in CONTRASTS:
            if not all((p, x) in enc for p in SCOPES for x in (a, b)):
                continue
            out["contrasts"][f"{fam}|{a}-{b}"] = {
                p: sc.stat(lambda r, p=p: gap(p, a, r) - gap(p, b, r)) for p in SCOPES}
            print(fam, f"{a}-{b}", {p: (v["point"], v["lo"], v["hi"]) for p, v in out["contrasts"][f"{fam}|{a}-{b}"].items()}, flush=True)
    (bg.ROOT / "results/cluster/stats/precision_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
