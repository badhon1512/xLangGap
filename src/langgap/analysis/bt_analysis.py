"""Translationese control: is the English advantage a source-language effect or a target-language effect?

For every target language l, the localized training/dev/test data were machine-translated back into English
(NLLB-200-distilled-1.3B, normalized to MASSIVE English style) and models were trained and scored on them (FP32,
same protocol). With original English (EN), back-translated English (BT_l), and the target (l) on the same test IDs:
    gap_orig = F1(EN) - F1(l)          the usual gap
    gap_bt   = F1(EN) - F1(BT_l)       what remains when the language is English again but the content is localized
    bt_minus_target = F1(BT_l) - F1(l) the part attributable to the target language itself (plus MT noise)
    share = gap_bt / gap_orig          (point estimate of the language means)
Reported on all test items and on the items all three judges approved for language l (strict subset).
Paired intent-stratified bootstrap, B = 5000, seeds 42-44. Output: results/cluster/stats/bt_analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 131)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    subsets = json.loads((bg.ROOT / "results/cluster/stats/test_subsets.json").read_text(encoding="utf-8"))
    idx = {i: k for k, i in enumerate(ids)}
    keep = {}
    for l in SA:
        m = np.zeros(len(ids), bool)
        m[[idx[i] for i in subsets[l]["strict"] if i in idx]] = True
        keep[l] = m
    out: dict = {"seeds": list(bg.RUN_SEEDS), "results": {}}
    for fam in ("gemma", "qwen"):
        for cond in ("A_plus", "B_plus"):
            en = bg.neural_preds("fp32", cond, EN, fam)
            tgt = {l: bg.neural_preds("fp32", cond, l, fam) for l in SA}
            bt = {l: bg.neural_preds("fp32/bt", cond, l, fam) for l in SA}
            langs = [l for l in SA if tgt[l] is not None and bt[l] is not None]
            if en is None or not langs:
                print("skip", fam, cond, "languages", langs, flush=True)
                continue
            E = bg.encode_seeds(sc, en)
            T = {l: bg.encode_seeds(sc, tgt[l]) for l in langs}
            B = {l: bg.encode_seeds(sc, bt[l]) for l in langs}
            for subset in ("all", "approved"):
                k = (lambda l: None) if subset == "all" else (lambda l: keep[l])
                f1 = lambda enc, l, r: bg.seed_mean_f1(sc, enc, r, k(l))
                g_orig = lambda l, r: f1(E, l, r) - f1(T[l], l, r)
                g_bt = lambda l, r: f1(E, l, r) - f1(B[l], l, r)
                mean = lambda fn: (lambda r: np.mean([fn(l, r) for l in langs], axis=0))
                res = {"languages": langs,
                       "gap_orig": sc.stat(mean(g_orig)), "gap_bt": sc.stat(mean(g_bt)),
                       "bt_minus_target": sc.stat(mean(lambda l, r: g_orig(l, r) - g_bt(l, r))),
                       "per_language": {l: {"gap_orig": sc.stat(lambda r, l=l: g_orig(l, r)),
                                            "gap_bt": sc.stat(lambda r, l=l: g_bt(l, r))} for l in langs}}
                res["share_remaining"] = round(res["gap_bt"]["point"] / res["gap_orig"]["point"], 3) if res["gap_orig"]["point"] else None
                out["results"][f"{fam}|{cond}|{subset}"] = res
                print(fam, cond, subset, len(langs), "orig", res["gap_orig"]["point"], "bt", res["gap_bt"]["point"],
                      "bt-minus-target", res["bt_minus_target"]["point"], "share", res["share_remaining"], flush=True)
    (bg.ROOT / "results/cluster/stats/bt_analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
