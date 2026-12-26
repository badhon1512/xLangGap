"""Relative-error gaps for the seven-language paper (CPU, existing FP32 predictions).

For each model x condition: English error rate e_EN = 1 - accuracy, target error rate e_l; relative error gap
  R = mean over the seven targets of (e_l - e_EN) / e_EN   (in %; 50 means the targets make 1.5x as many errors)
plus the same for the Indo-Aryan and Dravidian means, the checkpoint contrasts A-B and A+-B+ of R, and the point
gap and family means of the Macro-F1 gaps. Errors are averaged over seeds; 5,000 intent-stratified item
bootstrap replicates; each replicate also resamples the three seeds of every run (seed-aware).
Output: analysis/southasian_fp32/seven_lang_relerr.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
EN = "en-US"
IA = ("bn-BD", "hi-IN", "ur-PK")
DR = ("kn-IN", "ml-IN", "ta-IN", "te-IN")
T = IA + DR
CONDS = ("A", "B", "C", "A_plus", "B_plus", "C_plus")
ROOT = bg.ROOT


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 21)
    srng = np.random.default_rng(bg.SEED + 22)
    ref = bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    rows = np.concatenate([np.arange(len(ids))[None, :], sc.samples])
    out: dict = {}
    R = {}
    for fam in ("gemma", "qwen"):
        for cond in CONDS:
            err = {}
            for loc in (EN,) + T:
                e = bg.encode_seeds(sc, bg.neural_preds("fp32", cond, loc, fam))
                wrong = (e != sc.gold[None, :])                   # seeds x items
                per_seed = np.stack([w[rows].mean(1) for w in wrong])  # seeds x (1+B)
                wts = srng.multinomial(3, [1 / 3] * 3, size=per_seed.shape[1]) / 3  # (1+B) x seeds, own draw per run
                wts[0] = 1 / 3                                     # point estimate: plain seed mean
                err[loc] = (wts.T * per_seed).sum(0)              # seed-aware
            rel = {l: 100 * (err[l] - err[EN]) / err[EN] for l in T}
            for name, group in (("mean7", T), ("indo_aryan", IA), ("dravidian", DR)):
                r = np.mean([rel[l] for l in group], axis=0)
                out[f"{fam}|{cond}|{name}"] = bg._stat(r[0], r[1:])
                R[(fam, cond, name)] = r
            out[f"{fam}|{cond}|err_en"] = round(float(100 * err[EN][0]), 2)
            out[f"{fam}|{cond}|err_tgt"] = round(float(100 * np.mean([err[l][0] for l in T])), 2)
            print(fam, cond, out[f"{fam}|{cond}|mean7"], flush=True)
        for c1, c2 in (("A", "B"), ("A_plus", "B_plus")):
            d = R[(fam, c1, "mean7")] - R[(fam, c2, "mean7")]
            out[f"{fam}|{c1}-{c2}|mean7"] = bg._stat(d[0], d[1:])
    path = ROOT / "analysis/southasian_fp32/seven_lang_relerr_seedaware.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if "-" in k.split("|")[1]}, indent=1))


if __name__ == "__main__":
    main()
