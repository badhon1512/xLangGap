"""Compare the gap of the character TF-IDF classifier with each model's gap (CPU only).

Mean English-minus-target Macro-F1 gap over the seven languages for: character and word TF-IDF (one
deterministic fit), the decoders (Gemma, Qwen3; A+ and B+, FP32, original grids), and the encoders (XLM-R, MuRIL;
A+ and B+ on the common grid). Differences model gap - character TF-IDF gap, seed-aware paired bootstrap
(the TF-IDF fit has one "seed", so only its test items are resampled). Also log-odds gaps of each learner.
For Qwen3 B+ on the common grid see qwen_bplus_minus_char_cg.py.
Output: analysis/southasian_fp32/tfidf_vs_models.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 931)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def tfidf(feat):
        return {l: bg.encode_seeds(sc, [bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"{feat}_{l}.jsonl")]) for l in LOCS}

    def neural(fam, cond):
        if fam in ("gemma", "qwen"):
            bg.FIXED = False
            preds = {l: bg.neural_preds("fp32", cond, l, fam) for l in LOCS}
        else:
            bg.FIXED = True  # encoders: common grid (A_plus_cg, B_plus_cg)
            preds = {l: bg.neural_preds("full", cond, l, fam) for l in LOCS}
        bg.FIXED = False
        missing = [l for l, p in preds.items() if p is None]
        if missing:
            raise LookupError((fam, cond, missing))
        return {l: bg.encode_seeds(sc, p) for l, p in preds.items()}

    learners = {"tfidf_char": tfidf("char"), "tfidf_word": tfidf("word")}
    for fam in ("gemma", "qwen", "xlmr", "muril"):
        for cond in ("B_plus", "A_plus"):
            learners[f"{fam}|{cond}"] = neural(fam, cond)

    logit = lambda f: np.log(f / (100.0 - f))

    def gap(enc, lo=False):
        tr = logit if lo else (lambda x: x)
        return lambda r: np.mean([tr(bg.seed_mean_f1(sc, enc[EN], r)) - tr(bg.seed_mean_f1(sc, enc[l], r)) for l in SA], axis=0)

    out: dict = {"gap": {}, "logodds": {}, "minus_char": {}, "en_f1": {}, "tgt_f1": {}}
    G = {k: gap(v) for k, v in learners.items()}
    for k, v in learners.items():
        out["gap"][k] = sc.stat(G[k])
        out["logodds"][k] = sc.stat(gap(v, True))
        out["en_f1"][k] = round(float(bg.seed_mean_f1(sc, v[EN], None)[0]), 2)
        out["tgt_f1"][k] = round(float(np.mean([bg.seed_mean_f1(sc, v[l], None)[0] for l in SA])), 2)
        if k != "tfidf_char":
            out["minus_char"][k] = sc.stat(lambda r, k=k: G[k](r) - G["tfidf_char"](r))
        print(k, out["en_f1"][k], out["tgt_f1"][k], out["gap"][k], out["minus_char"].get(k), flush=True)
    path = bg.ROOT / "analysis/southasian_fp32/tfidf_vs_models.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
