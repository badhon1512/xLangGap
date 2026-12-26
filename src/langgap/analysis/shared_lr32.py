"""FP32 shared-learning-rate check, three seeds.

For each decoder condition, one learning rate (the majority selection) is shared by all languages. Languages that
selected it use the main FP32 runs (results/cluster/fp32/<cond>); the others use seeds 42-44 trained at the shared rate
(results/cluster/fp32shlr/<cond>; seed 42 = the reused tuning run). We compare the mean gap and the main contrasts
with per-language selection (paired intent-stratified bootstrap). Output: results/cluster/stats/shared_lr32.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
LANGS, EN = bg.SOUTH_ASIAN, bg.EN
SHARED = {("gemma", "A_plus"): ["ur-PK", "ml-IN"], ("gemma", "B_plus"): ["en-US", "bn-BD", "ur-PK", "kn-IN"],
          ("gemma", "C_plus_ne"): ["hi-IN", "ur-PK"], ("qwen", "C_plus_ne"): ["en-US", "ta-IN"],
          ("qwen", "A_plus"): [], ("qwen", "B_plus"): []}  # Qwen3 A+ and B+ already select one rate everywhere


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 141)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    enc = {}
    for (fam, cond), redo in SHARED.items():
        for l in [EN, *LANGS]:
            enc[fam, cond, "sel", l] = bg.encode_seeds(sc, bg.neural_preds("fp32", cond, l, fam))
            scope = "fp32shlr" if l in redo else "fp32"
            enc[fam, cond, "shared", l] = bg.encode_seeds(sc, bg.neural_preds(scope, cond, l, fam))
    f1 = lambda k, l, r: bg.seed_mean_f1(sc, enc[(*k, l)], r)
    gap = lambda fam, cond, v, r: np.mean([f1((fam, cond, v), EN, r) - f1((fam, cond, v), l, r) for l in LANGS], axis=0)
    out = {"gaps": {}, "contrasts": {}}
    for (fam, cond) in SHARED:
        for v in ("sel", "shared"):
            out["gaps"][f"{fam}|{cond}|{v}"] = sc.stat(lambda r, v=v: gap(fam, cond, v, r))
        out["gaps"][f"{fam}|{cond}|shared-minus-sel"] = sc.stat(lambda r: gap(fam, cond, "shared", r) - gap(fam, cond, "sel", r))
    for fam in ("gemma", "qwen"):
        for a, b in (("A_plus", "B_plus"), ("B_plus", "C_plus_ne")):
            for v in ("sel", "shared"):
                out["contrasts"][f"{fam}|{a}-{b}|{v}"] = sc.stat(lambda r, v=v: gap(fam, a, v, r) - gap(fam, b, v, r))
    for k, v in {**out["gaps"], **out["contrasts"]}.items():
        print(k, v["point"], [v["lo"], v["hi"]], flush=True)
    (bg.ROOT / "results/cluster/stats/shared_lr32.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
