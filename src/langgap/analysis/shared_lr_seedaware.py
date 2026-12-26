"""Seed-aware checkpoint contrasts with one learning rate shared by all languages, including A - B+ at a shared rate.
A uses 2e-5 for every language; B+ and A+ use the shared (majority) rate as in shared_lr32.py. CPU only.
Output: results/cluster/stats/shared_lr_seedaware.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.analysis.shared_lr32 import SHARED  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
bg.SEED_BOOT = True
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 717)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    enc = {}
    for fam in ("gemma", "qwen"):
        for l in [EN, *LANGS]:
            enc[fam, "A", l] = bg.encode_seeds(sc, bg.neural_preds("fp32", "A", l, fam))
            for cond in ("A_plus", "B_plus"):
                scope = "fp32shlr" if l in SHARED[fam, cond] else "fp32"
                enc[fam, cond, l] = bg.encode_seeds(sc, bg.neural_preds(scope, cond, l, fam))
    f1 = lambda fam, c, l, r: bg.seed_mean_f1(sc, enc[fam, c, l], r)
    gap = lambda fam, c, r: np.mean([f1(fam, c, EN, r) - f1(fam, c, l, r) for l in LANGS], axis=0)
    out = {}
    for fam in ("gemma", "qwen"):
        for a in ("A", "A_plus"):
            out[f"{fam}|{a}-B_plus|shared"] = sc.stat(lambda r, a=a: gap(fam, a, r) - gap(fam, "B_plus", r))
            print(fam, a, out[f"{fam}|{a}-B_plus|shared"], flush=True)
    (bg.ROOT / "results/cluster/stats/shared_lr_seedaware.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
