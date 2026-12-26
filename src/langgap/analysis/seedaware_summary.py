"""Seed-aware intervals for the rows of the main summary table (Table 2). CPU only, existing predictions.

Every replicate resamples test items (intent-stratified, paired across languages and conditions) and, for every run,
its three seeds with replacement (bootstrap_gaps.SEED_BOOT). Rows: checkpoint (A+ - B+), checkpoint at 25% data,
tokenizer (B+ - C+NE), protocol (A - A+), learning rate (A - A'), bf16 vs FP32 (A), delexicalized slots (B+),
language beyond back-translation (B+). Mean over the seven languages.
Output: results/cluster/stats/seedaware_summary.json (relative to bootstrap_gaps.ROOT).
FP32 runs live under results/cluster/fp32, the pure-bf16 runs under results/cluster/full.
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
    bg.SEED_BOOT = len(sys.argv) < 2 or sys.argv[1] != "items"  # "items": item-only bootstrap, to check point estimates
    rng = np.random.default_rng(bg.SEED + 171)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    cache: dict = {}

    def enc(scope, cond, loc, fam):
        k = (scope, cond, loc, fam)
        if k not in cache:
            p = bg.neural_preds(scope, cond, loc, fam)
            if p is None:
                raise LookupError(f"missing {k}")
            cache[k] = bg.encode_seeds(sc, p)
        return cache[k]

    def gap(scope, cond, fam, loc, en_scope=None):
        """EN - target gap; en_scope lets the English side come from another directory (back-translation)."""
        e_en = enc(en_scope or scope, cond, EN, fam)
        e_x = enc(scope, cond, loc, fam)
        return lambda r: bg.seed_mean_f1(sc, e_en, r) - bg.seed_mean_f1(sc, e_x, r)

    rows = {
        "checkpoint": (("fp32", "A_plus"), ("fp32", "B_plus")),
        "checkpoint_25": (("fp32/lc25", "A_plus"), ("fp32/lc25", "B_plus")),
        "tokenizer": (("fp32", "B_plus"), ("fp32", "C_plus_ne")),
        "protocol": (("fp32", "A"), ("fp32", "A_plus")),
        "learning_rate": (("fp32", "A"), ("fp32", "A_lr1e4")),
        "bf16_vs_fp32": (("full", "A"), ("fp32", "A")),
        "delex": (("fp32", "B_plus"), ("fp32/delex", "B_plus")),
        "beyond_bt": (("fp32", "B_plus"), ("fp32/bt", "B_plus")),
    }
    out: dict = {"seeds": list(bg.RUN_SEEDS), "seed_aware": bg.SEED_BOOT, "rows": {}}
    for name, ((s1, c1), (s2, c2)) in rows.items():
        for fam in ("gemma", "qwen"):
            try:
                g1 = {l: gap(s1, c1, fam, l) for l in SA}
                g2 = {l: gap(s2, c2, fam, l, en_scope="fp32" if s2 == "fp32/bt" else None) for l in SA}
                out["rows"][f"{name}|{fam}"] = sc.stat(lambda r: np.mean([g1[l](r) - g2[l](r) for l in SA], axis=0))
            except LookupError as err:
                out["rows"][f"{name}|{fam}"] = {"error": str(err)}
            print(name, fam, out["rows"][f"{name}|{fam}"], flush=True)
    path = bg.ROOT / "results/cluster/stats" / ("seedaware_summary.json" if bg.SEED_BOOT else "itemonly_summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
