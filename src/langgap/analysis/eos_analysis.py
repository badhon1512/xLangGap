"""Effect of the classified token in the per-language-tokenizer pipeline.

C_plus: per-language 4k tokenizer that appends start/end tokens; the model classifies from the end token.
C_plus_ne: identical tokenizers without the added end token (classifies from the last word token), LR from the
common grid {2e-5, 1e-4, 3e-4} (2e-5 is never selected, so the selectable rates match C_plus).
Statistics (paired intent-stratified bootstrap, seeds 42-44 averaged): gaps under both, their difference per language
and on average, English and target F1, and B+ - C+ with each variant (B+ on its original grid, as in the main text).
Output: results/cluster/stats/eos_effect.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
FAMS = ("gemma", "qwen")
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 43)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"gap": {}, "diff": {}, "f1": {}, "b_minus_c": {}}
    for fam in FAMS:
        enc = {(c, l): bg.encode_seeds(sc, bg.neural_preds("full", c, l, fam))
               for c in ("B_plus", "C_plus", "C_plus_ne") for l in [EN, *LANGS]}
        f1 = lambda c, l, r: bg.seed_mean_f1(sc, enc[c, l], r)
        gap = lambda c, l, r: f1(c, EN, r) - f1(c, l, r)
        mean = lambda fn: (lambda r: np.mean([fn(l, r) for l in LANGS], axis=0))
        for c in ("C_plus", "C_plus_ne"):
            for l in LANGS:
                out["gap"][f"{fam}|{c}|{l}"] = sc.stat(lambda r, c=c, l=l: gap(c, l, r))
            out["gap"][f"{fam}|{c}|mean"] = sc.stat(mean(lambda l, r, c=c: gap(c, l, r)))
            for l in [EN, *LANGS]:
                out["f1"][f"{fam}|{c}|{l}"] = round(float(f1(c, l, None)[0]), 2)
            out["b_minus_c"][f"{fam}|{c}|mean"] = sc.stat(mean(lambda l, r, c=c: gap("B_plus", l, r) - gap(c, l, r)))
        for l in LANGS:
            out["diff"][f"{fam}|{l}"] = sc.stat(lambda r, l=l: gap("C_plus", l, r) - gap("C_plus_ne", l, r))
        out["diff"][f"{fam}|mean"] = sc.stat(mean(lambda l, r: gap("C_plus", l, r) - gap("C_plus_ne", l, r)))
        out["diff"][f"{fam}|en_f1"] = sc.stat(lambda r: f1("C_plus_ne", EN, r) - f1("C_plus", EN, r))
        out["diff"][f"{fam}|target_f1_mean"] = sc.stat(mean(lambda l, r: f1("C_plus_ne", l, r) - f1("C_plus", l, r)))
        print("done", fam, out["diff"][f"{fam}|mean"], flush=True)
    target = bg.ROOT / "results/cluster/stats/eos_effect.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
