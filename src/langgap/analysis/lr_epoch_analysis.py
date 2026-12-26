"""Separate learning rate from training length for the checkpoint models: gaps of A (5 epochs, 2e-5),
A_lr1e4 (5 epochs, 1e-4), and A_plus (15 epochs, tuned), three seeds, same paired bootstrap.
Output: results/cluster/stats/lr_epoch.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
CONDS = ("A", "A_lr1e4", "A_plus")
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 11)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"gaps": {}, "gap_means": {}, "contrasts": {}, "contrast_means": {}, "scores": {}}
    for fam in ("gemma", "qwen"):
        enc = {(c, l): bg.encode_seeds(sc, bg.neural_preds("full", c, l, fam)) for c in CONDS for l in [EN, *LANGS]}
        gap = lambda c, l, r: bg.seed_mean_f1(sc, enc[c, EN], r) - bg.seed_mean_f1(sc, enc[c, l], r)
        for c in CONDS:
            for l in [EN, *LANGS]:
                out["scores"][f"{fam}|{c}|{l}"] = round(float(bg.seed_mean_f1(sc, enc[c, l], None)[0]), 2)
            for l in LANGS:
                out["gaps"][f"{fam}|{c}|{l}"] = sc.stat(lambda r, c=c, l=l: gap(c, l, r))
            out["gap_means"][f"{fam}|{c}"] = sc.stat(lambda r, c=c: np.mean([gap(c, l, r) for l in LANGS], axis=0))
        for a, b in (("A", "A_lr1e4"), ("A_lr1e4", "A_plus"), ("A", "A_plus")):
            for l in LANGS:
                out["contrasts"][f"{fam}|{a}-{b}|{l}"] = sc.stat(lambda r, a=a, b=b, l=l: gap(a, l, r) - gap(b, l, r))
            out["contrast_means"][f"{fam}|{a}-{b}"] = sc.stat(
                lambda r, a=a, b=b: np.mean([gap(a, l, r) - gap(b, l, r) for l in LANGS], axis=0))
        print("done", fam, flush=True)
    target = bg.ROOT / "results/cluster/stats/lr_epoch.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
