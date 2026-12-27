"""Qwen3 B+ gap minus character TF-IDF gap on the common learning-rate grid (CPU only).

tfidf_vs_models.py uses the decoders' original grids, where Qwen3 B+ selects a different rate. This script
repeats its comparison for Qwen3 B+ on the common grid (fp32/B_plus_cg): mean English-minus-target Macro-F1
gap over the seven languages, minus the character TF-IDF gap, seed-aware paired bootstrap with the same
random stream as tfidf_vs_models.py.
Output: results/cluster/stats/qwen_bplus_minus_char_cg.json
"""
from __future__ import annotations

import json

import numpy as np

from langgap.stats import bootstrap_gaps as bg

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 931)
    tf_dir = bg.ROOT / "results/cluster/tfidf/full"
    ref = bg.read(tf_dir / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    char = {l: bg.encode_seeds(sc, [bg.read(tf_dir / f"char_{l}.jsonl")]) for l in LOCS}
    preds = {l: bg.neural_preds("fp32", "B_plus_cg", l, "qwen") for l in LOCS}
    missing = [l for l, p in preds.items() if p is None]
    if missing:
        raise LookupError(missing)
    qwen = {l: bg.encode_seeds(sc, p) for l, p in preds.items()}

    def gap(enc):
        return lambda r: np.mean([bg.seed_mean_f1(sc, enc[EN], r) - bg.seed_mean_f1(sc, enc[l], r) for l in SA], axis=0)

    g_char, g_qwen = gap(char), gap(qwen)
    out = {"qwen|B_plus_cg_minus_char": sc.stat(lambda r: g_qwen(r) - g_char(r))}
    path = bg.ROOT / "results/cluster/stats/qwen_bplus_minus_char_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
