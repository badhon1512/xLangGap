"""Exploratory: correlation over the seven target languages between per-language English gaps of two settings,
with intervals from the same intent-stratified item bootstrap (5,000 replicates; seeds averaged, not resampled).
Also correlation of each setting's gaps with the target languages' test unseen-word rates (fixed covariate).
Output: analysis/southasian_fp32/seven_lang_correlations.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
EN = "en-US"
T = ("bn-BD", "hi-IN", "ur-PK", "kn-IN", "ml-IN", "ta-IN", "te-IN")
ROOT = bg.ROOT
SETTINGS = [("gemma", c) for c in ("A", "B", "C", "A_plus", "B_plus", "C_plus")] + \
           [("qwen", c) for c in ("A", "B", "C", "A_plus", "B_plus", "C_plus")]
PAIRS = [(("gemma", "A"), ("qwen", "A")), (("gemma", "A_plus"), ("qwen", "A_plus")),
         (("gemma", "B"), ("qwen", "B")), (("gemma", "B_plus"), ("qwen", "B_plus")),
         (("gemma", "C"), ("qwen", "C")), (("gemma", "C_plus"), ("qwen", "C_plus")),
         (("gemma", "A"), ("gemma", "B")), (("qwen", "A"), ("qwen", "B")),
         (("gemma", "A_plus"), ("gemma", "B_plus")), (("qwen", "A_plus"), ("qwen", "B_plus")),
         (("gemma", "C"), ("tfidf", "word")), (("qwen", "C"), ("tfidf", "word")),
         (("gemma", "C_plus"), ("tfidf", "word")), (("qwen", "C_plus"), ("tfidf", "word")),
         (("gemma", "B"), ("tfidf", "word")), (("qwen", "B"), ("tfidf", "word"))]


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b: languages x replicates -> correlation per replicate"""
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 11)
    ref = bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    full = np.arange(len(ids))[None, :]
    rows = np.concatenate([full, sc.samples])  # row 0 = point estimate
    G = {}
    for fam, cond in SETTINGS:
        f = {}
        for loc in (EN,) + T:
            e = bg.encode_seeds(sc, bg.neural_preds("fp32", cond, loc, fam))
            f[loc] = np.mean([sc.macro_f1(x, rows) for x in e], axis=0)
        G[(fam, cond)] = np.stack([f[EN] - f[l] for l in T])  # 7 x (1+B)
        print("done", fam, cond, flush=True)
    f = {l: sc.macro_f1(sc.encode(bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{l}.jsonl")), rows) for l in (EN,) + T}
    G[("tfidf", "word")] = np.stack([f[EN] - f[l] for l in T])
    oov = json.loads((ROOT / "analysis/southasian/tokens_words.json").read_text(encoding="utf-8"))["word_stats"]
    O = np.array([oov[l]["test_oov_token_rate"] for l in T])[:, None].repeat(rows.shape[0], 1)
    out = {"pairs": {}, "oov": {}}
    for a, b in PAIRS:
        r = corr_rows(G[a], G[b])
        out["pairs"][f"{'|'.join(a)} vs {'|'.join(b)}"] = bg._stat(r[0], r[1:])
    for k in G:
        r = corr_rows(G[k], O)
        out["oov"]["|".join(k)] = bg._stat(r[0], r[1:])
    path = ROOT / "analysis/southasian_fp32/seven_lang_correlations.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
