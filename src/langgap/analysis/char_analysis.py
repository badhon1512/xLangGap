"""Character-level tokenizers vs. the 4k per-language subword tokenizers (both random weights, extended protocol).

C_char_plus: SentencePiece character tokenizer per language (293-365 entries), same start/end tokens as C_plus.
Comparison partner: decoders C_plus (4k unigram, end token, LR {1e-4, 3e-4}); encoders C_plus_cg (common grid),
matching the LR grid of their character runs. Statistics: paired intent-stratified bootstrap, seeds 42-44 averaged.
Output: results/cluster/stats/char_effect.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
if hasattr(bg, "FIXED"):
    bg.FIXED = False
PARTNER = {"gemma": "C_plus", "qwen": "C_plus", "xlmr": "C_plus_cg", "muril": "C_plus_cg"}
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 47)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"partner": PARTNER, "gap": {}, "diff": {}, "f1": {}}
    for fam, partner in PARTNER.items():
        enc = {}
        for c in ("C_char_plus", partner):
            for l in [EN, *LANGS]:
                p = bg.neural_preds("full", c, l, fam)
                if p is None:
                    raise SystemExit(f"missing {fam} {c} {l}")
                enc[c, l] = bg.encode_seeds(sc, p)
        f1 = lambda c, l, r: bg.seed_mean_f1(sc, enc[c, l], r)
        gap = lambda c, l, r: f1(c, EN, r) - f1(c, l, r)
        mean = lambda fn: (lambda r: np.mean([fn(l, r) for l in LANGS], axis=0))
        for c, tag in (("C_char_plus", "char"), (partner, "subword")):
            for l in LANGS:
                out["gap"][f"{fam}|{tag}|{l}"] = sc.stat(lambda r, c=c, l=l: gap(c, l, r))
            out["gap"][f"{fam}|{tag}|mean"] = sc.stat(mean(lambda l, r, c=c: gap(c, l, r)))
            for l in [EN, *LANGS]:
                out["f1"][f"{fam}|{tag}|{l}"] = round(float(f1(c, l, None)[0]), 2)
        for l in LANGS:  # positive: character tokenizer has the larger gap
            out["diff"][f"{fam}|{l}"] = sc.stat(lambda r, l=l: gap("C_char_plus", l, r) - gap(partner, l, r))
        out["diff"][f"{fam}|mean"] = sc.stat(mean(lambda l, r: gap("C_char_plus", l, r) - gap(partner, l, r)))
        out["diff"][f"{fam}|en_f1"] = sc.stat(lambda r: f1("C_char_plus", EN, r) - f1(partner, EN, r))
        out["diff"][f"{fam}|target_f1_mean"] = sc.stat(mean(lambda l, r: f1("C_char_plus", l, r) - f1(partner, l, r)))
        print("done", fam, out["gap"][f"{fam}|char|mean"], out["diff"][f"{fam}|mean"], flush=True)
    target = bg.ROOT / "results/cluster/stats/char_effect.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
