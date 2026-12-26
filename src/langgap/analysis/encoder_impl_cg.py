"""XLM-R minus MuRIL mean English-minus-target gap under C+ (same per-language tokenizer, random weights).

Recomputes the Appendix "Encoder Results" contrast on the current common-grid runs, seed-aware 95% interval
(B = 5000), and also reports both gaps. Output: results/cluster/stats/encoder_impl_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1215)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def enc(fam):
        rel = t3.main_dir(fam, "C_plus")
        p = {l: t3.preds(t3.model_dir(rel, l, fam)) for l in LOCS}
        assert all(v is not None for v in p.values()), fam
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def gap(e, r):
        return np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA], axis=0)

    x, m = enc("xlmr"), enc("muril")
    out = {"gap_xlmr_C_plus": sc.stat(lambda r: gap(x, r)),
           "gap_muril_C_plus": sc.stat(lambda r: gap(m, r)),
           "xlmr_minus_muril_C_plus": sc.stat(lambda r: gap(x, r) - gap(m, r))}
    print(out, flush=True)
    path = R / "stats/encoder_impl_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
