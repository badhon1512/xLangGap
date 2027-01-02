"""XLM-R minus MuRIL mean English-minus-target gap under C+ (same per-language tokenizer, random weights).

Recomputes the Appendix "Encoder Results" contrast on the current common-grid runs, seed-aware 95% interval
(B = 5000), and also reports both gaps. Output: results/cluster/stats/encoder_impl_cg.json
With --shared, MuRIL's runs that selected another rate than 2e-5 (English, Tamil) are replaced by its runs at 2e-5, the rate
XLM-R selects for every language. Output: results/cluster/stats/encoder_impl_shared_cg.json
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
    shared = "--shared" in sys.argv
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1215)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def enc(fam):
        rel = t3.main_dir(fam, "C_plus")
        dirs = {l: t3.model_dir(rel, l, fam) for l in LOCS}
        if shared:
            dirs = {l: d if t3.selected(d) == 2e-5 else R / "cgshlr/C_plus_cg" / l / fam for l, d in dirs.items()}
            print(fam, "runs at 2e-5 taken from cgshlr:", [l for l, d in dirs.items() if "cgshlr" in d.parts])
        p = {l: t3.preds(d) for l, d in dirs.items()}
        assert all(v is not None for v in p.values()), fam
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def gap(e, r):
        return np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA], axis=0)

    x, m = enc("xlmr"), enc("muril")
    out = {"gap_xlmr_C_plus": sc.stat(lambda r: gap(x, r)),
           "gap_muril_C_plus": sc.stat(lambda r: gap(m, r)),
           "xlmr_minus_muril_C_plus": sc.stat(lambda r: gap(x, r) - gap(m, r))}
    print(out, flush=True)
    path = R / f"stats/encoder_impl{'_shared' if shared else ''}_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
