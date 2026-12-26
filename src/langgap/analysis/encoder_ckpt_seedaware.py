"""Seed-aware encoder checkpoint contrasts (A+cg - B+cg, XLM-R and MuRIL; float32 runs in results/cluster/full). CPU only.
Output: results/cluster/stats/encoder_ckpt_seedaware.json"""
import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
bg.SEED_BOOT = True
SA, EN = bg.SOUTH_ASIAN, bg.EN


def main():
    rng = np.random.default_rng(bg.SEED + 919)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    enc = {(c, l, f): bg.encode_seeds(sc, bg.neural_preds("full", c, l, f))
           for f in ("xlmr", "muril") for c in ("A_plus_cg", "B_plus_cg") for l in [EN, *SA]}
    f1 = lambda c, l, f, r: bg.seed_mean_f1(sc, enc[c, l, f], r)
    gap = lambda c, f, r: np.mean([f1(c, EN, f, r) - f1(c, l, f, r) for l in SA], axis=0)
    out = {f: sc.stat(lambda r, f=f: gap("A_plus_cg", f, r) - gap("B_plus_cg", f, r)) for f in ("xlmr", "muril")}
    print(out)
    (bg.ROOT / "results/cluster/stats/encoder_ckpt_seedaware.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
