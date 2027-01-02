"""XLM-R's checkpoint contrast on its original per-condition learning-rate grids (CPU only, reads stored predictions).

XLM-R was first tuned like the decoders: A+ on {2e-5, 1e-4}, B+ on {1e-4, 3e-4} (results/cluster/full/{A_plus,B_plus}). MuRIL was
tuned on the common grid only. Seed-aware 95% intervals (B = 5000), means over the seven targets:
  gap                 English - target Macro-F1 under A+ and B+ on both grids
  contrast            A+ gap - B+ gap on both grids
  gemma_minus_xlmr    Gemma's contrast (identical on both grids: same selected rates) minus XLM-R's original-grid contrast
  selected            learning rates that differ between the grids
Output: results/cluster/stats/xlmr_original_grid_cg.json (never overwritten)
"""
from __future__ import annotations

import json

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS
OUT = R / "stats/xlmr_original_grid_cg.json"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    bg.SEED_BOOT = True
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1401))
    n = len(ids)
    W = np.ones((len(sc.samples) + 1, n), np.float32)  # row 0: the point estimate
    for b, row in enumerate(sc.samples):
        W[b + 1] = np.bincount(row, minlength=n)
    G = np.eye(sc.k, dtype=np.float32)[sc.gold]
    gold_n = W @ G

    def macro(pred):
        P = np.zeros((n, sc.k), np.float32)
        ok = pred >= 0
        P[np.flatnonzero(ok), pred[ok]] = 1
        den = gold_n + W @ P
        f1 = np.where(den > 0, 2 * (W @ (G * P)) / np.maximum(den, 1), 0.0)
        pres = gold_n > 0
        return 100 * (f1 * pres).sum(1) / pres.sum(1)

    def vec(d):
        p = t3.preds(d)
        assert p is not None, d
        e = bg.encode_seeds(sc, p)
        s = np.stack([macro(x) for x in e])
        w = bg._seed_weights(e, s.shape[1] - 1).T
        return np.concatenate([[s[:, 0].mean()], (w * s[:, 1:]).sum(0)])

    def stat(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return {"point": bg.R2(v[0]), "lo": bg.R2(lo), "hi": bg.R2(hi)}

    dirs = {("xlmr", c, g): (lambda l, c=c, g=g: R / f"full/{c}{'_cg' if g == 'common' else ''}" / l / "xlmr")
            for c in ("A_plus", "B_plus") for g in ("common", "original")}
    dirs.update({("gemma", c, "common"): (lambda l, c=c: t3.model_dir(t3.main_dir("gemma", c), l, "gemma"))
                 for c in ("A_plus", "B_plus")})
    gap = {}
    for k, d in dirs.items():
        v = {l: vec(d(l)) for l in LOCS}
        gap[k] = np.mean([v[EN] - v[l] for l in SA], axis=0)
    con = {g: gap["xlmr", "A_plus", g] - gap["xlmr", "B_plus", g] for g in ("common", "original")}
    gem = gap["gemma", "A_plus", "common"] - gap["gemma", "B_plus", "common"]
    sel = {c: {l: {g: t3.selected(dirs["xlmr", c, g](l)) for g in ("common", "original")} for l in LOCS} for c in ("A_plus", "B_plus")}
    out = {"gap": {f"{c}|{g}": stat(gap["xlmr", c, g]) for c in ("A_plus", "B_plus") for g in ("common", "original")},
           "contrast": {g: stat(v) for g, v in con.items()},
           "gemma_minus_xlmr": {g: stat(gem - v) for g, v in con.items()},
           "selected": {c: {l: r for l, r in d.items() if r["common"] != r["original"]} for c, d in sel.items()}}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
