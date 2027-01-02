"""Robustness of the same-content contrast and of the cross-model difference (CPU only, reads stored predictions).

same_content       change of (BT English - target) from B+ to A+, mean over the seven targets: decoders on their original
                   learning-rate grids (seed-aware; Macro-F1, accuracy points, log-odds of accuracy), and all models without the
                   tuning seed 42 (common grid, item-only)
same_content_pairs difference of that change between models (common grid, seed-aware); decoders on original grids vs encoders
rates              languages whose selected learning rate differs between the two grids
gemma_minus_xlmr   difference of the usual checkpoint contrast (A+ gap - B+ gap) under other metrics, against the 30-epoch
                   B+ runs, and under the short schedule (seed-aware)
tfidf45            word and character TF-IDF gaps of the 45 other whitespace languages (item bootstrap): number of languages
                   above English, and number whose 95% interval lies entirely above or below English
Output: results/cluster/stats/same_content_checks_cg.json (never overwritten)
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from langgap.paper import fig_complexity as fc
from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

R, EN, SA, FAMS, DEC = t3.R, t3.EN, t3.SA, t3.FAMS, t3.DEC
OUT = R / "stats/same_content_checks_cg.json"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    bg.SEED_BOOT = True
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], np.random.default_rng(bg.SEED + 1231))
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

    @lru_cache(None)
    def scores(d: Path):
        p = t3.preds(d)
        assert p is not None, d
        e = bg.encode_seeds(sc, p)
        return e, np.stack([macro(x) for x in e]), np.stack([100 * (W @ (x == sc.gold).astype(np.float32)) / n for x in e])

    def vec(d, metric="f1", drop42=False):
        e, f1, acc = scores(d)
        s = f1 if metric == "f1" else acc
        if drop42:
            assert bg.RUN_SEEDS[0] == 42
            v = s[1:].mean(0)
        else:
            w = bg._seed_weights(e, s.shape[1] - 1).T
            v = np.concatenate([[s[:, 0].mean()], (w * s[:, 1:]).sum(0)])
        return np.log(v / (100 - v)) if metric == "log_odds" else v

    def stat(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        p = min(1.0, 2 * min(float((v[1:] <= 0).mean()), float((v[1:] >= 0).mean())))
        return {"point": bg.R2(v[0]), "lo": bg.R2(lo), "hi": bg.R2(hi), "p_two_sided": round(p, 4)}

    def target(fam, cond, loc, grid):
        return R / f"fp32/{cond}" / loc / fam if grid == "original" else t3.model_dir(t3.main_dir(fam, cond), loc, fam)

    def back(fam, cond, loc, grid):
        return R / f"fp32/bt/{cond}{'' if grid == 'original' else '_cg'}" / loc / fam

    def level(fam, cond, grid, **kw):
        return np.mean([vec(back(fam, cond, l, grid), **kw) - vec(target(fam, cond, l, grid), **kw) for l in SA], axis=0)

    def change(fam, grid="common", **kw):
        return level(fam, "A_plus", grid, **kw) - level(fam, "B_plus", grid, **kw)

    out: dict = {"same_content": {}, "same_content_pairs": {}, "rates": {}, "gemma_minus_xlmr": {}, "tfidf45": {}}
    for f in DEC:
        for m in ("f1", "accuracy", "log_odds"):
            out["same_content"][f"{f}|original_grid|{m}"] = stat(change(f, "original", metric=m))
        for c in ("A_plus", "B_plus"):
            out["same_content"][f"{f}|original_grid|level|{c}"] = stat(level(f, c, "original"))
            for kind, fn in (("target", target), ("bt", back)):
                sel = {l: (t3.selected(fn(f, c, l, "common")), t3.selected(fn(f, c, l, "original"))) for l in SA}
                out["rates"][f"{f}|{c}|{kind}"] = {l: {"common": a, "original": b} for l, (a, b) in sel.items() if a != b}
    base = {f: change(f) for f in FAMS}
    for f in FAMS:
        out["same_content"][f"{f}|common_grid"] = stat(base[f])
        out["same_content"][f"{f}|common_grid|without_seed42_item_only"] = stat(change(f, drop42=True))
    pairs = {f"{a}|{b}": stat(base[a] - base[b]) for a, b in combinations(FAMS, 2)}
    ok = True
    for k, key in enumerate(sorted(pairs, key=lambda q: pairs[q]["p_two_sided"])):
        ok = ok and pairs[key]["p_two_sided"] * (len(pairs) - k) < 0.05
        pairs[key]["holm"] = ok
    out["same_content_pairs"] = pairs
    for f in DEC:
        for e in ("xlmr", "muril"):
            out["same_content_pairs"][f"{f}_original_grid|{e}"] = stat(change(f, "original") - base[e])

    def gap(fam, d, metric):
        return np.mean([vec(d(fam, EN), metric) - vec(d(fam, l), metric) for l in SA], axis=0)

    main_d = lambda c: lambda fam, l: t3.model_dir(t3.main_dir(fam, c), l, fam)
    ep30 = lambda fam, l: R / "fp32/ep30/B_plus_cg" / l / fam
    for name, m, a, b in (("main", "f1", "A_plus", None), ("accuracy", "accuracy", "A_plus", None),
                          ("log_odds", "log_odds", "A_plus", None), ("random_30_epochs", "f1", "A_plus", ep30),
                          ("short_schedule", "f1", "A", main_d("B"))):
        d = {f: gap(f, main_d(a), m) - gap(f, b or main_d("B_plus"), m) for f in ("gemma", "xlmr")}
        out["gemma_minus_xlmr"][name] = stat(d["gemma"] - d["xlmr"])

    locs = [l for l in fc.type_token_ratios() if l != EN and all(fc.tfidf_predictions(f, l) for f in ("word", "char"))]
    for feat in ("word", "char"):
        def tf(loc):
            p = bg.read(fc.tfidf_predictions(feat, loc))
            return macro(bg.encode_seeds(sc, [p])[0])
        en = tf(EN)
        diff = {l: en - tf(l) for l in locs}
        g = {l: stat(v) for l, v in diff.items()}
        bounds = {l: np.percentile(v[1:], [2.5, 97.5]) for l, v in diff.items()}  # unrounded, for the counts
        above = sorted((l for l in locs if g[l]["point"] < 0), key=lambda l: g[l]["point"])
        out["tfidf45"][feat] = {"n": len(locs), "above_english": above,
                                "detectably_above": [l for l in locs if bounds[l][1] < 0],
                                "n_detectably_below": int(sum(bounds[l][0] > 0 for l in locs)), "gaps": g}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
