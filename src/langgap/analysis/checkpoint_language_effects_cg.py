"""Three follow-up contrasts from stored predictions (CPU only, reads results only; common learning-rate grid).

Seed-aware percentile intervals (B = 5000, intent-stratified items, seeds resampled per run), means over the seven targets:
  source_matched[fam|subset]  change of (BT English - target) from B+ to A+: how much more the checkpoint raises
                              (positive: less) scores on target text than on its English back-translation; per language too;
                              also in accuracy points and log-odds of accuracy (all items), and Holm's correction over models
  label_budget[fam|cond|frac] F1(English trained on frac% of the data) - mean F1(targets trained on all data)
  shift_agreement[f1|f2]      Pearson r over the seven targets between the checkpoint shifts (A+ gap - B+ gap) of two
                              models, with an exact two-sided permutation p-value and the bootstrap interval of r;
                              the shifts of both models use the same resampled items, as in the point estimate
Output: results/cluster/stats/checkpoint_language_effects_cg.json (never overwritten)
"""
from __future__ import annotations

import json
from itertools import combinations, permutations

import numpy as np

from langgap.stats import bootstrap_gaps as bg
from langgap.stats import table3_cg as t3

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS
OUT = R / "stats/checkpoint_language_effects_cg.json"


def pearson(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1231)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    subsets = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    idx = {i: k for k, i in enumerate(ids)}
    keep = {}
    for l in SA:
        m = np.zeros(len(ids), bool)
        m[[idx[i] for i in subsets[l]["strict"] if i in idx]] = True
        keep[l] = m

    def enc(dirs):
        p = {l: t3.preds(d) for l, d in dirs.items()}
        assert all(v is not None for v in p.values()), list(dirs.values())[0]
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    # Resampling counts per item: Macro-F1 of all replicates by matrix products, equal to Scorer.macro_f1
    n = len(ids)
    W = np.zeros((len(sc.samples) + 1, n), np.float32)
    W[0] = 1  # row 0: the point estimate
    for b, row in enumerate(sc.samples):
        W[b + 1] = np.bincount(row, minlength=n)
    G = np.eye(sc.k, dtype=np.float32)[sc.gold]

    def macro(pred, mask):
        P = np.zeros((n, sc.k), np.float32)
        ok = pred >= 0
        P[np.flatnonzero(ok), pred[ok]] = 1
        if mask is None:
            g, tp, pn = W @ G, W @ (G * P), W @ P
        else:
            m = mask[:, None].astype(np.float32)
            g, tp, pn = W @ (G * m), W @ (G * P * m), W @ (P * m)
        den = g + pn
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
        pres = g > 0
        return 100 * (f1 * pres).sum(1) / pres.sum(1)

    def vec(e, mask=None):
        """Point estimate followed by the seed-aware replicates (one seed draw per run, as in bootstrap_gaps)."""
        s = np.stack([macro(x, mask) for x in e])
        w = bg._seed_weights(e, s.shape[1] - 1).T
        return np.concatenate([[s[:, 0].mean()], (w * s[:, 1:]).sum(0)])

    def stat(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        p = min(1.0, 2 * min(float((v[1:] <= 0).mean()), float((v[1:] >= 0).mean())))
        return {"point": bg.R2(v[0]), "lo": bg.R2(lo), "hi": bg.R2(hi), "p_two_sided": round(p, 4)}

    M, Bt, FM, FB = {}, {}, {}, {}
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            M[fam, cond] = enc({l: t3.model_dir(t3.main_dir(fam, cond), l, fam) for l in LOCS})
            Bt[fam, cond] = enc({l: R / f"fp32/bt/{cond}_cg" / l / fam for l in SA})
            FM[fam, cond] = {l: vec(M[fam, cond][l]) for l in LOCS}
            FB[fam, cond] = {l: vec(Bt[fam, cond][l]) for l in SA}
    def acc(e):
        s = np.stack([100 * (W @ (x == sc.gold).astype(np.float32)) / n for x in e])
        w = bg._seed_weights(e, s.shape[1] - 1).T
        return np.concatenate([[s[:, 0].mean()], (w * s[:, 1:]).sum(0)])

    e = M["gemma", "A_plus"][SA[0]]
    check = bg.seed_mean_f1(sc, e, sc.samples[:200], keep[SA[0]])
    assert np.allclose(check, vec(e, keep[SA[0]])[1:201], atol=1e-3), "fast Macro-F1 differs from Scorer.macro_f1"

    out: dict = {"source_matched": {}, "bt_minus_target": {}, "label_budget": {}, "shift_agreement": {}}
    for fam in t3.FAMS:
        for subset in ("all", "approved"):
            d = {}
            for cond in ("A_plus", "B_plus"):
                for l in SA:
                    d[cond, l] = (FB[fam, cond][l] - FM[fam, cond][l] if subset == "all" else
                                  vec(Bt[fam, cond][l], keep[l]) - vec(M[fam, cond][l], keep[l]))
                out["bt_minus_target"][f"{fam}|{cond}|{subset}"] = stat(np.mean([d[cond, l] for l in SA], axis=0))
            ch = {l: d["A_plus", l] - d["B_plus", l] for l in SA}
            out["source_matched"][f"{fam}|{subset}"] = {"mean": stat(np.mean(list(ch.values()), axis=0)),
                                                        **{l: stat(v) for l, v in ch.items()}}
    ps = {f: out["source_matched"][f"{f}|all"]["mean"]["p_two_sided"] for f in t3.FAMS}
    holm, ok = {}, True
    for k, f in enumerate(sorted(ps, key=ps.get)):
        ok = ok and ps[f] * (len(ps) - k) < 0.05
        holm[f] = ok
    out["source_matched_holm"] = holm
    logit = lambda v: np.log(v / (100 - v))
    for fam in t3.FAMS:
        AM = {(c, l): acc(M[fam, c][l]) for c in ("A_plus", "B_plus") for l in SA}
        AB = {(c, l): acc(Bt[fam, c][l]) for c in ("A_plus", "B_plus") for l in SA}
        for name, g in (("accuracy_points", lambda v: v), ("log_odds", logit)):
            out["source_matched"][f"{fam}|{name}"] = {"mean": stat(np.mean(
                [(g(AB["A_plus", l]) - g(AM["A_plus", l])) - (g(AB["B_plus", l]) - g(AM["B_plus", l])) for l in SA], axis=0))}
    for fam in ("gemma", "qwen"):
        for cond in ("A_plus", "B_plus"):
            tgt = np.mean([FM[fam, cond][l] for l in SA], axis=0)
            for frac in (25, 50):
                en = vec(enc({EN: R / f"fp32/lc{frac}/{cond}_cg" / EN / fam})[EN])
                out["label_budget"][f"{fam}|{cond}|{frac}"] = {"en": bg.R2(en[0]), "target_100": bg.R2(tgt[0]), **stat(en - tgt)}
    shift = {f: np.array([(FM[f, "A_plus"][EN] - FM[f, "A_plus"][l]) - (FM[f, "B_plus"][EN] - FM[f, "B_plus"][l])
                          for l in SA]) for f in t3.FAMS}
    for a, b in combinations(t3.FAMS, 2):
        rb = pearson(shift[a], shift[b])
        perm = [abs(float(pearson(shift[a][:, 0], shift[b][list(q), 0]))) for q in permutations(range(len(SA)))]
        out["shift_agreement"][f"{a}|{b}"] = {
            "r": round(float(rb[0]), 3), "p_perm": round(float(np.mean(np.array(perm) >= abs(rb[0]) - 1e-12)), 4),
            "lo": round(float(np.percentile(rb[1:], 2.5)), 3), "hi": round(float(np.percentile(rb[1:], 97.5)), 3),
            "boot_median": round(float(np.median(rb[1:])), 3)}
    out["shifts"] = {f: {l: bg.R2(v[0]) for l, v in zip(SA, shift[f])} for f in shift}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
