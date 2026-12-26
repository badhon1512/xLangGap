"""Statistics for the seven-language paper in the one-question framing (existing FP32 runs, CPU only).

Conditions (decoders, FP32 master weights): A, B, C (5 epochs, lr 2e-5) and A+, B+, C+ (15 epochs, lr grid).
Each run's per-seed Macro-F1 on the 5,000 intent-stratified bootstrap resamples is computed once and reused, so
gaps, means over the seven targets, and contrasts share the same replicates (item-only intervals).
Strict (judge-approved) results are taken from analysis/southasian_fp32/review_reanalysis.json (same method).
Output: analysis/southasian_fp32/seven_lang_frame.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
EN = "en-US"
T = ("bn-BD", "hi-IN", "ur-PK", "kn-IN", "ml-IN", "ta-IN", "te-IN")
LANGS = (EN,) + T
FAMS = ("gemma", "qwen")
CONDS = ("A", "B", "C", "A_plus", "B_plus", "C_plus")
PAIRS = (("A", "B"), ("A_plus", "B_plus"), ("C", "B"), ("C_plus", "B_plus"), ("A_plus", "B"), ("B_plus", "B"))
ROOT = bg.ROOT


def stat(point, reps):
    return bg._stat(point, reps)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 3)
    ref = bg.read(ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold
    out: dict = {"bootstrap_samples": bg.B, "scores": {}, "gaps": {}, "mcnemar": [], "contrasts": {}, "tfidf": {},
                 "strict": {}, "recurrence": {}, "selection": {}}
    enc, pt, bs = {}, {}, {}
    for fam in FAMS:
        for cond in CONDS:
            for loc in LANGS:
                p = bg.neural_preds("fp32", cond, loc, fam)
                if p is None:
                    raise LookupError((fam, cond, loc))
                e = bg.encode_seeds(sc, p)
                enc[(fam, cond, loc)] = e
                pt[(fam, cond, loc)] = np.array([sc.macro_f1(x)[0] for x in e])            # seeds
                bs[(fam, cond, loc)] = np.stack([sc.macro_f1(x, sc.samples) for x in e])   # seeds x B
                d = ROOT / "results/cluster/fp32" / cond / loc / fam
                ms = [json.loads(next(d.glob(f"*/final/seed{s}/test_metrics.json")).read_text(encoding="utf-8"))
                      for s in bg.RUN_SEEDS]
                f1, acc = [100 * m["macro_f1"] for m in ms], [100 * m["accuracy"] for m in ms]
                out["scores"][f"{fam}|{cond}|{loc}"] = {
                    "f1": [round(v, 2) for v in f1], "f1_mean": round(float(np.mean(f1)), 2),
                    "f1_sd": round(float(np.std(f1, ddof=1)), 2), "acc_mean": round(float(np.mean(acc)), 2),
                    "acc_sd": round(float(np.std(acc, ddof=1)), 2)}
                sel = next(d.glob("*/selected_config.json"), None)
                if sel is not None:
                    out["selection"][f"{fam}|{cond}|{loc}"] = json.loads(sel.read_text(encoding="utf-8"))
            print("encoded", fam, cond, flush=True)

    def gap(fam, cond, loc):
        """point (seed mean), replicates (seed mean), per-seed points"""
        e, t = (fam, cond, EN), (fam, cond, loc)
        return (pt[e] - pt[t]).mean(), (bs[e] - bs[t]).mean(0), pt[e] - pt[t]

    pvals, meta = [], []
    for fam in FAMS:
        for cond in CONDS:
            P, Bv = [], []
            for loc in T:
                p0, b0, seeds = gap(fam, cond, loc)
                out["gaps"][f"{fam}|{cond}|{loc}"] = {"mean": stat(p0, b0), "per_seed": [round(float(s), 2) for s in seeds],
                                                      "sd": round(float(np.std(seeds, ddof=1)), 2)}
                P.append(p0); Bv.append(b0)
                for k in range(3):
                    a_ok, b_ok = enc[(fam, cond, EN)][k] == gold, enc[(fam, cond, loc)][k] == gold
                    nb, nc = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
                    pvals.append(binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0)
                    meta.append({"fam": fam, "cond": cond, "loc": loc, "seed": bg.RUN_SEEDS[k], "en_only": nb,
                                 "target_only": nc, "acc_gap": round(100 * (a_ok.mean() - b_ok.mean()), 2)})
            seeds7 = np.mean([gap(fam, cond, l)[2] for l in T], axis=0)
            out["gaps"][f"{fam}|{cond}|mean7"] = {"mean": stat(np.mean(P), np.mean(Bv, axis=0)),
                                                  "per_seed": [round(float(s), 2) for s in seeds7],
                                                  "sd": round(float(np.std(seeds7, ddof=1)), 2)}
            print(fam, cond, out["gaps"][f"{fam}|{cond}|mean7"], flush=True)
    for m, p, a in zip(meta, pvals, holm(np.array(pvals))):
        m.update({"p": float(p), "p_holm": float(a)})
    out["mcnemar"] = meta

    for fam in FAMS:
        for c1, c2 in PAIRS:
            P, Bv = [], []
            for loc in T:
                p1, b1, _ = gap(fam, c1, loc)
                p2, b2, _ = gap(fam, c2, loc)
                out["contrasts"][f"{fam}|{c1}-{c2}|{loc}"] = stat(p1 - p2, b1 - b2)
                P.append(p1 - p2); Bv.append(b1 - b2)
            out["contrasts"][f"{fam}|{c1}-{c2}|mean7"] = stat(np.mean(P), np.mean(Bv, axis=0))

    for feat in ("word", "char"):
        e = {l: sc.encode(bg.read(ROOT / "results/cluster/tfidf/full" / f"{feat}_{l}.jsonl")) for l in LANGS}
        f = {l: (sc.macro_f1(e[l])[0], sc.macro_f1(e[l], sc.samples)) for l in LANGS}
        for l in LANGS:
            out["scores"][f"tfidf_{feat}|full|{l}"] = {"f1_mean": round(float(f[l][0]), 2),
                                                       "acc_mean": round(float(100 * (e[l] == gold).mean()), 2)}
        P, Bv = [], []
        for loc in T:
            out["tfidf"][f"{feat}|{loc}"] = stat(f[EN][0] - f[loc][0], f[EN][1] - f[loc][1])
            P.append(f[EN][0] - f[loc][0]); Bv.append(f[EN][1] - f[loc][1])
        out["tfidf"][f"{feat}|mean7"] = stat(np.mean(P), np.mean(Bv, axis=0))
        # decoder minus TF-IDF gap differences (same replicates)
        for fam in FAMS:
            for cond in CONDS:
                g = np.mean([gap(fam, cond, l)[0] for l in T]); gb = np.mean([gap(fam, cond, l)[1] for l in T], axis=0)
                out["tfidf"][f"{fam}|{cond}-{feat}|mean7"] = stat(g - np.mean(P), gb - np.mean(Bv, axis=0))

    rr = json.loads((ROOT / "analysis/southasian_fp32/review_reanalysis.json").read_text(encoding="utf-8"))
    out["strict"] = rr["approved"]
    subsets = json.loads((ROOT / "results/cluster/stats/test_subsets.json").read_text(encoding="utf-8"))
    out["strict_n"] = {l: len(subsets[l]["strict"]) for l in T}

    perm_rng = np.random.default_rng(bg.SEED + 5)
    conds4 = [(f, c) for f in FAMS for c in ("A", "B")]
    keys = []
    for loc in T:
        en_ok = np.stack([enc[(f, c, EN)][0] == gold for f, c in conds4])
        t_ok = np.stack([enc[(f, c, loc)][0] == gold for f, c in conds4])
        res = {}
        for name, need in (("strict", 4), ("relaxed", 3)):
            en_only = int(((en_ok & ~t_ok).sum(0) >= need).sum())
            rev = int(((~en_ok & t_ok).sum(0) >= need).sum())
            shuf = [int(((en_ok & ~t_ok[:, perm_rng.permutation(len(ids))]).sum(0) >= need).sum()) for _ in range(1000)]
            res[name] = {"en_only": en_only, "reverse": rev, "shuffled_mean": round(float(np.mean(shuf)), 2),
                         "p_direction": float(binomtest(en_only, en_only + rev, 0.5).pvalue) if en_only + rev else 1.0}
            keys.append((loc, name))
        out["recurrence"][loc] = res
    for (l, n), a in zip(keys, holm(np.array([out["recurrence"][l][n]["p_direction"] for l, n in keys]))):
        out["recurrence"][l][n]["p_holm"] = float(a)

    path = ROOT / "analysis/southasian_fp32/seven_lang_frame.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
