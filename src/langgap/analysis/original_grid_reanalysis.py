"""Log-odds gaps, item-level gap agreement and test-side strict removal (CPU only, existing FP32 predictions, original grids).

1. Gap on the log-odds scale, mean over the seven languages of logit(F1_EN/100) - logit(F1_l/100),
   for A, B, A+, B+, and the checkpoint contrasts A+ - B+ and A - B (seed-aware bootstrap).
2. Do checkpoint and random-weight gaps fall on the same items? Per-item accuracy gap
   d_i = acc_EN(i) - acc_l(i) (mean over seeds); Pearson correlation of d between conditions, pooled over the
   seven languages, with reference pairs (A vs A+: same initialization; B vs B+; Gemma vs Qwen3 under A+).
   Also the per-language correlation of the seven mean gaps between A+ and B+.
3. Test-side strict (judge-approved) removal for all seven languages under A+ and B+ (item-only intervals,
   as in the original analysis): gap on approved items, and excess of strict over random removal.
Output: results/cluster/stats/original_grid_reanalysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
FAMS = ("gemma", "qwen")


def main() -> None:
    bg.PAPER = "--cg" in sys.argv  # rerun on the paper's main-grid runs; writes <name>_cg.json
    rng = np.random.default_rng(bg.SEED + 901)
    mask_rng = np.random.default_rng(bg.SEED + 902)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    cache: dict = {}

    def enc(cond, loc, fam):
        k = (cond, loc, fam)
        if k not in cache:
            p = bg.neural_preds("fp32", cond, loc, fam)
            if p is None:
                raise LookupError(k)
            cache[k] = bg.encode_seeds(sc, p)
        return cache[k]

    out: dict = {"logodds": {}, "items": {}, "approved": {}}

    # 1. log-odds (seed-aware)
    bg.SEED_BOOT = True
    logit = lambda f: np.log(f / (100.0 - f))
    for fam in FAMS:
        lg = {}
        for cond in ("A", "B", "A_plus", "B_plus"):
            e_en = enc(cond, EN, fam)
            e_t = {l: enc(cond, l, fam) for l in SA}

            def g(r, e_en=e_en, e_t=e_t):
                le = logit(bg.seed_mean_f1(sc, e_en, r))
                return np.mean([le - logit(bg.seed_mean_f1(sc, e_t[l], r)) for l in SA], axis=0)
            lg[cond] = g
            out["logodds"][f"{fam}|{cond}"] = sc.stat(g)
        out["logodds"][f"{fam}|A_plus-B_plus"] = sc.stat(lambda r: lg["A_plus"](r) - lg["B_plus"](r))
        out["logodds"][f"{fam}|A-B"] = sc.stat(lambda r: lg["A"](r) - lg["B"](r))
        print({k: v for k, v in out["logodds"].items() if k.startswith(fam)}, flush=True)
    bg.SEED_BOOT = False

    # 2. item overlap (point estimates)
    gold = sc.gold

    def dvec(cond, fam):
        acc_en = (enc(cond, EN, fam) == gold).mean(0)
        return np.concatenate([acc_en - (enc(cond, l, fam) == gold).mean(0) for l in SA])

    def mean_gaps(cond, fam):
        f_en = bg.seed_mean_f1(sc, enc(cond, EN, fam), None)[0]
        return np.array([f_en - bg.seed_mean_f1(sc, enc(cond, l, fam), None)[0] for l in SA])

    corr = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)
    for fam in FAMS:
        d = {c: dvec(c, fam) for c in ("A", "B", "A_plus", "B_plus")}
        out["items"][f"{fam}|Aplus_vs_Bplus"] = corr(d["A_plus"], d["B_plus"])
        out["items"][f"{fam}|A_vs_B"] = corr(d["A"], d["B"])
        out["items"][f"{fam}|A_vs_Aplus"] = corr(d["A"], d["A_plus"])
        out["items"][f"{fam}|B_vs_Bplus"] = corr(d["B"], d["B_plus"])
        out["items"][f"{fam}|lang_gaps_Aplus_vs_Bplus"] = corr(mean_gaps("A_plus", fam), mean_gaps("B_plus", fam))
    out["items"]["Aplus_gemma_vs_qwen"] = corr(dvec("A_plus", "gemma"), dvec("A_plus", "qwen"))
    out["items"]["Bplus_gemma_vs_qwen"] = corr(dvec("B_plus", "gemma"), dvec("B_plus", "qwen"))
    print(out["items"], flush=True)

    # 3. approved items, all seven languages (item-only)
    subsets = json.loads((bg.ROOT / "results/cluster/stats/test_subsets.json").read_text(encoding="utf-8"))
    masks = {}
    for loc in SA:
        strict = np.array([i in set(subsets[loc]["strict"]) for i in ids])

        def rand_mask(strict=strict):
            m = np.zeros(len(ids), bool)
            for c in range(sc.k):
                rows = np.flatnonzero(gold == c)
                m[mask_rng.choice(rows, int(strict[rows].sum()), replace=False)] = True
            return m
        masks[loc] = (strict, [rand_mask() for _ in range(bg.R_MASKS)], [rand_mask() for _ in range(bg.R_POINT)])
    for fam in FAMS:
        for cond in ("A_plus", "B_plus"):
            ex_pt, ex_bs, ap_pt, ap_bs = [], [], [], []
            for loc in SA:
                ee, el = enc(cond, EN, fam), enc(cond, loc, fam)
                strict, rmasks, rpoint = masks[loc]
                gap = lambda rows, keep=None: bg.seed_mean_f1(sc, ee, rows, keep) - bg.seed_mean_f1(sc, el, rows, keep)
                g_all_p, g_all_b = gap(None)[0], gap(sc.samples)
                g_s_p, g_s_b = gap(None, strict)[0], gap(sc.samples, strict)
                g_r_p = np.mean([gap(None, m)[0] for m in rpoint])
                g_r_b = np.mean([gap(sc.samples, m) for m in rmasks], axis=0)
                exc_p = (g_all_p - g_s_p) - (g_all_p - g_r_p)
                exc_b = (g_all_b - g_s_b) - (g_all_b - g_r_b)
                out["approved"][f"{fam}|{cond}|{loc}"] = {"gap_approved": bg._stat(g_s_p, g_s_b),
                                                          "excess": bg._stat(exc_p, exc_b)}
                ex_pt.append(exc_p); ex_bs.append(exc_b); ap_pt.append(g_s_p); ap_bs.append(g_s_b)
            out["approved"][f"{fam}|{cond}|mean7"] = {"gap_approved": bg._stat(np.mean(ap_pt), np.mean(ap_bs, axis=0)),
                                                      "excess": bg._stat(np.mean(ex_pt), np.mean(ex_bs, axis=0))}
            print(fam, cond, out["approved"][f"{fam}|{cond}|mean7"], flush=True)
    path = bg.ROOT / f"results/cluster/stats/original_grid_reanalysis{'_cg' if bg.PAPER else ''}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
