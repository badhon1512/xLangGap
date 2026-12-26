"""Localization contrasts on the common learning-rate grid, all four models.

Per model, mean over the seven targets:
  approved_gap  B+ gap on the items all three judges approve (item-only interval)
  excess_A+     gap reduction on approved items minus the reduction from intent-matched random removal, A+ (item-only)
  excess_B+     the same for B+
  rt_gap        B+: F1(English) - F1(round-trip English)  (EN -> target -> EN with NLLB; seed-aware)
  t_minus_rt    B+: original gap minus round-trip gap      (seed-aware)
Unfinished runs give null. Output: results/cluster/stats/table4_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 1204)
    mask_rng = np.random.default_rng(bg.SEED + 1205)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold

    def encode(dirs):
        p = {l: t3.preds(d) for l, d in dirs.items()}
        return None if any(v is None for v in p.values()) else {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    subsets = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    masks = {}
    for loc in SA:
        keep = set(subsets[loc]["strict"])
        strict = np.array([i in keep for i in ids])

        def rand_mask(strict=strict):
            m = np.zeros(len(ids), bool)
            for c in range(sc.k):
                rows = np.flatnonzero(gold == c)
                m[mask_rng.choice(rows, int(strict[rows].sum()), replace=False)] = True
            return m
        masks[loc] = (strict, [rand_mask() for _ in range(bg.R_MASKS)], [rand_mask() for _ in range(bg.R_POINT)])

    out: dict = {}
    for fam in t3.FAMS:
        E = {c: encode({l: t3.model_dir(t3.main_dir(fam, c), l, fam) for l in LOCS}) for c in ("A_plus", "B_plus")}
        # approved items (item-only intervals)
        bg.SEED_BOOT = False
        for cond in ("A_plus", "B_plus"):
            e = E[cond]
            if e is None:
                out[f"{fam}|approved_gap|{cond}"] = out[f"{fam}|excess|{cond}"] = None
                continue
            ex_pt, ex_bs, ap_pt, ap_bs = [], [], [], []
            for loc in SA:
                strict, rmasks, rpoint = masks[loc]
                gap = lambda rows, keep=None, loc=loc: (bg.seed_mean_f1(sc, e[EN], rows, keep)
                                                        - bg.seed_mean_f1(sc, e[loc], rows, keep))
                g_all_p, g_all_b = gap(None)[0], gap(sc.samples)
                g_s_p, g_s_b = gap(None, strict)[0], gap(sc.samples, strict)
                g_r_p = np.mean([gap(None, m)[0] for m in rpoint])
                g_r_b = np.mean([gap(sc.samples, m) for m in rmasks], axis=0)
                ex_pt.append((g_all_p - g_s_p) - (g_all_p - g_r_p))
                ex_bs.append((g_all_b - g_s_b) - (g_all_b - g_r_b))
                ap_pt.append(g_s_p)
                ap_bs.append(g_s_b)
            out[f"{fam}|approved_gap|{cond}"] = bg._stat(np.mean(ap_pt), np.mean(ap_bs, axis=0))
            out[f"{fam}|excess|{cond}"] = bg._stat(np.mean(ex_pt), np.mean(ex_bs, axis=0))
        # round trip (seed-aware)
        bg.SEED_BOOT = True
        rt = encode({l: R / "fp32/rt/B_plus_cg" / l / fam for l in SA})
        e = E["B_plus"]
        if rt is None or e is None:
            out[f"{fam}|rt_gap"] = out[f"{fam}|t_minus_rt"] = None
        else:
            f1 = lambda enc, r: bg.seed_mean_f1(sc, enc, r)
            out[f"{fam}|rt_gap"] = sc.stat(lambda r: np.mean([f1(e[EN], r) - f1(rt[l], r) for l in SA], axis=0))
            out[f"{fam}|t_minus_rt"] = sc.stat(lambda r: np.mean(
                [(f1(e[EN], r) - f1(e[l], r)) - (f1(e[EN], r) - f1(rt[l], r)) for l in SA], axis=0))
        print(fam, {k: (v["point"] if v else None) for k, v in out.items() if k.startswith(fam)}, flush=True)
    path = R / "stats/table4_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
