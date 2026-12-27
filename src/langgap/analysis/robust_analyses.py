"""Robustness checks on finished three-seed runs (full splits, Gemma and Qwen3).

1. Common learning-rate grid: A+ and B+ both selected from {2e-5, 1e-4, 3e-4} (runs A_plus_cg, B_plus_cg),
   gaps and the A+ - B+ difference, item-level and seed-aware bootstrap.
2. Sparsity x quality: (a) unseen-word effect within judge-approved test items only;
   (b) strict removal within items without unseen words, against random removal of the same number per intent
   within that subset.

Output: results/cluster/stats/robust_analyses.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
FAMS = ("gemma", "qwen")
LANGS, EN = bg.SOUTH_ASIAN, bg.EN
R_MASKS = 20


def words(u: str) -> list[str]:
    return u.casefold().split()


def lr_of(cond: str, loc: str, fam: str):
    hits = list((bg.ROOT / "results/cluster/full" / cond / loc / fam).glob("*/selected_config.json"))
    return json.loads(hits[0].read_text())["learning_rate"] if hits else None


def main() -> None:
    bg.PAPER = "--cg" in sys.argv  # rerun on the paper's main-grid runs; writes <name>_cg.json
    rng = np.random.default_rng(bg.SEED + 23)
    mask_rng = np.random.default_rng(bg.SEED + 29)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"common_grid": {}, "common_grid_seedaware": {}, "lr_changes": {}, "sparsity_quality": {},
                 "sparsity_quality_means": {}, "overlap": {}}

    # ---- 1. common grid ---- (names its runs explicitly, so --cg skips it)
    for fam in ([] if bg.PAPER else FAMS):
        enc = {}
        for c in ("A_plus_cg", "B_plus_cg"):
            for l in [EN, *LANGS]:
                p = bg.neural_preds("full", c, l, fam)
                assert p is not None, (c, l, fam)
                enc[c, l] = bg.encode_seeds(sc, p)
                old = lr_of(c.replace("_cg", ""), l, fam)
                out["lr_changes"][f"{fam}|{c}|{l}"] = {"original": old, "common": lr_of(c, l, fam)}
        gap = lambda c, l, r: bg.seed_mean_f1(sc, enc[c, EN], r) - bg.seed_mean_f1(sc, enc[c, l], r)
        for seed_boot, key in ((False, "common_grid"), (True, "common_grid_seedaware")):
            bg.SEED_BOOT = seed_boot
            res = out[key]
            for c in ("A_plus_cg", "B_plus_cg"):
                for l in LANGS:
                    res[f"{fam}|{c}|{l}"] = sc.stat(lambda r, c=c, l=l: gap(c, l, r))
                res[f"{fam}|{c}|mean"] = sc.stat(lambda r, c=c: np.mean([gap(c, l, r) for l in LANGS], axis=0))
            for l in LANGS:
                res[f"{fam}|diff|{l}"] = sc.stat(lambda r, l=l: gap("A_plus_cg", l, r) - gap("B_plus_cg", l, r))
            res[f"{fam}|diff|mean"] = sc.stat(lambda r: np.mean(
                [gap("A_plus_cg", l, r) - gap("B_plus_cg", l, r) for l in LANGS], axis=0))
            for c in ("A_plus_cg", "B_plus_cg"):
                res[f"{fam}|{c}|en_f1"] = round(float(bg.seed_mean_f1(sc, enc[c, EN], None)[0]), 2)
        bg.SEED_BOOT = False
        print("common grid done", fam, flush=True)

    # ---- 2. sparsity x quality ----
    unseen, clean = {}, {}
    for loc in LANGS:
        rows = [json.loads(x) for x in (bg.ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        vocab = {w for r in rows if r["partition"] == "train" for w in words(r["utt"])}
        utt = {r["id"]: r["utt"] for r in rows if r["partition"] == "test"}
        unseen[loc] = np.array([any(w not in vocab for w in words(utt[i])) for i in ids])
        cids = set(bg.read(bg.ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl"))
        clean[loc] = np.array([i in cids for i in ids])
        u, c = unseen[loc], clean[loc]
        out["overlap"][loc] = {"unseen_among_flagged_pct": round(100 * float(u[~c].mean()), 1),
                               "unseen_among_clean_pct": round(100 * float(u[c].mean()), 1),
                               "flagged_pct": round(100 * float((~c).mean()), 1)}

    def random_masks(base: np.ndarray, flagged: np.ndarray) -> list[np.ndarray]:
        """Keep-masks over `base` that drop, per intent, as many random base items as there are flagged base items."""
        masks = []
        for _ in range(R_MASKS):
            keep = base.copy()
            for k in range(sc.k):
                rows = np.flatnonzero(base & (sc.gold == k))
                n = int((flagged & base & (sc.gold == k)).sum())
                if n:
                    keep[mask_rng.choice(rows, n, replace=False)] = False
            masks.append(keep)
        return masks

    for fam in FAMS:
        for cond in ("A", "A_plus", "B_plus", "C_plus"):
            enc = {l: bg.encode_seeds(sc, bg.neural_preds("full", cond, l, fam)) for l in [EN, *LANGS]}
            g = lambda l, r, m: bg.seed_mean_f1(sc, enc[EN], r, m) - bg.seed_mean_f1(sc, enc[l], r, m)
            unseen_in_clean, excess_in_seen = [], []
            for loc in LANGS:
                u, c = unseen[loc], clean[loc]
                a = lambda r, l=loc, m=u & c: g(l, r, m)
                b = lambda r, l=loc, m=(~u) & c: g(l, r, m)
                seen = ~u
                rm = random_masks(seen, ~c)
                full_seen = lambda r, l=loc, m=seen: g(l, r, m)
                strict_seen = lambda r, l=loc, m=seen & c: g(l, r, m)
                rand_seen = lambda r, l=loc, ms=rm: np.mean([g(l, r, m) for m in ms], axis=0)
                ex = lambda r, f=full_seen, s=strict_seen, q=rand_seen: (f(r) - s(r)) - (f(r) - q(r))
                out["sparsity_quality"][f"{fam}|{cond}|{loc}"] = {
                    "unseen_minus_seen_within_clean": sc.stat(lambda r, a=a, b=b: a(r) - b(r)),
                    "strict_drop_within_seen": sc.stat(lambda r, f=full_seen, s=strict_seen: f(r) - s(r)),
                    "excess_vs_random_within_seen": sc.stat(ex)}
                unseen_in_clean.append(lambda r, a=a, b=b: a(r) - b(r))
                excess_in_seen.append(ex)
            out["sparsity_quality_means"][f"{fam}|{cond}"] = {
                "unseen_minus_seen_within_clean": sc.stat(lambda r, d=unseen_in_clean: np.mean([x(r) for x in d], axis=0)),
                "excess_vs_random_within_seen": sc.stat(lambda r, d=excess_in_seen: np.mean([x(r) for x in d], axis=0))}
            print("sparsity x quality done", fam, cond, flush=True)
    target = bg.ROOT / f"results/cluster/stats/robust_analyses{'_cg' if bg.PAPER else ''}.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
