"""Further analyses on the three-seed decoder runs (full splits), with the same paired bootstrap.

1. Unseen words: gap on test items whose target utterance contains a word form absent from the target training
   split, against items whose words all occur in it (same test IDs for English and target).
2. Relative gaps: target error divided by English error, (100 - F1_target) / (100 - F1_en), and its difference
   between conditions, averaged over languages.

Output: results/cluster/stats/extra_analyses.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
FAMS = ("gemma", "qwen")
CONDS = ("A", "A_plus", "B_plus", "C_plus")
LANGS = bg.SOUTH_ASIAN
EN = bg.EN


def words(u: str) -> list[str]:
    return u.casefold().split()


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 7)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    unseen = {}
    for loc in LANGS:
        rows = [json.loads(x) for x in (bg.ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        vocab = {w for r in rows if r["partition"] == "train" for w in words(r["utt"])}
        utt = {r["id"]: r["utt"] for r in rows if r["partition"] == "test"}
        unseen[loc] = np.array([any(w not in vocab for w in words(utt[i])) for i in ids])
    out: dict = {"seeds": list(bg.RUN_SEEDS), "bootstrap_samples": bg.B,
                 "unseen_share": {l: round(float(unseen[l].mean()) * 100, 1) for l in LANGS},
                 "unseen": {}, "unseen_means": {}, "relative": {}, "relative_means": {}, "relative_contrasts": {}}
    for fam in FAMS:
        enc = {}
        for cond in CONDS:
            for loc in [EN, *LANGS]:
                p = bg.neural_preds("full", cond, loc, fam)
                assert p is not None, (fam, cond, loc)
                enc[cond, loc] = bg.encode_seeds(sc, p)
        f1 = lambda c, l, r, m=None: bg.seed_mean_f1(sc, enc[c, l], r, m)
        for cond in CONDS:
            diffs = []
            for loc in LANGS:
                mu, ms = unseen[loc], ~unseen[loc]
                gu = lambda r, c=cond, l=loc, m=mu: f1(c, EN, r, m) - f1(c, l, r, m)
                gs = lambda r, c=cond, l=loc, m=ms: f1(c, EN, r, m) - f1(c, l, r, m)
                out["unseen"][f"{fam}|{cond}|{loc}"] = {"gap_unseen": sc.stat(gu), "gap_seen": sc.stat(gs),
                                                         "difference": sc.stat(lambda r, a=gu, b=gs: a(r) - b(r))}
                diffs.append(lambda r, a=gu, b=gs: a(r) - b(r))
            out["unseen_means"][f"{fam}|{cond}"] = sc.stat(lambda r, d=diffs: np.mean([x(r) for x in d], axis=0))
            for loc in LANGS:
                out["relative"][f"{fam}|{cond}|{loc}"] = sc.stat(
                    lambda r, c=cond, l=loc: (100 - f1(c, l, r)) / (100 - f1(c, EN, r)))
            out["relative_means"][f"{fam}|{cond}"] = sc.stat(lambda r, c=cond: np.mean(
                [(100 - f1(c, l, r)) / (100 - f1(c, EN, r)) for l in LANGS], axis=0))
        for a, b in (("A_plus", "B_plus"), ("B_plus", "C_plus"), ("A_plus", "C_plus"), ("A", "A_plus")):
            rel = lambda c, l, r: (100 - f1(c, l, r)) / (100 - f1(c, EN, r))
            out["relative_contrasts"][f"{fam}|{a}-{b}"] = sc.stat(
                lambda r, x=a, y=b: np.mean([rel(x, l, r) - rel(y, l, r) for l in LANGS], axis=0))
        print("done", fam, flush=True)
    target = bg.ROOT / "results/cluster/stats/extra_analyses.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
