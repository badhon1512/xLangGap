"""Robustness checks: (1) main decoder gaps and contrasts without the tuning seed (seeds 43, 44 only);
(2) Kendall's W of the language order with and without the barely-trained B and C conditions;
(3) training time of all runs, from the train_end events of every training_metrics.jsonl.
Output: results/cluster/stats/seed_exclusion_checks.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

LANGS, EN = bg.SOUTH_ASIAN, bg.EN
CONDS = ("A", "A_plus", "B", "B_plus", "C", "C_plus")
CONTRASTS = (("A", "A_plus"), ("A_plus", "B_plus"), ("B_plus", "C_plus"), ("A_plus", "C_plus"), ("C", "C_plus"))


def seeds_wo_tuning() -> dict:
    bg.RUN_SEEDS = (43, 44)
    rng = np.random.default_rng(bg.SEED + 91)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out = {}
    for fam in ("gemma", "qwen"):
        enc = {(c, l): bg.encode_seeds(sc, bg.neural_preds("full", c, l, fam)) for c in CONDS for l in [EN, *LANGS]}
        gap = lambda c, r: np.mean([bg.seed_mean_f1(sc, enc[c, EN], r) - bg.seed_mean_f1(sc, enc[c, l], r)
                                    for l in LANGS], axis=0)
        for c in CONDS:
            out[f"{fam}|{c}"] = sc.stat(lambda r, c=c: gap(c, r))
        for a, b in CONTRASTS:
            out[f"{fam}|{a}-{b}"] = sc.stat(lambda r, a=a, b=b: gap(a, r) - gap(b, r))
        print(fam, {k: (v["point"], v["lo"], v["hi"]) for k, v in out.items() if k.startswith(fam)}, flush=True)
    return out


def kendall_w(R: np.ndarray) -> float:  # settings x languages, ranks
    m, n = R.shape
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def ranking() -> dict:
    orig = json.loads((bg.ROOT / "results/cluster/stats/neural3_gaps.json").read_text())["full"]
    fixed = json.loads((bg.ROOT / "results/cluster/stats/neural3f_gaps.json").read_text())["full"]
    rows = {}
    for fam, src in (("gemma", orig), ("qwen", orig), ("xlmr", fixed), ("muril", fixed)):
        for c in CONDS:
            rows[fam, c] = [src[f"{fam}|{c}|{l}"]["point"] for l in LANGS]
    def w(keys):
        R = np.array([np.argsort(np.argsort(rows[k])) + 1 for k in keys], float)
        return round(kendall_w(R), 3)
    allk = list(rows)
    ext = [k for k in allk if k[1] not in ("B", "C")]
    return {"W_all_24": w(allk), "W_without_B_C_16": w(ext),
            "W_extended_12": w([k for k in allk if k[1] in ("A_plus", "B_plus", "C_plus")]),
            "W_checkpoint_8": w([k for k in allk if k[1] in ("A", "A_plus")]),
            "W_random_without_B_C_8": w([k for k in allk if k[1] in ("B_plus", "C_plus")])}


def compute() -> dict:
    hours = defaultdict(float)
    n = defaultdict(int)
    for f in (bg.ROOT / "results/cluster").rglob("training_metrics.jsonl"):
        sec = None
        for line in f.open():
            if '"train_end"' in line:
                sec = json.loads(line)["elapsed_seconds"]
        if sec is None:
            continue
        parts = f.relative_to(bg.ROOT / "results/cluster").parts
        fam = parts[3] if len(parts) > 3 else "other"
        hours[fam] += sec / 3600
        n[fam] += 1
    return {"hours_by_family": {k: round(v, 1) for k, v in hours.items()}, "runs_by_family": dict(n),
            "total_hours": round(sum(hours.values()), 1), "total_runs": sum(n.values())}


def main() -> None:
    res = {"ranking": ranking()}
    print(res["ranking"], flush=True)
    res["compute"] = compute()
    print(res["compute"], flush=True)
    res["seeds_43_44"] = seeds_wo_tuning()
    (bg.ROOT / "results/cluster/stats/seed_exclusion_checks.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
