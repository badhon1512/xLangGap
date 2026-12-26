"""Accuracy decomposition of the gap by unseen-word prevalence, common learning-rate grid, four models (CPU only).

Same definition as langgap.analysis.unseen_decomposition: an item is "unseen" for a language if its utterance
(casefolded, whitespace tokens) contains a word absent from that language's training split. For each model,
condition (A+, B+), and target language: prevalence p_T and p_EN, per-item accuracy cost of the target model
c_T = acc(items without unseen words) - acc(items with them), seed-mean accuracy. The part of the accuracy gap due to
the target's higher prevalence is (p_T - p_EN) * c_T. Intervals: 2,000 bootstrap samples of test items stratified by
gold intent (prevalences and costs recomputed in every sample), percentile 95%.
Output: results/cluster/stats/unseen_decomposition_cg.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import table3_cg as t3  # noqa: E402

ROOT = REPO_ROOT
R = ROOT / "results/cluster"
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
IA, DR = ["hi-IN", "bn-BD", "ur-PK"], ["ta-IN", "te-IN", "kn-IN", "ml-IN"]
OUT = R / "stats/unseen_decomposition_cg.json"
B = 2000


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    vocab, test = {}, {}
    for loc in LOCS:
        rows = [json.loads(x) for x in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        vocab[loc] = {w for r in rows if r["partition"] == "train" for w in r["utt"].casefold().split()}
        test[loc] = {str(r["id"]): (r["utt"], r["intent"]) for r in rows if r["partition"] == "test"}
    ids = sorted(test["en-US"])
    gold = np.array([test["en-US"][i][1] for i in ids])
    unseen = {l: np.array([any(w not in vocab[l] for w in test[l][i][0].casefold().split()) for i in ids]) for l in LOCS}
    rng = np.random.default_rng(20261224)
    strata = [np.flatnonzero(gold == g) for g in sorted(set(gold))]
    samples = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(B)]

    def accuracy(fam: str, cond: str, loc: str) -> np.ndarray:
        runs = t3.preds(t3.model_dir(t3.main_dir(fam, cond), loc, fam))
        assert runs is not None, (fam, cond, loc)
        return 100 * np.mean([[run[i][0] == run[i][1] for i in ids] for run in runs], axis=0)

    def part(acc: np.ndarray, loc: str, idx) -> float:
        u, ue, a = unseen[loc][idx], unseen["en-US"][idx], acc[idx]
        return (u.mean() - ue.mean()) * (a[~u].mean() - a[u].mean())

    out = {"prevalence": {l: round(float(unseen[l].mean()) * 100, 2) for l in LOCS}, "rows": {}, "groups": {}}
    full = np.arange(len(ids))
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            reps = {}
            for loc in IA + DR:
                acc = accuracy(fam, cond, loc)
                reps[loc] = np.array([part(acc, loc, s) for s in samples])
                pt = part(acc, loc, full)
                lo, hi = np.percentile(reps[loc], [2.5, 97.5])
                out["rows"][f"{fam}|{cond}|{loc}"] = {"prevalence_part": round(float(pt), 2), "lo": round(float(lo), 2),
                                                      "hi": round(float(hi), 2)}
            for name, group in (("indo_aryan", IA), ("dravidian", DR)):
                pts = [out["rows"][f"{fam}|{cond}|{l}"]["prevalence_part"] for l in group]
                out["groups"][f"{fam}|{cond}|{name}"] = {"min": min(pts), "max": max(pts)}
            print(fam, cond, {k: v for k, v in out["groups"].items() if k.startswith(f"{fam}|{cond}")}, flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
