"""Symmetric unseen-word analysis: does English also lose on its own items with unseen word forms?

For each family and condition (main design, seeds 42-44 averaged), with paired intent-stratified bootstrap:
  en_penalty      = F1_EN(items whose English utterance has no unseen word) - F1_EN(items with an unseen word)
  target_penalty  = F1_t(items whose target utterance has no unseen word) - F1_t(items with one), per language
  diff            = target_penalty - en_penalty (positive: unseen words cost the target more than English)
Unseen: a casefolded whitespace word absent from that language's own training split.
Output: results/cluster/stats/unseen_english.json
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
LANGS, EN = bg.SOUTH_ASIAN, bg.EN


def unseen_mask(loc: str, ids: list[str]) -> np.ndarray:
    rows = [json.loads(x) for x in (bg.ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
    vocab = {w for r in rows if r["partition"] == "train" for w in r["utt"].casefold().split()}
    utt = {r["id"]: r["utt"] for r in rows if r["partition"] == "test"}
    return np.array([any(w not in vocab for w in utt[i].casefold().split()) for i in ids])


def main() -> None:
    bg.PAPER = "--cg" in sys.argv  # paper setups (common grid, C+ without end token)
    rng = np.random.default_rng(bg.SEED + 47)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    U = {l: unseen_mask(l, ids) for l in [EN, *LANGS]}
    out: dict = {"unseen_pct": {l: round(100 * float(U[l].mean()), 1) for l in U}, "en_penalty": {},
                 "target_penalty": {}, "diff": {}}
    for fam in FAMS:
        for cond in CONDS:
            enc = {l: bg.encode_seeds(sc, bg.neural_preds("full", cond, l, fam)) for l in [EN, *LANGS]}
            pen = lambda l, r: (bg.seed_mean_f1(sc, enc[l], r, ~U[l]) - bg.seed_mean_f1(sc, enc[l], r, U[l]))
            key = f"{fam}|{cond}"
            out["en_penalty"][key] = sc.stat(lambda r: pen(EN, r))
            for l in LANGS:
                out["target_penalty"][f"{key}|{l}"] = sc.stat(lambda r, l=l: pen(l, r))
                out["diff"][f"{key}|{l}"] = sc.stat(lambda r, l=l: pen(l, r) - pen(EN, r))
            out["target_penalty"][f"{key}|mean"] = sc.stat(lambda r: np.mean([pen(l, r) for l in LANGS], axis=0))
            out["diff"][f"{key}|mean"] = sc.stat(lambda r: np.mean([pen(l, r) for l in LANGS], axis=0) - pen(EN, r))
            print("done", key, out["en_penalty"][key]["point"], out["target_penalty"][f"{key}|mean"]["point"],
                  flush=True)
    target = bg.ROOT / f"results/cluster/stats/unseen_english{'_cg' if bg.PAPER else ''}.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
