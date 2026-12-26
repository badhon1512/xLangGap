"""Language complexity vs. English-minus-target gap, all learners on the common grid (CPU only).

Complexity per language, from the MASSIVE splits (whitespace words, lowercased):
  ttr        distinct word forms per word token in the training split
  oov        % of test word tokens whose form does not occur in training
  oov_items  % of test items with at least one such word
  wordlen    mean word length in characters
  fertility  tokens per word of the model's own released tokenizer (South Asian languages only, from
             analysis/southasian/tokens_words.json)
Gap per language: Macro-F1(English) - Macro-F1(target) on the test split, mean over seeds 42-44 (point estimates).
Languages: the seven South Asian targets.
Spearman rho with a two-sided permutation p-value (20,000 permutations). n is 7 to 9, so only strong
associations can be detected. Reads results only; writes analysis/southasian_fp32/complexity_correlations_cg.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from langgap.stats import table3_cg as t3  # noqa: E402

ROOT = t3.bg.ROOT
R = t3.R
OUT = ROOT / "analysis/southasian_fp32/complexity_correlations_cg.json"
SA = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
EN = "en-US"
DIRS = {  # condition -> (decoder dir, encoder dir), relative to results/cluster
    "A": ("fp32/A", "full/A"), "B": ("fp32/B", "full/B"), "C": ("fp32/C_ne", "full/C"),
    "A+": ("fp32/A_plus_cg", "full/A_plus_cg"), "B+": ("fp32/B_plus_cg", "full/B_plus_cg"),
    "C+": ("fp32/C_plus_ne", "full/C_plus_cg")}


def macro_f1(rows: list[dict]) -> float:
    gold = [r["gold_label"] for r in rows]
    pred = [r["predicted_label"] for r in rows]
    f = []
    for c in sorted(set(gold)):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * float(np.mean(f))


def seed_f1(d: Path) -> float | None:
    p = t3.preds(d)
    if p is None:
        return None
    return float(np.mean([macro_f1([{"gold_label": g, "predicted_label": q} for g, q in run.values()]) for run in p]))


def complexity() -> dict:
    out = {}
    for loc in [EN, *SA]:
        rows = [json.loads(l) for l in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        tr = [r["utt"].lower().split() for r in rows if r["partition"] == "train"]
        te = [r["utt"].lower().split() for r in rows if r["partition"] == "test"]
        vocab = {w for s in tr for w in s}
        n_tr, n_te = sum(map(len, tr)), sum(map(len, te))
        out[loc] = {"ttr": len(vocab) / n_tr,
                    "oov": 100 * sum(w not in vocab for s in te for w in s) / n_te,
                    "oov_items": 100 * sum(any(w not in vocab for w in s) for s in te) / len(te),
                    "wordlen": sum(len(w) for s in te for w in s) / n_te}
    return out


def perm_p(x, y, n=20000, seed=0) -> float:
    """Two-sided permutation p-value of Spearman's rho (vectorized: Pearson correlation of ranks)."""
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
    obs = abs(float(np.mean(rx * ry)))
    perms = np.argsort(rng.random((n, len(ry))), axis=1)
    null = np.abs((ry[perms] * rx).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    cx = complexity()
    fert = json.loads((ROOT / "analysis/southasian/tokens_words.json").read_text(encoding="utf-8"))["fertility"]
    gaps: dict = {}
    for fam in t3.FAMS:
        for cond, (dec, enc) in DIRS.items():
            rel = dec if fam in t3.DEC else enc
            en = seed_f1(R / rel / EN / fam)
            if en is None:
                continue
            g = {}
            for loc in SA:
                f = seed_f1(R / rel / loc / fam)
                if f is not None:
                    g[loc] = round(en - f, 2)
            gaps[f"{fam}|{cond}"] = g
    for feat in ("word", "char"):
        en = macro_f1([json.loads(l) for l in (R / "tfidf/all52" / f"{feat}_{EN}.jsonl").open(encoding="utf-8")])
        g = {}
        for loc in SA:
            p = R / "tfidf/all52" / f"{feat}_{loc}.jsonl"
            if p.exists():
                g[loc] = round(en - macro_f1([json.loads(l) for l in p.open(encoding="utf-8")]), 2)
        gaps[f"tfidf|{feat}"] = g
    res = {}
    for key, g in gaps.items():
        langs = sorted(g)
        if len(langs) < 6:
            continue
        y = [g[l] for l in langs]
        for m in ("ttr", "oov", "oov_items", "wordlen"):
            x = [cx[l][m] for l in langs]
            res[f"{key}|{m}"] = {"rho": round(float(spearmanr(x, y)[0]), 2), "p": round(perm_p(x, y), 3), "n": len(langs)}
        fam = key.split("|")[0]
        if fam in t3.FAMS:
            sa = [l for l in langs if l in SA and f"{fam}|{l}" in fert]
            if len(sa) >= 6:
                x = [fert[f"{fam}|{l}"]["tokens_per_word"] for l in sa]
                yy = [g[l] for l in sa]
                res[f"{key}|fertility"] = {"rho": round(float(spearmanr(x, yy)[0]), 2), "p": round(perm_p(x, yy), 3), "n": len(sa)}
    OUT.write_text(json.dumps({"complexity": cx, "gaps": gaps, "spearman": res}, indent=1), encoding="utf-8")
    print("measures:", {l: {k: round(v, 3) for k, v in d.items()} for l, d in cx.items()})
    for k, v in res.items():
        print(f"{k:32s} rho {v['rho']:+.2f}  p {v['p']:.3f}  n {v['n']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
