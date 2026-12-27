"""Unseen-word effect adjusted for intent frequency, localization quality, and utterance length.

Item-level linear probability model per family and condition, pooled over the seven target languages:
    d_il = 100 * (acc_EN,i - acc_l,i)          (accuracy averaged over seeds 42-44; English scored on the same item)
    d_il ~ unseen_il + unseen_EN,i + rare_i + mid_i + flagged_il + log(words_il) + log(words_EN,i) + language FE
unseen: the target or English item has a casefolded whitespace word absent from its own training split.
rare/mid: intent in the rarest / middle third by training count (as in the frequency analysis).
flagged: the target item lacks unanimous judge approval.
The unadjusted model (unseen + language FE) is reported alongside. CIs: percentile bootstrap over test item IDs
(an item is resampled together with all its languages), B = 2000. Per-language adjusted fits are also reported.

Output: results/cluster/stats/unseen_regression.json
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
B = 2000
NAMES = ["unseen", "unseen_en", "rare_intent", "mid_intent", "flagged", "log_words_target", "log_words_en"]


def words(u: str) -> list[str]:
    return u.casefold().split()


def load(loc: str):
    rows = [json.loads(x) for x in (bg.ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
    return rows, {r["id"]: r for r in rows if r["partition"] == "test"}


def stat(point: float, reps: np.ndarray) -> dict:
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"point": round(float(point), 2), "low": round(float(lo), 2), "high": round(float(hi), 2),
            "significant": bool(lo > 0 or hi < 0)}


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    if w is not None:
        s = np.sqrt(w)
        X, y = X * s[:, None], y * s
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main() -> None:
    bg.PAPER = "--cg" in sys.argv  # rerun on the paper's main-grid runs; writes <name>_cg.json
    rng = np.random.default_rng(bg.SEED + 31)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    n = len(ids)
    gold = [ref[i][0] for i in ids]
    sc = bg.Scorer(ids, gold, rng)

    en_rows, en_test = load(EN)
    counts: dict[str, int] = {}
    for r in en_rows:
        if r["partition"] == "train":
            counts[r["intent"]] = counts.get(r["intent"], 0) + 1
    labels = sorted(set(gold), key=lambda lab: (counts.get(lab, 0), lab))
    thirds = np.array_split(np.array(labels), 3)
    rare = np.array([g in set(thirds[0]) for g in gold], float)
    mid = np.array([g in set(thirds[1]) for g in gold], float)
    log_en = np.log([max(len(words(en_test[i]["utt"])), 1) for i in ids])
    en_vocab = {w for r in en_rows if r["partition"] == "train" for w in words(r["utt"])}
    unseen_en = np.array([any(w not in en_vocab for w in words(en_test[i]["utt"])) for i in ids], float)

    feats = {}
    for loc in LANGS:
        rows, test = load(loc)
        vocab = {w for r in rows if r["partition"] == "train" for w in words(r["utt"])}
        unseen = np.array([any(w not in vocab for w in words(test[i]["utt"])) for i in ids], float)
        cids = set(bg.read(bg.ROOT / "results/cluster/tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl"))
        flagged = np.array([i not in cids for i in ids], float)
        log_t = np.log([max(len(words(test[i]["utt"])), 1) for i in ids])
        feats[loc] = np.column_stack([unseen, unseen_en, rare, mid, flagged, log_t, log_en])

    # descriptive associations of unseen with the covariates
    out: dict = {"bootstrap_samples": B, "seeds": list(bg.RUN_SEEDS), "outcome": "100*(acc_EN - acc_target), item level",
                 "covariates": NAMES, "association": {}, "pooled": {}, "per_language": {}}
    for loc in LANGS:
        f = feats[loc]
        u = f[:, 0] == 1
        out["association"][loc] = {
            "unseen_pct": round(100 * u.mean(), 1),
            "flagged_pct_unseen": round(100 * f[u, 4].mean(), 1), "flagged_pct_seen": round(100 * f[~u, 4].mean(), 1),
            "rare_pct_unseen": round(100 * f[u, 2].mean(), 1), "rare_pct_seen": round(100 * f[~u, 2].mean(), 1),
            "mean_words_unseen": round(float(np.exp(f[u, 5]).mean()), 2),
            "mean_words_seen": round(float(np.exp(f[~u, 5]).mean()), 2)}

    boot = [rng.integers(0, n, n) for _ in range(B)]
    L = len(LANGS)
    for fam in FAMS:
        for cond in CONDS:
            acc = {}
            for l in [EN, *LANGS]:
                p = bg.neural_preds("full", cond, l, fam)
                if p is None:
                    break
                enc = bg.encode_seeds(sc, p)
                acc[l] = (enc == sc.gold[None, :]).mean(0)
            if len(acc) < L + 1:
                print("skip", fam, cond, flush=True)
                continue
            Y = np.stack([100 * (acc[EN] - acc[l]) for l in LANGS])           # L x n
            F = np.stack([feats[l] for l in LANGS])                           # L x n x k
            FE = np.eye(L)                                                     # language intercepts

            def design(idx: np.ndarray, adjusted: bool):
                f = F[:, idx, :] if adjusted else F[:, idx, :1]
                fe = np.repeat(FE[:, None, :], len(idx), axis=1)
                return np.concatenate([f, fe], axis=2).reshape(L * len(idx), -1), Y[:, idx].reshape(-1)

            allidx = np.arange(n)
            key = f"{fam}|{cond}"
            res = {}
            for adjusted, name in ((False, "unadjusted"), (True, "adjusted")):
                X, y = design(allidx, adjusted)
                pt = fit(X, y)
                reps = np.array([fit(*design(b, adjusted)) for b in boot])
                k = F.shape[2] if adjusted else 1
                res[name] = {NAMES[j]: stat(pt[j], reps[:, j]) for j in range(k)}
            out["pooled"][key] = res
            for li, loc in enumerate(LANGS):
                def d1(idx):
                    return np.column_stack([F[li, idx, :], np.ones(len(idx))]), Y[li, idx]
                pt = fit(*d1(allidx))
                reps = np.array([fit(*d1(b))[0] for b in boot])
                out["per_language"][f"{key}|{loc}"] = stat(pt[0], reps)
            print("done", key, out["pooled"][key]["unadjusted"]["unseen"], out["pooled"][key]["adjusted"]["unseen"],
                  flush=True)
    target = bg.ROOT / f"results/cluster/stats/unseen_regression{'_cg' if bg.PAPER else ''}.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", target)


if __name__ == "__main__":
    main()
