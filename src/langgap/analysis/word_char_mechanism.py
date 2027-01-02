"""Why do word and character TF-IDF classifiers have different gaps? (CPU only; linear models fit in seconds.)

1. Existing word/char TF-IDF predictions: gap on test items whose target utterance contains a word form unseen in the
   target training split vs items without such words (whitespace words after NFKC + lowercasing).
2. Feature sweep with the same SVM protocol (C from {0.1, 1, 10} on dev): word unigrams, word 1-2-grams, character
   n-grams within word boundaries of lengths 1-2, 2-4, 3-5, 5-8, and word+char combined. Mean gap over the seven
   languages, overall and on unseen-word items, with item-bootstrap intervals (deterministic fits).
Output: analysis/southasian_fp32/word_char_mechanism.json
"""
from __future__ import annotations

import json
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]
DATA = bg.ROOT / "data/processed/massive8"
CONFIGS = {
    "word_1": [dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=75000)],
    "word_1_2": [dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, max_features=75000)],
    "char_1_2": [dict(analyzer="char_wb", ngram_range=(1, 2), min_df=2, max_features=150000)],
    "char_2_4": [dict(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=150000)],
    "char_3_5": [dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=150000)],
    "char_5_8": [dict(analyzer="char_wb", ngram_range=(5, 8), min_df=2, max_features=150000)],
    "word_plus_char": [dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, max_features=75000),
                       dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=150000)],
}
MAIN = {"word_1_2": "word", "char_3_5": "char"}  # sweep rows that are the main word and character classifiers


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower()


def load(loc):
    split = {"train": [], "dev": [], "test": []}
    for line in (DATA / f"{loc}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        split[r["partition"]].append((r["id"], unicodedata.normalize("NFKC", r["utt"]), r["intent"]))
    return split


def fit(job):
    name, loc = job
    s = load(loc)
    vecs = [TfidfVectorizer(sublinear_tf=True, lowercase=False, **kw) for kw in CONFIGS[name]]
    xtr = hstack([v.fit_transform([u for _, u, _ in s["train"]]) for v in vecs]).tocsr()
    tr = lambda part: hstack([v.transform([u for _, u, _ in s[part]]) for v in vecs]).tocsr()
    xdv, xte = tr("dev"), tr("test")
    ytr, ydv = [y for *_, y in s["train"]], [y for *_, y in s["dev"]]
    best = None
    for c in (0.1, 1.0, 10.0):
        clf = LinearSVC(C=c, max_iter=20000, random_state=42).fit(xtr, ytr)
        f = f1_score(ydv, clf.predict(xdv), labels=np.unique(ydv), average="macro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, clf)
    pred = best[1].predict(xte)
    return name, loc, {i: (y, str(p)) for (i, _, y), p in zip(s["test"], pred)}


def unseen_mask(loc, ids):
    s = load(loc)
    vocab = {w for _, u, _ in s["train"] for w in norm(u).split()}
    test = {i: u for i, u, _ in s["test"]}
    return np.array([any(w not in vocab for w in norm(test[i]).split()) for i in ids])


def main() -> None:
    rng = np.random.default_rng(bg.TFIDF_DRAW)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    unseen = {l: unseen_mask(l, ids) for l in SA}
    out: dict = {"unseen_share": {l: round(float(m.mean()) * 100, 1) for l, m in unseen.items()}, "existing": {}, "sweep": {}}

    def gaps(enc, keep_fn=None):
        def g(r):
            vals = []
            for l in SA:
                k = None if keep_fn is None else keep_fn(l)
                vals.append(bg.seed_mean_f1(sc, enc[EN], r, k) - bg.seed_mean_f1(sc, enc[l], r, k))
            return np.mean(vals, axis=0)
        return g

    # 1. existing word/char predictions
    for feat in ("word", "char"):
        enc = {l: bg.encode_seeds(sc, [bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"{feat}_{l}.jsonl")]) for l in LOCS}
        out["existing"][feat] = {"all": sc.stat(gaps(enc)), "unseen": sc.stat(gaps(enc, lambda l: unseen[l])),
                                 "seen": sc.stat(gaps(enc, lambda l: ~unseen[l]))}
        print(feat, out["existing"][feat], flush=True)
    # 2. sweep
    # The two main configurations are the classifiers of the main tables: take their stored predictions, so that their
    # rows equal those tables on every machine (a refit can move a borderline prediction). The others are fitted here.
    preds: dict = {name: {l: bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"{feat}_{l}.jsonl") for l in LOCS}
                   for name, feat in MAIN.items()}
    jobs = [(n, l) for n in CONFIGS if n not in MAIN for l in LOCS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fit, jobs))
    for name, loc, p in results:
        preds.setdefault(name, {})[loc] = p
    for name in CONFIGS:
        enc = {l: bg.encode_seeds(sc, [preds[name][l]]) for l in LOCS}
        en_f1 = float(bg.seed_mean_f1(sc, enc[EN], None)[0])
        tg_f1 = float(np.mean([bg.seed_mean_f1(sc, enc[l], None)[0] for l in SA]))
        out["sweep"][name] = {"en_f1": round(en_f1, 2), "tgt_f1": round(tg_f1, 2), "all": sc.stat(gaps(enc)),
                              "unseen": sc.stat(gaps(enc, lambda l: unseen[l])),
                              "seen": sc.stat(gaps(enc, lambda l: ~unseen[l]))}
        print(name, out["sweep"][name], flush=True)
    path = bg.ROOT / "analysis/southasian_fp32/word_char_mechanism.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
