#!/usr/bin/env python
"""Second benchmark: TF-IDF + LinearSVC on SIB-200 topic classification, all 205 languages, same settings as
run_tfidf_grid.py (same run function).

SIB-200 (Adelani et al., 2024) labels the Flores-200 sentences with seven topics; the splits (701 / 99 / 204) share
sentence IDs across languages, and the non-English versions are professional translations of the English sentences.
Expects the dataset's files as data/raw/sib200/<lang>/{train,dev,test}.tsv (columns index_id, category, text). Writes
the processed splits to data/processed/sib200/<lang>.jsonl in the format of the MASSIVE splits (id, utt, intent,
partition), so `langgap train --data data/processed/sib200/<lang>.jsonl` also works, the predictions to
results/cluster/tfidf/sib200/<feature>_<lang>.jsonl and a summary to results/cluster/tfidf/sib200_summary.json.

The official test split has 204 sentences, so gaps on it have wide intervals. A second pass therefore scores all 1,004
sentences by five-fold cross-validation with the proportions of the official splits (70% fit, 10% for selecting C,
20% scored); folds are drawn once on the sentence IDs and shared by all languages, so gaps stay paired. Predictions:
results/cluster/tfidf/sib200_cv/<feature>_<lang>.jsonl (each sentence once). A third pass repeats the cross-validation
on lowercased text without punctuation (sib200_cv_norm/), because SIB-200 text, unlike MASSIVE text, is cased.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.svm import LinearSVC

from langgap.classical import run_tfidf_grid as g
from langgap.paper import fig_complexity as fc

RAW = Path("data/raw/sib200")
PROCESSED = Path("data/processed/sib200")
PARTITIONS = {"train": "train", "dev": "dev", "test": "test"}


def build(lang: str) -> None:
    target = g.ROOT / PROCESSED / f"{lang}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for split, partition in PARTITIONS.items():
            with (g.ROOT / RAW / lang / f"{split}.tsv").open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE):
                    handle.write(json.dumps({"id": row["index_id"], "utt": row["text"], "intent": row["category"],
                                             "partition": partition}, ensure_ascii=False) + "\n")


CV_FOLDS, CV_SEED = 5, 20261228


def cv_rows(lang: str) -> list[dict]:
    """All sentences of one language in the order the folds are drawn on (by sentence ID)."""
    return sorted((json.loads(line) for line in (g.ROOT / PROCESSED / f"{lang}.jsonl").open(encoding="utf-8")),
                  key=lambda r: int(r["id"]))


def cv_folds(y: np.ndarray):
    """Yield (fold, fit, dev, test) index arrays: 70% fit, 10% dev, 20% scored, over rows in cv_rows order.

    ids and labels are identical in every language, so every language gets the same folds (also used by the neural
    runs in langgap.models.sib200_neural)."""
    for fold, (rest, test) in enumerate(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=CV_SEED).split(y, y)):
        inner = StratifiedShuffleSplit(1, test_size=0.125, random_state=CV_SEED + fold)
        fit, dev = next(inner.split(y[rest], y[rest]))
        yield fold, rest[fit], rest[dev], test


def run_cv(job: tuple[str, str]) -> dict:
    """Five-fold cross-validation over all sentences of one language; same features, classifier and C grid as g.run."""
    feat, lang, normalized = job
    rows = cv_rows(lang)
    ids = [r["id"] for r in rows]
    # MASSIVE text is lowercased and has almost no punctuation; SIB-200 text is cased and punctuated, which splits
    # word forms in scripts with letter case. The normalized pass lowercases and strips punctuation (fc.normalize).
    clean = fc.normalize if normalized else (lambda t: unicodedata.normalize("NFKC", t))
    text = np.array([clean(r["utt"]) for r in rows], dtype=object)
    y = np.array([r["intent"] for r in rows])
    pred = np.empty(len(rows), dtype=object)
    chosen = []
    for fold, fit, dev, test in cv_folds(y):
        vec = TfidfVectorizer(sublinear_tf=True, lowercase=False, **g.FEATURES[feat])
        try:
            xfit, xdev = vec.fit_transform(text[fit]), vec.transform(text[dev])
        except ValueError:  # no word occurs twice (scripts written without spaces): predict the most frequent topic
            labels, counts = np.unique(y[fit], return_counts=True)
            pred[test] = labels[counts.argmax()]
            chosen.append(None)
            continue
        best = None
        for c in g.C_GRID:
            clf = LinearSVC(C=c, max_iter=20000).fit(xfit, y[fit])
            f = g.macro_f1(y[dev], clf.predict(xdev))
            if best is None or f > best[0]:
                best = (f, c, clf)
        chosen.append(best[1])
        pred[test] = best[2].predict(vec.transform(text[test]))
    target = g.OUT / ("sib200_cv_norm" if normalized else "sib200_cv") / f"{feat}_{lang}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for i, gold, p in zip(ids, y, pred):
            handle.write(json.dumps({"id": i, "gold_label": str(gold), "predicted_label": str(p)}) + "\n")
    return {"feature": feat, "locale": lang, "normalized": normalized, "selected_C": chosen, "items": len(ids),
            "cv_macro_f1": 100 * g.macro_f1(y, pred.astype(str))}


def main() -> None:
    langs = sorted(p.name for p in (g.ROOT / RAW).iterdir() if (p / "train.tsv").is_file())
    assert langs, f"no SIB-200 files under {g.ROOT / RAW}"
    if "--cv-only" not in sys.argv:
        for lang in langs:
            build(lang)
        jobs = [("sib200", feat, lang, (PROCESSED / f"{lang}.jsonl").as_posix()) for lang in langs
                for feat in g.FEATURES]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
            results = list(pool.map(g.run, jobs))
        (g.OUT / "sib200_summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"{len(results)} runs written for {len(langs)} languages")
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        cv = list(pool.map(run_cv, [(feat, lang, norm) for norm in (False, True) for lang in langs
                                    for feat in g.FEATURES], chunksize=4))
    (g.OUT / "sib200_cv_summary.json").write_text(json.dumps(cv, indent=1), encoding="utf-8")
    print(f"{len(cv)} cross-validated runs written")


if __name__ == "__main__":
    main()
