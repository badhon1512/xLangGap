#!/usr/bin/env python
"""TF-IDF + LinearSVC on every data scope of the cluster grid (word uni+bigrams or char_wb 3-5 grams; LinearSVC, C selected on dev).

Scopes: full (eight locales) and q_<loc>_{clean,control} (English and <loc> on the same IDs).
Features: word uni+bigrams (whitespace tokens) and char_wb 3-5 grams; min_df 2, sublinear tf, NFKC,
no lowercasing. C in {0.1, 1, 10} selected per language on development Macro-F1; one test evaluation.
Writes test predictions to results/cluster/tfidf/<scope>/<feature>_<locale>.jsonl and a summary to
results/cluster/tfidf/summary.json. Statistics are computed later together with the neural results.
The solver seed was fixed after the stored predictions were made; a rerun changes 11 predictions over all 176 runs
(this grid and tfidf_all52), at most 0.06 Macro-F1 points per run.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import os
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

ROOT = REPO_ROOT
OUT = ROOT / "results/cluster/tfidf"
EN = "en-US"
SOUTH_ASIAN = ["ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]
C_GRID = (0.1, 1.0, 10.0)
FEATURES = {
    "word": dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, max_features=75000),
    "char": dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=150000),
}


def jobs() -> list[tuple[str, str, str, str]]:
    out = []
    for loc in [EN, *SOUTH_ASIAN]:
        out += [("full", feat, loc, f"data/processed/massive8/{loc}.jsonl") for feat in FEATURES]
    for loc in SOUTH_ASIAN:
        for kind in ("clean", "control"):
            for l in (EN, loc):
                out += [(f"q_{loc}_{kind}", feat, l, f"data/processed/massive_quality/{loc}/{kind}/{l}.jsonl")
                        for feat in FEATURES]
    return out


def macro_f1(gold, pred) -> float:
    return f1_score(gold, pred, labels=np.unique(gold), average="macro", zero_division=0)


def run(job: tuple[str, str, str, str]) -> dict:
    scope, feat, loc, path = job
    target = OUT / scope / f"{feat}_{loc}.jsonl"
    split = {"train": [], "dev": [], "test": []}
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        split[r["partition"]].append((r["id"], unicodedata.normalize("NFKC", r["utt"]), r["intent"]))
    vec = TfidfVectorizer(sublinear_tf=True, lowercase=False, **FEATURES[feat])
    xtr = vec.fit_transform([u for _, u, _ in split["train"]])
    ytr = [y for _, _, y in split["train"]]
    xdv, ydv = vec.transform([u for _, u, _ in split["dev"]]), [y for _, _, y in split["dev"]]
    best = None
    for c in C_GRID:
        clf = LinearSVC(C=c, max_iter=20000, random_state=42).fit(xtr, ytr)
        f = macro_f1(np.array(ydv), clf.predict(xdv))
        if best is None or f > best[0]:
            best = (f, c, clf)
    f_dev, c, clf = best
    pred = clf.predict(vec.transform([u for _, u, _ in split["test"]]))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for (i, _, y), p in zip(split["test"], pred):
            handle.write(json.dumps({"id": i, "gold_label": y, "predicted_label": str(p)}) + "\n")
    gold = [y for _, _, y in split["test"]]
    result = {"scope": scope, "feature": feat, "locale": loc, "selected_C": c, "dev_macro_f1": 100 * f_dev,
              "test_macro_f1": 100 * macro_f1(np.array(gold), pred), "test_accuracy": 100 * accuracy_score(gold, pred),
              "train_examples": len(split["train"]), "test_examples": len(split["test"])}
    print(f"{scope:22s} {feat} {loc} C={c} test={result['test_macro_f1']:.2f}", flush=True)
    return result


def main() -> None:
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, jobs()))
    (OUT / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{len(results)} runs written to {OUT}")


if __name__ == "__main__":
    main()
