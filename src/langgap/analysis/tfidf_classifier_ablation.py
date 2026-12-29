#!/usr/bin/env python
"""Does the TF-IDF English-minus-target gap depend on the linear classifier? (CPU only; trains on the full splits.)

The reference classifier of the paper is TF-IDF + LinearSVC. This check keeps the features of
`langgap classical run_tfidf_grid` fixed (word uni+bigrams, char_wb 3-5 grams; min_df 2, sublinear tf, NFKC, no
lowercasing) and swaps the classifier: LinearSVC (reference), multinomial logistic regression, ridge classifier and
complement naive Bayes. One hyperparameter per classifier is selected per language on development Macro-F1 (the
LinearSVC grid is the paper's; the other grids are wider and each run records whether its choice sits at a grid edge);
the test split is scored once. Gaps use the same paired, intent-stratified bootstrap as `langgap stats bootstrap_gaps tfidf`.

Writes predictions to results/cluster/tfidf_clf/<classifier>/<feature>_<locale>.jsonl (not tracked) and the summary to
analysis/southasian_fp32/tfidf_classifier_ablation.json.
"""
from __future__ import annotations

import json
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from langgap.classical.run_tfidf_grid import EN, FEATURES, SOUTH_ASIAN
from langgap.paths import REPO_ROOT
from langgap.stats import bootstrap_gaps as bg

ROOT = REPO_ROOT
PRED = ROOT / "results/cluster/tfidf_clf"
TARGET = ROOT / "analysis/southasian_fp32/tfidf_classifier_ablation.json"
REFERENCE = "linearsvc"
# classifier -> (constructor from one hyperparameter value, grid selected on dev Macro-F1)
CLASSIFIERS = {
    "linearsvc": (lambda v: LinearSVC(C=v, max_iter=20000), (0.1, 1.0, 10.0)),
    "logreg": (lambda v: LogisticRegression(C=v, max_iter=2000), (1.0, 10.0, 100.0, 1000.0)),
    "ridge": (lambda v: RidgeClassifier(alpha=v), (0.001, 0.01, 0.1, 1.0, 10.0)),
    "cnb": (lambda v: ComplementNB(alpha=v), (0.01, 0.1, 1.0, 3.0, 10.0)),
}


def macro_f1(gold, pred) -> float:
    return f1_score(gold, pred, labels=np.unique(gold), average="macro", zero_division=0)


def run(job: tuple[str, str]) -> list[dict]:
    """All classifiers for one (feature, locale): the vectorizer is fitted once on the training split."""
    feat, loc = job
    split = {"train": [], "dev": [], "test": []}
    for line in (ROOT / f"data/processed/massive8/{loc}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        split[r["partition"]].append((r["id"], unicodedata.normalize("NFKC", r["utt"]), r["intent"]))
    vec = TfidfVectorizer(sublinear_tf=True, lowercase=False, **FEATURES[feat])
    xtr = vec.fit_transform([u for _, u, _ in split["train"]])
    ytr = [y for _, _, y in split["train"]]
    xdv, ydv = vec.transform([u for _, u, _ in split["dev"]]), np.array([y for _, _, y in split["dev"]])
    xte, gold = vec.transform([u for _, u, _ in split["test"]]), [y for _, _, y in split["test"]]
    rows = []
    for name, (make, grid) in CLASSIFIERS.items():
        best = None
        for value in grid:
            clf = make(value).fit(xtr, ytr)
            f = macro_f1(ydv, clf.predict(xdv))
            if best is None or f > best[0]:  # ties keep the first (smallest) grid value, as in run_tfidf_grid
                best = (f, value, clf)
        f_dev, value, clf = best
        pred = clf.predict(xte)
        target = PRED / name / f"{feat}_{loc}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for (i, _, y), p in zip(split["test"], pred):
                handle.write(json.dumps({"id": i, "gold_label": y, "predicted_label": str(p)}) + "\n")
        rows.append({"classifier": name, "feature": feat, "locale": loc, "selected": value, "grid": list(grid),
                     "selected_at_grid_edge": value in (grid[0], grid[-1]),
                     "dev_macro_f1": 100 * f_dev, "test_macro_f1": 100 * macro_f1(np.array(gold), pred),
                     "test_accuracy": 100 * accuracy_score(gold, pred)})
        print(f"{name:10s} {feat} {loc} selected={value} test={rows[-1]['test_macro_f1']:.2f}", flush=True)
    return rows


def gaps() -> dict:
    """English-minus-target Macro-F1 gaps per classifier, and each classifier's gap minus the LinearSVC gap."""
    rng = np.random.default_rng(bg.SEED)
    out: dict = {}
    for feat in FEATURES:
        en = {name: bg.read(PRED / name / f"{feat}_{EN}.jsonl") for name in CLASSIFIERS}
        ids = sorted(en[REFERENCE])
        sc = bg.Scorer(ids, [en[REFERENCE][i][0] for i in ids], rng)
        pe = {name: sc.encode(en[name]) for name in CLASSIFIERS}
        px = {(name, loc): sc.encode(bg.read(PRED / name / f"{feat}_{loc}.jsonl"))
              for name in CLASSIFIERS for loc in SOUTH_ASIAN}
        gap = lambda name, loc, r: sc.macro_f1(pe[name], r) - sc.macro_f1(px[name, loc], r)
        for name in CLASSIFIERS:
            for loc in SOUTH_ASIAN:
                cell = {"gap": sc.stat(lambda r: gap(name, loc, r))}
                if name != REFERENCE:
                    cell["gap_minus_linearsvc"] = sc.stat(lambda r: gap(name, loc, r) - gap(REFERENCE, loc, r))
                out[f"{name}|{feat}|{loc}"] = cell
            mean = lambda r, name=name: sum(gap(name, loc, r) for loc in SOUTH_ASIAN) / len(SOUTH_ASIAN)
            cell = {"gap": sc.stat(mean)}
            if name != REFERENCE:
                ref = lambda r: sum(gap(REFERENCE, loc, r) for loc in SOUTH_ASIAN) / len(SOUTH_ASIAN)
                cell["gap_minus_linearsvc"] = sc.stat(lambda r: mean(r) - ref(r))
            out[f"{name}|{feat}|mean7"] = cell
        print("gaps", feat, flush=True)
    return out


def order_agreement(g: dict) -> dict:
    """Spearman correlation of the seven per-language gaps of each classifier with the LinearSVC gaps."""
    out = {}
    for feat in FEATURES:
        ref = [float(g[f"{REFERENCE}|{feat}|{loc}"]["gap"]["point"]) for loc in SOUTH_ASIAN]
        for name in CLASSIFIERS:
            if name != REFERENCE:
                rho = spearmanr(ref, [float(g[f"{name}|{feat}|{loc}"]["gap"]["point"]) for loc in SOUTH_ASIAN])
                out[f"{name}|{feat}"] = round(float(rho.statistic), 3)
    return out


def main() -> None:
    jobs = [(feat, loc) for feat in FEATURES for loc in [EN, *SOUTH_ASIAN]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = [row for rows in pool.map(run, jobs) for row in rows]
    g = gaps()
    result = {"bootstrap_samples": bg.B, "reference": REFERENCE, "features": {k: dict(v) for k, v in FEATURES.items()},
              "runs": runs, "gaps": g, "spearman_with_linearsvc": order_agreement(g)}
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written", TARGET)


if __name__ == "__main__":
    main()
