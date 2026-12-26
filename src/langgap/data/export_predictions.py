"""Export anonymized per-run test predictions for the seven-language paper.

Keeps only: id, locale, condition, model, seed, gold_label, predicted_label (no utterances, paths, or host names).
Decoders: FP32 runs A, B, C, A+, B+, C+ for English and the seven South Asian languages, seeds 42-44.
TF-IDF: word and char linear SVMs (one run).
Writes release/predictions/decoder_predictions.csv.gz and tfidf_predictions.csv.gz plus a README.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import csv
import gzip
import io
import json
from pathlib import Path

ROOT = REPO_ROOT
OUT = ROOT / "release/predictions"
LOCS = ["en-US", "bn-BD", "hi-IN", "ur-PK", "kn-IN", "ml-IN", "ta-IN", "te-IN"]
CONDS = ["A", "B", "C", "A_plus", "B_plus", "C_plus"]
FAMS = {"gemma": "Gemma-3-270M", "qwen": "Qwen3-0.6B"}
FIELDS = ["id", "locale", "condition", "model", "seed", "gold_label", "predicted_label"]


def rows_from(path: Path):
    with path.open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            yield r["id"], r["gold_label"], r["predicted_label"]


def write(name: str, records) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(OUT / name, "wt", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(FIELDS)
        for rec in records:
            w.writerow(rec); n += 1
    return n


def decoder_records():
    for cond in CONDS:
        for fam, mname in FAMS.items():
            for loc in LOCS:
                for seed in (42, 43, 44):
                    p = next((ROOT / "results/cluster/fp32" / cond / loc / fam).glob(f"*/final/seed{seed}/test_predictions.jsonl"))
                    for i, g, pr in rows_from(p):
                        yield [i, loc, cond.replace("_plus", "+"), mname, seed, g, pr]


def tfidf_records():
    for feat in ("word", "char"):
        for loc in LOCS:
            p = ROOT / "results/cluster/tfidf/full" / f"{feat}_{loc}.jsonl"
            for i, g, pr in rows_from(p):
                yield [i, loc, "-", f"TF-IDF {feat}", "-", g, pr]


if __name__ == "__main__":
    n1 = write("decoder_predictions.csv.gz", decoder_records())
    n2 = write("tfidf_predictions.csv.gz", tfidf_records())
    (OUT / "README.md").write_text(
        "# Per-run test predictions\n\n"
        "MASSIVE 1.1 test split (2,974 items per locale), English and seven South Asian locales.\n\n"
        "- `decoder_predictions.csv.gz`: Gemma-3-270M and Qwen3-0.6B, conditions A, B, C (5 epochs) and A+, B+, C+ "
        "(15 epochs), seeds 42-44, FP32 master weights.\n"
        "- `tfidf_predictions.csv.gz`: linear SVMs on word or character TF-IDF features.\n\n"
        "Columns: " + ", ".join(FIELDS) + ". Item `id`s are the MASSIVE IDs, shared across locales, so rows pair "
        "across languages for the paired bootstrap and McNemar tests.\n", encoding="utf-8")
    print(n1, n2)
