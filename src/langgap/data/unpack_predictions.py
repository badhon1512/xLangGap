"""Restore the run folders that the statistics read from the released predictions.

Reads ``results/predictions/`` (see ``langgap data export_predictions``) and writes, for every run,
``results/cluster/<setting>/<locale>/<family>/<model>/`` with ``selected_config.json`` and
``final/seed<seed>/{test_predictions.jsonl,test_metrics.json,run_manifest.json}``. Existing run folders are kept.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from langgap.paths import REPO_ROOT


def dump(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def unpack(source: Path, target: Path, prefix: str = "") -> int:
    with (source / "runs.csv").open(encoding="utf-8", newline="") as handle:
        by_setting = defaultdict(list)
        for row in csv.DictReader(handle):
            if row["setting"].startswith(prefix):
                by_setting[row["setting"]].append(row)
    written = 0
    for setting, runs in by_setting.items():
        with gzip.open(source / f"{setting}.csv.gz", "rt", encoding="utf-8", newline="") as handle:
            items = list(csv.DictReader(handle))
        for run in runs:
            model = target / setting / run["locale"] / run["family"] / run["model_key"]
            final = model / "final" / f"seed{run['seed']}"
            if (final / "test_metrics.json").exists():
                continue
            final.mkdir(parents=True, exist_ok=True)
            column = f"{run['locale']}/{run['family']}/{run['seed']}"
            with (final / "test_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for item in items:
                    gold, predicted = item["gold_label"], item[column]
                    handle.write(json.dumps({"id": item["id"], "locale": run["locale"], "gold_label": gold,
                                             "predicted_label": predicted, "correct": gold == predicted}) + "\n")
            rate = float(run["learning_rate"])
            dump(final / "run_manifest.json", {
                "status": "complete", "model_key": run["model_key"], "model_id": run["model_id"],
                "requested_revision": run["revision"], "seed": int(run["seed"]), "learning_rate": rate,
                "best": {"epoch": float(run["best_epoch"]), "macro_f1": float(run["dev_macro_f1"])}})
            dump(final / "test_metrics.json", {"examples": int(run["test_items"]), "accuracy": float(run["test_accuracy"]),
                                               "macro_f1": float(run["test_macro_f1"])})
            if not (model / "selected_config.json").exists():
                dump(model / "selected_config.json", {"learning_rate": rate, "metric": "macro_f1"})
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=REPO_ROOT / "results/predictions")
    ap.add_argument("--target", type=Path, default=REPO_ROOT / "results/cluster")
    ap.add_argument("--setting", default="", help="only settings that start with this text, for example fp32/A_plus")
    args = ap.parse_args()
    print(f"{unpack(args.source, args.target, args.setting)} runs written to {args.target}")


if __name__ == "__main__":
    main()
