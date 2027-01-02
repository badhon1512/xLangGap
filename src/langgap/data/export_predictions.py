"""Export the test predictions and scores of the neural models in a compact form.

Reads the training runs under ``results/cluster/`` and writes to ``results/predictions/``:

  runs.csv                      one row per run: setting, language, model, seed, learning rate, best epoch, scores
  <scope>/<condition>.csv.gz    one row per test item (``id``, ``gold_label``) and one column per run
                                (``<locale>/<family>/<seed>``) with the predicted intent

``langgap data unpack_predictions`` turns these files back into the run folders that the statistics read.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from langgap.paths import REPO_ROOT

RUNS = REPO_ROOT / "results/cluster"
OUT = REPO_ROOT / "results/predictions"
LOCALES = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
FAMILIES = ["gemma", "qwen", "xlmr", "muril"]
SEEDS = [42, 43, 44]
FIELDS = ["setting", "locale", "family", "model_key", "seed", "model_id", "revision", "learning_rate", "best_epoch",
          "dev_macro_f1", "test_macro_f1", "test_accuracy", "test_items"]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_setting(folder: Path) -> tuple[list[dict], dict, dict]:
    """Scores, gold labels and predictions of every finished run in one setting."""
    setting = folder.relative_to(RUNS).as_posix()
    rows, gold, columns = [], {}, {}
    for locale in LOCALES:
        for family in FAMILIES:
            for seed in SEEDS:
                hits = list((folder / locale / family).glob(f"*/final/seed{seed}/test_metrics.json"))
                if not hits:
                    continue
                if len(hits) > 1:
                    raise ValueError(f"more than one run for {setting} {locale} {family} {seed}")
                run = hits[0].parent
                metrics, manifest = load(hits[0]), load(run / "run_manifest.json")
                with (run / "test_predictions.jsonl").open(encoding="utf-8") as handle:
                    items = [json.loads(line) for line in handle]
                labels = {str(r["id"]): r["gold_label"] for r in items}
                if gold and labels != gold:
                    raise ValueError(f"test items differ in {setting} {locale} {family} {seed}")
                gold = gold or labels
                columns[f"{locale}/{family}/{seed}"] = {str(r["id"]): r["predicted_label"] for r in items}
                best = manifest["best"]
                rows.append({
                    "setting": setting, "locale": locale, "family": family, "model_key": run.parents[1].name,
                    "seed": seed, "model_id": manifest["model_id"], "revision": manifest["requested_revision"],
                    "learning_rate": manifest["learning_rate"], "best_epoch": best["epoch"],
                    "dev_macro_f1": best["macro_f1"], "test_macro_f1": metrics["macro_f1"],
                    "test_accuracy": metrics["accuracy"], "test_items": len(items)})
    return rows, gold, columns


def write_setting(setting: str, out: Path) -> list[dict]:
    rows, gold, columns = read_setting(RUNS / setting)
    path = out / f"{setting}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "gold_label", *columns])
    for item, label in gold.items():
        writer.writerow([item, label, *(c[item] for c in columns.values())])
    path.write_bytes(gzip.compress(buffer.getvalue().encode("utf-8"), 9, mtime=0))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="+", help="run settings, for example fp32/A_plus_cg full/A_plus_cg")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(write_setting, args.settings, [args.out] * len(args.settings)) for r in part]
    with (args.out / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs in {len(args.settings)} settings written to {args.out}")


if __name__ == "__main__":
    main()
