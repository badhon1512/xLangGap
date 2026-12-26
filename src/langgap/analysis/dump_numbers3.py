#!/usr/bin/env python
"""Collect three-seed results into results/cluster/stats/paper_numbers_3seed.json:
per-run test Macro-F1 and accuracy for seeds 42, 43, 44 with mean and standard deviation, the selected
learning rate, best epochs, and the three-seed statistics files."""
from __future__ import annotations

import glob
import json
import statistics as st
from pathlib import Path

SEEDS = (42, 43, 44)
out: dict = {"seeds": list(SEEDS), "scores": {}, "lr": {}, "best_epoch": {}, "incomplete": []}
for model_dir in sorted({Path(p).parents[2] for p in glob.glob("results/cluster/*/*/*/*/*/final/seed42/test_metrics.json")}):
    parts = model_dir.parts  # results cluster scope cond loc fam model
    scope, cond, loc, fam = parts[2], parts[3], parts[4], parts[5]
    key = f"{scope}|{cond}|{fam}|{loc}"
    metrics, epochs = {}, {}
    for s in SEEDS:
        f = model_dir / "final" / f"seed{s}" / "test_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            metrics[s] = (100 * m["macro_f1"], 100 * m["accuracy"])
            man = json.loads((f.parent / "run_manifest.json").read_text())
            epochs[s] = man.get("best", {}).get("epoch")
    if len(metrics) < len(SEEDS):
        out["incomplete"].append(key)
    f1 = [metrics[s][0] for s in metrics]
    acc = [metrics[s][1] for s in metrics]
    out["scores"][key] = {
        "seeds": sorted(metrics),
        "macro_f1": {str(s): round(metrics[s][0], 2) for s in metrics},
        "accuracy": {str(s): round(metrics[s][1], 2) for s in metrics},
        "macro_f1_mean": round(st.mean(f1), 2), "macro_f1_sd": round(st.stdev(f1), 2) if len(f1) > 1 else None,
        "accuracy_mean": round(st.mean(acc), 2), "accuracy_sd": round(st.stdev(acc), 2) if len(acc) > 1 else None,
    }
    out["best_epoch"][key] = epochs
    sel = model_dir / "selected_config.json"
    if sel.exists():
        out["lr"][key] = json.loads(sel.read_text())["learning_rate"]
for name in ("neural3_gaps", "testside3_gaps", "frequency3_gaps", "tfidf_gaps"):
    path = Path(f"results/cluster/stats/{name}.json")
    out[name] = json.loads(path.read_text()) if path.exists() else None
Path("results/cluster/stats/paper_numbers_3seed.json").write_text(json.dumps(out, indent=1))
print(len(out["scores"]), "runs;", len(out["incomplete"]), "incomplete")
