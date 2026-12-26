#!/usr/bin/env python
"""Robustness check: extend the random-weight (B+) learning-rate grid below 2e-5.

Companion to build_alow_tasks.py (A+ with 1e-5): for the checkpoint contrast A+ - B+ to compare equal grids, B+ also
gets 1e-5 for all four models and every language: grid {1e-5, 2e-5, 1e-4, 3e-4}, reuse_from links the finished
common-grid B+ runs, so only the 1e-5 run trains (seed 42), and seeds 43/44 retrain only if 1e-5 is selected.
Outputs: results/cluster/{fp32,full}/B_plus_cglo/<loc>/<family>. The 32 tasks are inserted at the top of
cluster/tasks_cg_complete.tsv (every earlier task is done or claimed), decoders first because they run longest.
Run on the cluster from ~/acling:  langgap cluster build_blow_tasks [--dry]
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

ROOT = REPO_ROOT
TASKS = ROOT / "cluster/tasks_cg_complete.tsv"
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
MAIN = {"qwen": "fp32/B_plus_cg", "gemma": "fp32/B_plus_cg", "xlmr": "full/B_plus_cg", "muril": "full/B_plus_cg"}
GRID = [1e-05, 2e-05, 1e-04, 3e-04]
CFG = ROOT / "configs/cluster/fp32/cg_complete/blow"


def task_line(output: str) -> list[str]:
    for path in sorted((ROOT / "cluster").glob("*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 5 and parts[3] == output:
                return parts
    raise LookupError(output)


def main(dry: bool) -> None:
    rows, configs = [], {}
    for fam, rel in MAIN.items():
        for loc in LOCS:
            out = f"results/cluster/{rel}/{loc}/{fam}"
            assert list((ROOT / out).glob("*/final/seed44/test_metrics.json")), out
            task, config, data, _, model = task_line(out)
            if config not in configs:
                c = json.loads((ROOT / config).read_text(encoding="utf-8"))
                sh = c["pretrained_encoders"]["shared"]
                sh["learning_rate_grid"] = GRID
                sh["reuse_from"] = ["/B_plus_cglo/", "/B_plus_cg/"]
                sh["alignment_note"] = sh.get("alignment_note", "") + " Robustness check: random-weight grid extended to 1e-5."
                target = CFG / (config.replace("configs/cluster/", "").replace("/", "__")[:-5] + "_blo.json")
                if not dry:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(c, indent=1), encoding="utf-8")
                configs[config] = target.relative_to(ROOT).as_posix()
            new_out = out.replace("/B_plus_cg/", "/B_plus_cglo/")
            rows.append([f"blow|{rel.split('/')[0]}|B_plus_cglo|{fam}|{loc}", configs[config], data, new_out, model])
    lines = [l for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {l.split("\t")[0] for l in lines}
    rows = [r for r in rows if r[0] not in names]
    print(f"{len(rows)} new tasks at the top of {len(lines)}; configs: {sorted(configs.values())}")
    for r in rows[:2] + rows[-2:]:
        print("  ", r)
    if not dry:
        TASKS.with_suffix(".tsv.pre_blow").write_text("\n".join(lines) + "\n", encoding="utf-8")
        new = ["\t".join(r) for r in rows] + lines
        tmp = TASKS.with_suffix(".tmp")
        tmp.write_text("\n".join(new) + "\n", encoding="utf-8")
        tmp.replace(TASKS)
        print("wrote", TASKS, len(new), "lines")


if __name__ == "__main__":
    main("--dry" in sys.argv)
