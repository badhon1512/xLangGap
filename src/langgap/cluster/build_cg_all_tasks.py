#!/usr/bin/env python
"""Common learning-rate grid for every FP32 experiment.

Every extended condition (A+, B+, C+, and their follow-ups) should select its learning rate from the same grid,
{2e-5, 1e-4, 3e-4}, for every model. Several FP32 decoder experiments still searched a two-value grid. This script
scans all FP32 task lists, and for every task whose config has a multi-value grid different from the common grid it
writes a copy of the config with the common grid and reuse_from = ["/<cond>_cg/", "/<cond>/"], and a task whose
output directory replaces /<cond>/ with /<cond>_cg/. The runner then links the finished tuning runs, trains only the
missing learning rate, and retrains seeds 43 and 44 only if the dev selection changes.

Tasks already on the common grid, single-rate tasks (A, B, C, shared rate), and tasks whose original run is not
finished are skipped. Output: cluster/tasks_cg_all.tsv.
Run on the cluster from ~/acling:  langgap cluster build_cg_all_tasks [--dry]
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = REPO_ROOT
COMMON = [2e-05, 1e-04, 3e-04]
SOURCES = ["tasks_fp32.tsv", "tasks_fp32b.tsv", "tasks_ep30.tsv", "tasks_conf.tsv", "tasks_rt.tsv",
           "tasks_vocab.tsv", "tasks_vocab_enc.tsv", "tasks_enc_controls.tsv"]
OUT = ROOT / "cluster/tasks_cg_all.tsv"


def main(dry: bool) -> None:
    seen, rows, skipped = set(), [], Counter()
    configs: dict[str, str] = {}
    for name in SOURCES:
        path = ROOT / "cluster" / name
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 5 or not parts[3].startswith("results/cluster/fp32/"):
                continue
            task, config, data, output, model = parts
            if task in seen:
                continue
            seen.add(task)
            c = json.loads((ROOT / config).read_text(encoding="utf-8"))
            grid = [float(x) for x in c["pretrained_encoders"]["shared"]["learning_rate_grid"]]
            if len(grid) < 2:
                skipped["single rate"] += 1
                continue
            if sorted(grid) == COMMON:
                skipped["already common"] += 1
                continue
            out_parts = output.split("/")
            cond = out_parts[-3]  # results/cluster/fp32/[scope/]<cond>/<loc>/<family>
            if not (ROOT / output).exists() or not list((ROOT / output).glob("*/final/seed44/test_metrics.json")):
                skipped["original unfinished"] += 1
                print("unfinished:", task, file=sys.stderr)
                continue
            new_cond = f"{cond}_cg"
            new_output = "/".join(out_parts[:-3] + [new_cond] + out_parts[-2:])
            if list((ROOT / new_output).glob("*/final/seed44/test_metrics.json")):
                skipped["common-grid run already finished"] += 1
                continue
            if config not in configs:
                c["pretrained_encoders"]["shared"]["learning_rate_grid"] = COMMON
                c["pretrained_encoders"]["shared"]["reuse_from"] = [f"/{new_cond}/", f"/{cond}/"]
                c["pretrained_encoders"]["shared"]["alignment_note"] = c["pretrained_encoders"]["shared"].get(
                    "alignment_note", "") + " Common grid {2e-5, 1e-4, 3e-4} (reuses the finished two-value-grid runs)."
                cpath = Path(config)
                target = cpath.with_name(f"{cpath.stem}_cg{cpath.suffix}")
                if not dry:
                    (ROOT / target).write_text(json.dumps(c, indent=1), encoding="utf-8")
                configs[config] = target.as_posix()
            new_task = task.replace(f"|{cond}|", f"|{new_cond}|")
            assert new_task != task, task
            rows.append([new_task, configs[config], data, new_output, model])
    # longest runs first (30 epochs, then full data), small subsets last
    def rank(r):
        t = r[0]
        return (0 if "|ep30|" in t else 2 if "|lc25|" in t or "|lc50|" in t or "|q_" in t else 1, "|qwen|" not in t)
    rows.sort(key=rank)
    by = Counter("|".join(r[0].split("|")[:-1]) for r in rows)
    for k, v in sorted(by.items()):
        print(f"{v:4d}  {k}")
    print(f"{len(rows)} tasks; skipped: {dict(skipped)}; {len(configs)} configs")
    if not dry:
        OUT.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main("--dry" in sys.argv)
