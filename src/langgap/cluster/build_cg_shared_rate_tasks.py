#!/usr/bin/env python
"""Shared learning rate on the common grid, same rule for every model.

For each model (Gemma, Qwen3, XLM-R, MuRIL) and extended condition (A+, B+, and C+: C+NE for the decoders), the
shared rate is the rate most of the eight languages select on the common grid {2e-5, 1e-4, 3e-4}; on a tie, 1e-4
(the rule used for Gemma B+). Every language whose selection differs is trained at the shared rate with seeds 42-44
(single-rate grid; reuse_from links an existing tuning run at that rate). Languages already covered by a finished
FP32 shared-rate run at the same rate (results/cluster/fp32shlr) are skipped.

Output: cluster/tasks_cg_shlr.tsv; results in results/cluster/cgshlr/<cond>/<loc>/<family>.
Run on the cluster from ~/acling:  langgap cluster build_cg_shared_rate_tasks [--dry]
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = REPO_ROOT
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
OUT = ROOT / "cluster/tasks_cg_shlr.tsv"
CFG = ROOT / "configs/cluster/fp32/cg_complete/shlr"
# (family, condition) -> main common-grid result dir (relative to results/cluster), source task list key
MAIN = {("gemma", "A_plus"): "fp32/A_plus_cg", ("gemma", "B_plus"): "fp32/B_plus_cg", ("gemma", "C_plus"): "fp32/C_plus_ne",
        ("qwen", "A_plus"): "fp32/A_plus_cg", ("qwen", "B_plus"): "fp32/B_plus_cg", ("qwen", "C_plus"): "fp32/C_plus_ne",
        ("xlmr", "A_plus"): "full/A_plus_cg", ("xlmr", "B_plus"): "full/B_plus_cg", ("xlmr", "C_plus"): "full/C_plus_cg",
        ("muril", "A_plus"): "full/A_plus_cg", ("muril", "B_plus"): "full/B_plus_cg", ("muril", "C_plus"): "full/C_plus_cg"}


def task_line(output: str) -> list[str]:
    for path in sorted((ROOT / "cluster").glob("*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 5 and parts[3] == output:
                return parts
    raise LookupError(output)


def selected(d: Path) -> float:
    hits = list(d.glob("*/selected_config.json"))
    assert len(hits) == 1, d
    return float(json.loads(hits[0].read_text(encoding="utf-8"))["learning_rate"])


def main(dry: bool) -> None:
    rows, report = [], []
    for (fam, cond), rel in MAIN.items():
        sel = {l: selected(ROOT / "results/cluster" / rel / l / fam) for l in LOCS}
        counts = Counter(sel.values())
        top = counts.most_common()
        shared = 1e-4 if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]
        differ = [l for l in LOCS if abs(sel[l] - shared) > 1e-12]
        report.append(f"{fam:6s} {cond:7s} shared {shared:g}  counts {dict(counts)}  rerun {differ}")
        for loc in differ:
            base = rel.split("/")[1].replace("_cg", "")
            covered = None
            for old in (ROOT / "results/cluster/fp32shlr" / base / loc / fam, ROOT / "results/cluster/fp32" / base / loc / fam):
                if list(old.glob("*/final/seed44/test_metrics.json")) and abs(selected(old) - shared) < 1e-12:
                    covered = old.relative_to(ROOT / "results/cluster").as_posix()
                    break
            if covered:
                report.append(f"    {loc}: covered by {covered}")
                continue
            task, config, data, output, model = task_line(f"results/cluster/{rel}/{loc}/{fam}")
            c = json.loads((ROOT / config).read_text(encoding="utf-8"))
            sh = c["pretrained_encoders"]["shared"]
            sh["learning_rate_grid"] = [shared]
            sh["reuse_from"] = ["/results/cluster/cgshlr/", f"/results/cluster/{rel.split('/')[0]}/"]
            target = CFG / f"{rel.split('/')[1]}_{fam}_{shared:g}.json"
            if not dry:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(c, indent=1), encoding="utf-8")
            new_out = f"results/cluster/cgshlr/{rel.split('/')[1]}/{loc}/{fam}"
            rows.append([f"cgshlr|{rel.split('/')[1]}|{fam}|{loc}", target.relative_to(ROOT).as_posix(), data, new_out, model])
    print("\n".join(report))
    print(f"{len(rows)} tasks")
    if not dry:
        OUT.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main("--dry" in sys.argv)
