#!/usr/bin/env python
"""Robustness check: extend the checkpoint (A+) learning-rate grid below 2e-5.

Most checkpoint runs selected 2e-5, the lowest rate of the common grid. For the two decoders (Gemma, Qwen3)
and every language, this adds 1e-5: grid {1e-5, 2e-5, 1e-4, 3e-4}, reuse_from links the finished common-grid A+ runs, so
only the 1e-5 run trains (seed 42), and seeds 43/44 retrain only if 1e-5 is selected. The main results keep the shared
three-value grid; this is reported as a robustness check. Outputs: results/cluster/{fp32,full}/A_plus_cglo/<loc>/<family>.
The 16 tasks are inserted into cluster/tasks_cg_complete.tsv right after the last back-translation / round-trip task.
Run on the cluster from ~/acling:  langgap cluster build_alow_tasks [--dry]
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

ROOT = REPO_ROOT
TASKS = ROOT / "cluster/tasks_cg_complete.tsv"
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
FAMILIES = {"decoders": {"gemma": "fp32/A_plus_cg", "qwen": "fp32/A_plus_cg"},
            "encoders": {"xlmr": "full/A_plus_cg", "muril": "full/A_plus_cg"}}  # lower priority
MAIN = FAMILIES["encoders" if "--encoders" in sys.argv else "decoders"]
GRID = [1e-05, 2e-05, 1e-04, 3e-04]
CFG = ROOT / "configs/cluster/fp32/cg_complete/alow"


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
                sh["reuse_from"] = ["/A_plus_cglo/", "/A_plus_cg/"]
                sh["alignment_note"] = sh.get("alignment_note", "") + " Robustness check: checkpoint grid extended to 1e-5."
                # unique name per source config (the decoders' file A_plus_cg_lo.json is already in use)
                target = (CFG / (Path(config).stem + "_lo.json") if MAIN is FAMILIES["decoders"]
                          else CFG / (config.replace("configs/cluster/", "").replace("/", "__")[:-5] + "_lo.json"))
                assert not (MAIN is not FAMILIES["decoders"] and target.name == "A_plus_cg_lo.json"), target
                if not dry:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(c, indent=1), encoding="utf-8")
                configs[config] = target.relative_to(ROOT).as_posix()
            new_out = out.replace("/A_plus_cg/", "/A_plus_cglo/")
            rows.append([f"alow|{rel.split('/')[0]}|A_plus_cglo|{fam}|{loc}", configs[config], data, new_out, model])
    lines = [l for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {l.split("\t")[0] for l in lines}
    rows = [r for r in rows if r[0] not in names]
    if "--encoders" in sys.argv:  # after the main tasks, before the clean/control variants
        def used(t: str) -> bool:
            return not t.startswith("cg|") or "|q_" not in t or (
                "C_plus_cg" in t and ("_clean|" in t or "_controlcd|" in t or t.startswith("cg|fp32|q_")) and "controld" not in t)
        last = max(i for i, l in enumerate(lines) if used(l.split("\t")[0]))
    else:
        last = max(i for i, l in enumerate(lines) if "|bt|" in l.split("\t")[0] or "|rt|" in l.split("\t")[0])
    print(f"{len(rows)} new tasks, inserted after line {last + 1} of {len(lines)}; configs: {sorted(configs.values())}")
    if not dry:
        TASKS.with_suffix(".tsv.pre_alow_enc" if "--encoders" in sys.argv else ".tsv.pre_alow").write_text("\n".join(lines) + "\n", encoding="utf-8")
        new = lines[:last + 1] + ["\t".join(r) for r in rows] + lines[last + 1:]
        tmp = TASKS.with_suffix(".tmp")
        tmp.write_text("\n".join(new) + "\n", encoding="utf-8")
        tmp.replace(TASKS)
        print("wrote", TASKS, len(new), "lines")


if __name__ == "__main__":
    main("--dry" in sys.argv)
