"""Precision check: rerun the full-data decoder grid with FP32 master weights.

The original Gemma and Qwen3 runs load the weights in bfloat16 (load_in_mixed_precision = true), so AdamW keeps its
states and applies its updates in bfloat16, without an FP32 master copy. Here every decoder condition of the main
analyses is rerun with the weights loaded in float32; the trainer's bf16 flag still gives bfloat16 autocast, i.e.
standard mixed precision. Everything else (data, grids, seeds, selection) is unchanged, and no earlier run is reused.

Writes configs/cluster/fp32/<cond>.json and cluster/tasks_fp32.tsv (priority order: learning-rate contrast first).
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

ROOT = REPO_ROOT
CONDS = ["A", "A_lr1e4", "A_plus", "B_plus", "C_plus_ne", "C_plus", "B", "C", "C_ne"]
FAMS = ["gemma", "qwen"]
LOCS = ["en-US", "ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]


def original_tasks() -> dict:
    rows = {}
    for f in ("cluster/tasks.tsv", "cluster/tasks_later.tsv"):
        p = ROOT / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 5:
                continue
            scope, cond, fam, loc = parts[0].split("|")
            if scope == "full" and cond in CONDS and fam in FAMS:
                rows.setdefault((cond, fam, loc), parts)
    return rows


def main() -> None:
    orig = original_tasks()
    out_dir = ROOT / "configs/cluster/fp32"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    lines = []
    for cond in CONDS:
        for fam in FAMS:
            for loc in LOCS:
                task, config, data, output, model = orig[cond, fam, loc]
                if config not in written:
                    c = json.loads((ROOT / config).read_text(encoding="utf-8"))
                    for key, spec in c["pretrained_encoders"].items():
                        if key == "shared":
                            spec.pop("reuse_from", None)
                            spec["alignment_note"] = spec.get("alignment_note", "") + \
                                " Precision check: weights loaded in float32 (FP32 master weights, bfloat16 autocast)."
                        else:
                            spec["load_in_mixed_precision"] = False
                    target = out_dir / Path(config).name
                    target.write_text(json.dumps(c, indent=1), encoding="utf-8")
                    written[config] = target.relative_to(ROOT).as_posix()
                lines.append("\t".join([f"fp32|{cond}|{fam}|{loc}", written[config], data,
                                        f"results/cluster/fp32/{cond}/{loc}/{fam}", model]))
    (ROOT / "cluster/tasks_fp32.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(lines), "tasks;", len(written), "configs")


if __name__ == "__main__":
    main()
