"""Precision check, part 2: every other decoder experiment of the paper with FP32 master weights.

Covers the common learning-rate grid (A+/B+ cg), character-level tokenizers,
the slot-delexicalized data, the learning curve (25%, 50%), and clean/control training (original design).
Configs are copies with load_in_mixed_precision = false (configs/cluster_fp32/<original path>); common-grid configs
keep their reuse_from link, which now points at the FP32 A+/B+ runs. Outputs: results/cluster/fp32/... with the
scope as an extra path level for non-full scopes. Writes cluster/tasks_fp32b.tsv in priority order.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import re
from pathlib import Path

ROOT = REPO_ROOT
FAMS = {"gemma", "qwen"}
SA = {"en-US", "ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"}


def priority(scope: str, cond: str, loc: str) -> int | None:
    if scope == "full" and cond in ("A_plus_cg", "B_plus_cg"):
        return 0
    if scope == "delex":
        return 2
    if scope == "full" and cond == "C_char_plus":
        return 3
    if scope in ("lc25", "lc50"):
        return 4
    if re.fullmatch(r"q_.+_(clean|control)", scope):
        if cond in ("A", "A_plus", "B_plus", "C_plus"):
            return 5
        if cond in ("B", "C"):
            return 6
    return None


def main() -> None:
    seen, rows = set(), []
    for f in sorted((ROOT / "cluster").glob("tasks*.tsv")):
        if "fp32" in f.name:
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 5 or parts[0] in seen:
                continue
            scope, cond, fam, loc = parts[0].split("|")
            if fam not in FAMS:
                continue
            pr = priority(scope, cond, loc)
            if pr is None:
                continue
            seen.add(parts[0])
            rows.append((pr, parts))
    written = {}
    lines = []
    for pr, (task, config, data, output, model) in sorted(rows, key=lambda r: r[0]):
        if config not in written:
            c = json.loads((ROOT / config).read_text(encoding="utf-8"))
            for key, spec in c["pretrained_encoders"].items():
                if key == "shared":
                    spec["alignment_note"] = spec.get("alignment_note", "") + \
                        " Precision check: weights loaded in float32 (FP32 master weights, bfloat16 autocast)."
                else:
                    spec["load_in_mixed_precision"] = False
            target = ROOT / "configs/cluster_fp32" / Path(config).relative_to("configs/cluster")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(c, indent=1), encoding="utf-8")
            written[config] = target.relative_to(ROOT).as_posix()
        scope = task.split("|")[0]
        rel = Path(output).relative_to("results/cluster")
        new_out = Path("results/cluster/fp32") / (rel.relative_to("full") if scope == "full" else rel)
        lines.append("\t".join([f"fp32|{task}", written[config], data, new_out.as_posix(), model]))
    (ROOT / "cluster/tasks_fp32b.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {}
    for pr, (task, *_r) in rows:
        counts[pr] = counts.get(pr, 0) + 1
    print(len(lines), "tasks", dict(sorted(counts.items())), len(written), "configs")


if __name__ == "__main__":
    main()
