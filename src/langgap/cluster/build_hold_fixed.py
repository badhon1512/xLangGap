#!/usr/bin/env python
"""Queue the MuRIL tasks with the confounder controls applied.

- Extended conditions on the full data use the common grid {2e-5, 1e-4, 3e-4}: A_plus_cg, B_plus_cg,
  C_plus_cg (MuRIL, XLM-R), and C_plus_ne for the decoders (no-EOS tokenizer + common grid). A+ runs that already
  started reuse their finished tuning/final runs (runner option reuse_from).
- MuRIL control runs use the clean-development control (scope q_<loc>_controlcd).
- MuRIL keeps the original controlled tokenizers (encoder, pools the first token).
Order: MuRIL full A/A+/B+/C+, then MuRIL clean/control A and C+, then MuRIL
clean/control A+ and B+, then the five-epoch random-weight conditions B and C.
Appends to cluster/tasks.tsv and cluster/tasks_later.tsv; the held list is kept as tasks_hold.tsv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402
from langgap.cluster.build_confounder_tasks import COMMON_GRID, DECODERS, noeos_config, save  # noqa: E402


def cg_config(src: Path, dst: Path, reuse: str | None) -> str:
    config = json.loads(src.read_text(encoding="utf-8"))
    config["pretrained_encoders"]["shared"]["learning_rate_grid"] = COMMON_GRID
    if reuse:
        config["pretrained_encoders"]["shared"]["reuse_from"] = [f"/{reuse}_cg/", f"/{reuse}/"]
    return save(config, dst)


def convert(row: list[str]) -> list[str]:
    task, config, data, output, model = row
    scope, cond, fam, loc = task.split("|")
    if scope == "full" and cond in ("A_plus", "B_plus", "C_plus"):
        src = b.ROOT / config
        if fam in DECODERS and cond == "C_plus":
            new = "C_plus_ne"
            config = save(noeos_config(src, COMMON_GRID), src.with_name("C_plus_ne.json"))
        else:
            new = f"{cond}_cg"
            config = cg_config(src, src.with_name(src.name.replace(cond, new)), cond)
        cond = new
    elif scope.endswith("_control"):
        scope += "cd"
        data = data.replace("/control/", "/controlcd/")
        assert (b.ROOT / data).exists(), data
    return [f"{scope}|{cond}|{fam}|{loc}", config, data, f"results/cluster/{scope}/{cond}/{loc}/{fam}", model]


def tier(task: str) -> int:
    scope, cond, fam, loc = task.split("|")
    if scope == "full":
        return 3 if cond in ("B", "C") else 0
    return 1 if cond in ("A", "C_plus") else (2 if cond in ("A_plus", "B_plus") else 3)


def main() -> None:
    held = [l.split("\t") for l in (b.ROOT / "cluster/tasks_hold.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = sorted((convert(r) for r in held), key=lambda r: tier(r[0]))
    assert len({r[0] for r in rows}) == len(rows)
    for name in ("tasks.tsv", "tasks_later.tsv"):
        path = b.ROOT / "cluster" / name
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        path.with_suffix(".tsv.pre_release.bak").write_text("\n".join(lines) + "\n", encoding="utf-8")
        names = {l.split("\t")[0] for l in lines}
        added = ["\t".join(r) for r in rows if r[0] not in names]
        path.write_text("\n".join(lines + added) + "\n", encoding="utf-8")
        print(f"{name}: appended {len(added)}, now {len(lines) + len(added)}")
    from collections import Counter
    print(Counter((tier(r[0]), r[0].split("|")[1]) for r in rows))


if __name__ == "__main__":
    main()
