#!/usr/bin/env python
"""Data-side test: slot delexicalization.

Every annotated slot value in MASSIVE ("[time : காலை ஐந்து மணிக்கு]") is replaced by the same placeholder in every
language ("<time>"), in the training, development, and test utterances of English and the seven South Asian
languages. Localized entity values (names, places, dates, times) therefore no longer differ between languages;
the remaining text, labels, and splits are unchanged. Gemma-3-270M and Qwen3-0.6B are trained under A+ and B+ with
the main configs (same grids, seeds, and selection), so delexicalized and original gaps can be compared directly.
Data: data/processed/massive8_delex/<locale>.jsonl; tasks: cluster/tasks_delex.tsv.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402

SLOT_RE = re.compile(r"\[\s*([^\[\]:]+?)\s*:\s*[^\[\]]*\]")
OUT_DIR = b.ROOT / "data/processed/massive8_delex"
TASK_FILE = b.ROOT / "cluster/tasks_delex.tsv"
FAMILIES = {"gemma": b.MODELS["gemma"], "qwen": b.MODELS["qwen"]}
CONDS = {"A_plus": 0, "B_plus": 1}


def delex(annot: str) -> str:
    return " ".join(SLOT_RE.sub(lambda m: f"<{m.group(1).strip()}>", annot).split())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}
    for loc in [b.EN, *b.SOUTH_ASIAN]:
        rows, n_slots = [], 0
        for line in (b.FULL_DIR / f"{loc}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            n_slots += len(SLOT_RE.findall(r["annot_utt"]))
            r["utt_original"], r["utt"] = r["utt"], delex(r["annot_utt"])
            rows.append(r)
        with (OUT_DIR / f"{loc}.jsonl").open("w", encoding="utf-8") as handle:
            for r in rows:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[loc] = {"rows": len(rows), "slots": n_slots}
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    lines = []
    for cond, slot in CONDS.items():
        for fam, keys in FAMILIES.items():
            for loc in [b.EN, *b.SOUTH_ASIAN]:
                lines.append("\t".join([f"delex|{cond}|{fam}|{loc}", f"configs/cluster/full/{cond}.json",
                                        (OUT_DIR / f"{loc}.jsonl").relative_to(b.ROOT).as_posix(),
                                        f"results/cluster/delex/{cond}/{loc}/{fam}", keys[slot]]))
    TASK_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(stats), len(lines), "tasks ->", TASK_FILE)


if __name__ == "__main__":
    main()
