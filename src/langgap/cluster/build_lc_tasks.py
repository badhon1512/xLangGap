#!/usr/bin/env python
"""Learning curve over training-set size.

Training subsets with 25% and 50% of the official training split, stratified by intent and nested (the 25%
subset is contained in the 50% subset). The same source IDs are used for all eight languages, so the subsets
stay parallel. Development and test splits are unchanged (full). Conditions A+ (checkpoint weights) and B+
(random weights, released tokenizer) for Gemma and Qwen3, with the same configs and LR grids as on the full
data (LR selected on the full dev split with seed 42; seeds 43 and 44 reuse it).

Tasks are inserted before the first task that is neither done nor claimed, so they run next.
Run on the cluster from ~/acling:  langgap cluster build_lc_tasks
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402

FRACS = (25, 50)
CONDS = ("A_plus", "B_plus")
FAMS = ("gemma", "qwen")
LC_DIR = b.ROOT / "data/processed/massive_lc"


def subsets() -> dict[int, set]:
    en = b.load(b.EN)
    by_intent: dict[str, list[str]] = defaultdict(list)
    for r in en:
        if r["partition"] == "train":
            by_intent[r["intent"]].append(r["id"])
    rng = random.Random(f"{b.SEED}-learning-curve")
    keep = {f: set() for f in FRACS}
    for intent in sorted(by_intent):
        ids = sorted(by_intent[intent])
        rng.shuffle(ids)  # nested: each fraction takes a prefix of the same permutation
        for f in FRACS:
            keep[f] |= set(ids[:max(1, round(len(ids) * f / 100))])
    assert keep[25] <= keep[50]
    return keep


def main() -> None:
    keep = subsets()
    data = {loc: b.load(loc) for loc in b.LOCALES}
    rows = []
    for f in FRACS:
        scope = f"lc{f}"
        for loc in b.LOCALES:
            out = [r for r in data[loc] if r["partition"] != "train" or r["id"] in keep[f]]
            b.write_rows(LC_DIR / scope / f"{loc}.jsonl", out)
        n_train = len(keep[f])
        print(f"{scope}: {n_train} training utterances per language")
        for cond in CONDS:
            config = json.loads((b.CONFIG_DIR / "full" / f"{cond}.json").read_text(encoding="utf-8"))
            config = copy.deepcopy(config)
            config["protocol"]["train_examples"] = n_train
            config["protocol"]["dataset"] = f"MASSIVE 1.1; scope {scope} ({f}% of training split, intent-stratified)"
            config["pretrained_encoders"]["shared"]["alignment_note"] += f" Learning curve: {f}% of training data."
            path = b.CONFIG_DIR / scope / f"{cond}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            slot = {"A_plus": 0, "B_plus": 1}[cond]
            for fam in FAMS:
                model = b.MODELS[fam][slot]
                for loc in b.LOCALES:
                    rows.append([f"{scope}|{cond}|{fam}|{loc}", path.relative_to(b.ROOT).as_posix(),
                                 (LC_DIR / scope / f"{loc}.jsonl").relative_to(b.ROOT).as_posix(),
                                 f"results/cluster/{scope}/{cond}/{loc}/{fam}", model])
    # small subsets first so the 25% curve completes even if time runs short
    print(f"{len(rows)} new tasks")
    state = b.ROOT / "cluster/state"
    done, claims = set(os.listdir(state / "done")), set(os.listdir(state / "claims"))
    path = b.ROOT / "cluster/tasks.tsv"
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {l.split("\t")[0] for l in lines}
    new = ["\t".join(r) for r in rows if r[0] not in names]
    first_open = next((i for i, l in enumerate(lines)
                       if (n := l.split("\t")[0].replace("|", "__")) not in done and n not in claims), len(lines))
    path.with_suffix(".tsv.pre_lc.bak").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = lines[:first_open] + new + lines[first_open:]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tasks.tsv: inserted {len(new)} tasks at line {first_open + 1}, now {len(out)} lines")


if __name__ == "__main__":
    main()
