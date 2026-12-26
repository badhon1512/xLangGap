#!/usr/bin/env python
"""Two additions to the main grid: the epoch x learning-rate factorial and XLM-R control redraws.

1. Epoch vs. learning-rate factorial: condition A_lr1e4 is the short protocol (five epochs, same schedule
   and evaluation frequency as A) at learning rate 1e-4 instead of 2e-5, for all three families and all
   eight languages on the full splits. With A (5 ep, 2e-5) and the A+ tuning runs (15 ep, 2e-5 and 1e-4)
   this completes the 2x2 of training length x learning rate for the checkpoint models.

2. Control redraws for XLM-R: two further random control samples per target language (draws d2, d3),
   drawn exactly like the original control (same per-intent counts as the clean train/dev sets, clean
   test items) with a different random stream. XLM-R is trained on them under the conditions it already
   has on the original control (A+ and C+; A and C+ for Urdu and Kannada), so the clean-minus-control
   change can be compared across independent control samples. Configs of the original control are reused
   (sizes are identical).

Run on the cluster from ~/acling:  langgap cluster build_factorial_tasks
"""
from __future__ import annotations

import copy
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402

DRAWS = (2, 3)
NEAR_CLEAN = ("ur-PK", "kn-IN")


def factorial_tasks() -> list[list[str]]:
    rows = []
    for suffix, family_filter in (("", ("gemma", "qwen")), ("_xlmr", ("xlmr",))):
        config = json.loads((b.CONFIG_DIR / "full" / f"A{suffix}.json").read_text(encoding="utf-8"))
        config["pretrained_encoders"]["shared"]["learning_rate_grid"] = [1e-04]
        config["pretrained_encoders"]["shared"]["alignment_note"] = (
            "Checkpoint weights, five-epoch schedule as in A, learning rate 1e-4 (epoch x LR factorial).")
        path = b.CONFIG_DIR / "full" / f"A_lr1e4{suffix}.json"
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        for family in family_filter:
            model = b.MODELS[family][0]
            for locale in b.LOCALES:
                rows.append([f"full|A_lr1e4|{family}|{locale}", path.relative_to(b.ROOT).as_posix(),
                             (b.FULL_DIR / f"{locale}.jsonl").relative_to(b.ROOT).as_posix(),
                             f"results/cluster/full/A_lr1e4/{locale}/{family}", model])
    return rows


def redraw_tasks() -> list[list[str]]:
    data = {loc: b.load(loc) for loc in b.LOCALES}
    by_en = {(r["partition"], r["id"]): r for r in data[b.EN]}
    rows = []
    for locale in b.SOUTH_ASIAN:
        by_loc = {(r["partition"], r["id"]): r for r in data[locale]}
        clean = {key for key, row in by_loc.items() if b.strict_ok(row)}
        original = {(r["partition"], r["id"]) for r in
                    map(json.loads, (b.QUALITY_DIR / locale / "control" / f"{locale}.jsonl").open(encoding="utf-8"))}
        for draw in DRAWS:
            rng = random.Random(f"{b.SEED}-{locale}-draw{draw}")
            control = {key for key in clean if key[0] == "test"}
            for split in ("train", "dev"):
                need = Counter(by_en[key]["intent"] for key in clean if key[0] == split)
                pool: dict[str, list] = defaultdict(list)
                for key, row in by_en.items():
                    if key[0] == split:
                        pool[row["intent"]].append(key)
                for intent, count in sorted(need.items()):
                    control |= set(rng.sample(sorted(pool[intent]), count))
            assert Counter(k[0] for k in control) == Counter(k[0] for k in original), locale
            name = f"control_d{draw}"
            for loc in (b.EN, locale):
                b.write_rows(b.QUALITY_DIR / locale / name / f"{loc}.jsonl",
                             [r for r in data[loc] if (r["partition"], r["id"]) in control])
            train = [k for k in control if k[0] == "train"]
            failing = sum(not b.strict_ok(by_loc[k]) for k in train)
            overlap = len(set(train) & {k for k in original if k[0] == "train"})
            print(f"{locale} d{draw}: train {len(train)}, failing filter {failing / len(train):.1%}, "
                  f"shared with original control {overlap / len(train):.1%}")
            conditions = ("A", "C_plus") if locale in NEAR_CLEAN else ("A_plus", "C_plus")
            for cond in conditions:
                config = b.CONFIG_DIR / f"q_{locale}_control" / f"{cond}_xlmr.json"
                assert config.exists(), config
                model = b.MODELS["xlmr"][{"A": 0, "A_plus": 0, "C_plus": 2}[cond]]
                for loc in (b.EN, locale):
                    scope = f"q_{locale}_controld{draw}"
                    rows.append([f"{scope}|{cond}|xlmr|{loc}", config.relative_to(b.ROOT).as_posix(),
                                 (b.QUALITY_DIR / locale / name / f"{loc}.jsonl").relative_to(b.ROOT).as_posix(),
                                 f"results/cluster/{scope}/{cond}/{loc}/xlmr", model])
    return rows


def insert_after_grid(path: Path, new: list[list[str]]) -> None:
    lines = [l.rstrip("\r\n") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {l.split("\t")[0] for l in lines}
    new = [r for r in new if r[0] not in names]
    first_later = next((i for i, l in enumerate(lines)
                        if l.split("\t")[0].split("|")[2] == "muril"), len(lines))
    out = lines[:first_later] + ["\t".join(r) for r in new] + lines[first_later:]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{path.name}: inserted {len(new)} tasks at line {first_later + 1}, now {len(out)} lines")


def main() -> None:
    new = factorial_tasks() + redraw_tasks()
    print(f"{len(new)} new tasks")
    for name in ("tasks.tsv", "tasks_later.tsv"):
        path = b.ROOT / "cluster" / name
        if path.exists():
            path.with_suffix(".tsv.pre_factorial.bak").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            insert_after_grid(path, new)


if __name__ == "__main__":
    main()
