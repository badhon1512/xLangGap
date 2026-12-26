#!/usr/bin/env python
"""Test-ID subsets per South Asian locale from the three judges' scores:
strict (intent in {1,2}, grammar >= 3, spelling == 2 from all judges; the clean test set) and
intent_ok (only intent in {1,2} from all judges). Output: results/cluster/stats/test_subsets.json"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

ROOT = REPO_ROOT
RAW = ROOT / "data/raw/massive_full/1.1/data"
SOUTH_ASIAN = ["ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]


def judge_ok(j: dict) -> bool:
    return int(j["intent_score"]) in (1, 2) and int(j["grammar_score"]) >= 3 and int(j["spelling_score"]) == 2


def majority(row: dict) -> bool:
    """At most one of the three judges fails the per-judge strict criterion."""
    js = row.get("judgments") or []
    return len(js) >= 3 and sum(not judge_ok(j) for j in js) <= 1


def judged(row: dict, strict: bool) -> bool:
    js = row.get("judgments") or []
    return len(js) >= 3 and all(
        int(j["intent_score"]) in (1, 2) and (not strict or (int(j["grammar_score"]) >= 3 and int(j["spelling_score"]) == 2))
        for j in js)


out = {}
for loc in SOUTH_ASIAN:
    rows = [json.loads(l) for l in (RAW / f"{loc}.jsonl").open(encoding="utf-8")]
    test = [r for r in rows if r["partition"] == "test"]
    out[loc] = {"n_test": len(test),
                "strict": sorted(str(r["id"]) for r in test if judged(r, True)),
                "intent_ok": sorted(str(r["id"]) for r in test if judged(r, False)),
                "majority_ok": sorted(str(r["id"]) for r in test if majority(r))}
    print(loc, len(test), len(out[loc]["strict"]), len(out[loc]["intent_ok"]), len(out[loc]["majority_ok"]))
target = ROOT / "results/cluster/stats/test_subsets.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(out), encoding="utf-8")
