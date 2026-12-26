#!/usr/bin/env python
"""Add MuRIL (google/muril-base-cased), a BERT-base encoder pretrained mainly on Indian languages,
under the same design as XLM-R: conditions A, A+, B, B+, C, C+ on the full splits and on the clean and
control versions of each target language (Urdu and Kannada clean/control: A and C+ only).

MuRIL entries are copies of the XLM-R entries with the model ID and revision replaced; like XLM-R,
MuRIL keeps float32 weights with bfloat16 autocast. Configs go to configs/cluster/muril/<scope>/, so the
configs of the running grid are not modified. Tasks are appended to cluster/tasks.tsv in the
priority order of the main grid.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402

MURIL_ID, MURIL_REVISION = "google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"
KEYS = ("muril_base", "muril_base_random_init_classifier", "muril_base_controlled_tokenizer_random_classifier")
XLMR_KEYS = b.MODELS["xlmr"]
SLOT = {"A": 0, "A_plus": 0, "B": 1, "B_plus": 1, "C": 2, "C_plus": 2}
SIZES = {"full": {"train": 11514, "dev": 2033, "test": 2974}}


def scope_sizes(scope: str) -> dict[str, int]:
    if scope == "full":
        return SIZES["full"]
    _, loc, kind = scope.split("_", 2)
    counts = {"train": 0, "dev": 0, "test": 0}
    with (b.QUALITY_DIR / loc / kind / f"{loc}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            counts[{"train": "train", "dev": "dev", "test": "test"}[json.loads(line)["partition"]]] += 1
    return counts


def main() -> None:
    b.LOCALES = [b.EN, *b.SOUTH_ASIAN]
    configs = b.condition_configs()
    tasks = []
    scopes = ["full"] + [f"q_{loc}_{kind}" for loc in b.SOUTH_ASIAN for kind in ("clean", "control")]
    for scope in scopes:
        size = scope_sizes(scope)
        for cond, base in configs.items():
            config = copy.deepcopy(base)
            protocol = config["protocol"]
            protocol["train_examples"], protocol["selection_examples"], protocol["test_examples"] = (
                size["train"], size["dev"], size["test"])
            protocol["locales"] = list(b.LOCALES)
            protocol["dataset"] = f"MASSIVE 1.1; scope {scope}"
            entry = copy.deepcopy(config["pretrained_encoders"][XLMR_KEYS[SLOT[cond]]])
            entry["model_id"], entry["revision"] = MURIL_ID, MURIL_REVISION
            entry["load_in_mixed_precision"] = False
            if entry.get("tokenizer_initialization", "").startswith("pretrained_from_pinned"):
                entry["tokenizer_initialization"] = "pretrained_from_pinned_muril_checkpoint"
            key = KEYS[SLOT[cond]]
            config["pretrained_encoders"] = {"shared": config["pretrained_encoders"]["shared"], key: entry}
            path = b.CONFIG_DIR / "muril" / scope / f"{cond}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            if scope == "full":
                locs = [b.EN, *b.SOUTH_ASIAN]
                pairs = [(l, b.FULL_DIR / f"{l}.jsonl") for l in locs]
            else:
                _, loc, kind = scope.split("_", 2)
                pairs = [(l, b.QUALITY_DIR / loc / kind / f"{l}.jsonl") for l in (b.EN, loc)]
            for locale, data in pairs:
                tasks.append({"task": f"{scope}|{cond}|muril|{locale}",
                              "config": path.relative_to(b.ROOT).as_posix(),
                              "data": data.relative_to(b.ROOT).as_posix(),
                              "output": f"results/cluster/{scope}/{cond}/{locale}/muril",
                              "model": key, "extended": int(cond.endswith("_plus")), "train_examples": size["train"]})
    near_clean = ("q_ur-PK_clean", "q_ur-PK_control", "q_kn-IN_clean", "q_kn-IN_control")
    tasks = [t for t in tasks if not (t["task"].split("|")[0] in near_clean
                                      and t["task"].split("|")[1] in ("A_plus", "B_plus", "B", "C"))]

    def tier(t: dict) -> int:
        scope, condition = t["task"].split("|")[:2]
        if scope == "full":
            return 4 if condition in ("B", "C") else 1
        return {"A": 2, "C_plus": 2, "A_plus": 3, "B_plus": 3}.get(condition, 4)
    tasks.sort(key=lambda t: (tier(t), -t["extended"], -t["train_examples"], t["task"]))
    existing = b.TASK_FILE.read_text(encoding="utf-8").splitlines()
    names = {line.split("\t")[0] for line in existing}
    new = [t for t in tasks if t["task"] not in names]
    with b.TASK_FILE.open("a", encoding="utf-8") as handle:
        for t in new:
            handle.write("\t".join([t["task"], t["config"], t["data"], t["output"], t["model"]]) + "\n")
    print(f"{len(new)} MuRIL tasks appended; {len(existing) + len(new)} tasks in {b.TASK_FILE.name}")


if __name__ == "__main__":
    main()
