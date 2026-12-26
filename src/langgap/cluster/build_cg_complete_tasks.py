#!/usr/bin/env python
"""Complete, consistent experiment matrix: one learning-rate grid {2e-5, 1e-4, 3e-4} for every
extended condition, every model (Gemma, Qwen3, XLM-R, MuRIL), every experiment, and all eight languages.

Part 1, grid fixes: every finished task with a multi-value grid other than the common grid gets a common-grid
twin (<cond>_cg; reuse_from links the finished runs, so only the missing learning rate trains, and seeds 43/44
retrain only when the dev selection changes). Valid runs only: decoders from the FP32 rerun (results/cluster/fp32/),
encoders anywhere (they always trained in float32). Only the four models and the eight MASSIVE locales.

Part 2, encoder follow-ups that so far exist only for the decoders: 30 epochs (B+, C+), learning curve 25%/50%
(A+, B+), translation round trip (B+); NFKC (B+) for Qwen3 and XLM-R, which lacked it.

Output: cluster/tasks_cg_complete.tsv (longest runs first). Run on the cluster from ~/acling:
    langgap cluster build_cg_complete_tasks [--dry]
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = REPO_ROOT
COMMON = [2e-05, 1e-04, 3e-04]
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
MODELS = {"gemma": "gemma_3_270m", "qwen": "qwen3_0_6b", "xlmr": "xlm_roberta_base", "muril": "muril_base"}
ENC_KEYS = {"xlmr": {"A_plus": "xlm_roberta_base", "B_plus": "xlm_roberta_base_random_init_classifier",
                     "C_plus": "xlm_roberta_base_controlled_tokenizer_random_classifier"},
            "muril": {"A_plus": "muril_base", "B_plus": "muril_base_random_init_classifier",
                      "C_plus": "muril_base_controlled_tokenizer_random_classifier"}}
OUT = ROOT / "cluster/tasks_cg_complete.tsv"
NEW_CFG = ROOT / "configs/cluster/fp32/cg_complete"


def family(model: str) -> str | None:
    return next((f for f, p in MODELS.items() if model.startswith(p)), None)


def finished(output: str) -> bool:
    return bool(list((ROOT / output).glob("*/final/seed44/test_metrics.json")))


def grid_fixes(rows, skipped, dry):
    seen, configs = set(), {}
    for path in sorted((ROOT / "cluster").glob("*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 5:
                continue
            task, config, data, output, model = parts
            fam = family(model)
            loc = output.rstrip("/").split("/")[-2]
            if fam is None or loc not in LOCS or "invalid" in output or output in seen:
                continue
            if fam in ("gemma", "qwen") and not output.startswith("results/cluster/fp32/"):
                continue  # pre-FP32 decoder runs are invalid (pure bfloat16)
            seen.add(output)
            if not (ROOT / config).exists() or not finished(output):
                skipped["original missing/unfinished"] += 1
                continue
            c = json.loads((ROOT / config).read_text(encoding="utf-8"))
            grid = sorted(float(x) for x in c["pretrained_encoders"]["shared"]["learning_rate_grid"])
            if len(grid) < 2:
                skipped["single rate"] += 1
                continue
            if grid == COMMON:
                skipped["already common"] += 1
                continue
            out_parts = output.split("/")
            cond = out_parts[-3]
            new_cond = f"{cond}_cg"
            new_output = "/".join(out_parts[:-3] + [new_cond] + out_parts[-2:])
            if finished(new_output):
                skipped["common-grid twin finished"] += 1
                continue
            if config not in configs:
                c["pretrained_encoders"]["shared"]["learning_rate_grid"] = COMMON
                c["pretrained_encoders"]["shared"]["reuse_from"] = [f"/{new_cond}/", f"/{cond}/"]
                target = NEW_CFG / "grid" / (config.replace("configs/cluster/", "").replace("/", "__"))
                if not dry:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(c, indent=1), encoding="utf-8")
                configs[config] = target.relative_to(ROOT).as_posix()
            new_task = "|".join(["cg"] + new_output.split("/")[2:])
            rows.append([new_task, configs[config], data, new_output, model])


def set_key(obj, key, value):
    """Set every occurrence of key in a nested config (used for subset train sizes)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                obj[k] = value
            else:
                set_key(v, key, value)
    elif isinstance(obj, list):
        for v in obj:
            set_key(v, key, value)


LC_TRAIN = {"lc25": 2883, "lc50": 5758}  # train items in data/processed/massive_lc/<frac>


def enc_config(src: str, name: str, dry: bool, epochs: int | None = None,
               train_examples: int | None = None) -> str:
    c = json.loads((ROOT / src).read_text(encoding="utf-8"))
    if train_examples:
        set_key(c, "train_examples", train_examples)
    sh = c["pretrained_encoders"]["shared"]
    sh.pop("reuse_from", None)
    assert sorted(float(x) for x in sh["learning_rate_grid"]) == COMMON, src
    if epochs:
        sh["epochs"], sh["maximum_evaluations"] = epochs, epochs
    target = NEW_CFG / "follow" / name
    if not dry:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(c, indent=1), encoding="utf-8")
    return target.relative_to(ROOT).as_posix()


def followups(rows, skipped, dry):
    base = {("xlmr", "A_plus"): "configs/cluster/fp32/enc/A_plus_cg_xlmr.json",
            ("xlmr", "B_plus"): "configs/cluster/fp32/enc/B_plus_cg_xlmr.json",
            ("xlmr", "C_plus"): "configs/cluster/full/C_plus_cg_xlmr.json",
            ("muril", "A_plus"): "configs/cluster/fp32/enc/A_plus_cg_muril.json",
            ("muril", "B_plus"): "configs/cluster/fp32/enc/B_plus_cg_muril.json",
            ("muril", "C_plus"): "configs/cluster/muril/full/C_plus_cg.json"}
    plan = []  # (scope, cond, fam, config, data_dir)
    for fam in ("xlmr", "muril"):
        for cond in ("B_plus", "C_plus"):
            plan.append(("ep30", cond, fam, enc_config(base[fam, cond], f"ep30_{cond}_{fam}.json", dry, 30),
                         "data/processed/massive8"))
        for frac in ("lc25", "lc50"):
            for cond in ("A_plus", "B_plus"):
                plan.append((frac, cond, fam, enc_config(base[fam, cond], f"{frac}_{cond}_{fam}.json", dry,
                                                     train_examples=LC_TRAIN[frac]),
                             f"data/processed/massive_lc/{frac}"))
        plan.append(("rt", "B_plus", fam, enc_config(base[fam, "B_plus"], f"rt_B_plus_{fam}.json", dry),
                     "data/processed/massive8_rt"))
    plan.append(("conf_nfkc", "B_plus", "xlmr", enc_config(base["xlmr", "B_plus"], "nfkc_B_plus_xlmr.json", dry),
                 "data/processed/massive8_nfkc"))
    plan.append(("conf_nfkc", "B_plus", "qwen", "configs/cluster/fp32/conf/B_plus_nfkc_cg.json",
                 "data/processed/massive8_nfkc"))
    for scope, cond, fam, config, data_dir in plan:
        model = (ENC_KEYS[fam][cond] if fam in ENC_KEYS else "qwen3_0_6b_random_init_classifier")
        for loc in LOCS:
            data = f"{data_dir}/{loc}.jsonl"
            if not (ROOT / data).exists():
                skipped[f"no data {scope}"] += 1
                continue
            out_cond = f"{cond}_cg"
            output = f"results/cluster/fp32/{scope}/{out_cond}/{loc}/{fam}"
            if finished(output):
                skipped["follow-up finished"] += 1
                continue
            rows.append(["|".join(["cg", "fp32", scope, out_cond, fam, loc]), config, data, output, model])


def main(dry: bool) -> None:
    rows, skipped = [], Counter()
    grid_fixes(rows, skipped, dry)
    followups(rows, skipped, dry)
    for r in rows:
        assert (ROOT / r[2]).exists(), r
        cfg = json.loads((ROOT / r[1]).read_text(encoding="utf-8")) if not dry or (ROOT / r[1]).exists() else None
        if cfg is not None:
            assert r[4] in cfg["pretrained_encoders"], (r[0], r[4])
    names = [r[0] for r in rows]
    assert len(names) == len(set(names))

    def rank(r):
        t = r[0]
        return (0 if "|ep30|" in t else 2 if ("|lc25|" in t or "|lc50|" in t or "|q_" in t) else 1, "|qwen|" not in t)
    rows.sort(key=rank)
    by = Counter("|".join(r[0].split("|")[:-1]) for r in rows)
    for k, v in sorted(by.items()):
        print(f"{v:4d}  {k}")
    print(f"{len(rows)} tasks; skipped: {dict(skipped)}")
    if not dry:
        OUT.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
        print("wrote", OUT)


if __name__ == "__main__":
    main("--dry" in sys.argv)
