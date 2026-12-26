#!/usr/bin/env python
"""Build data, configs, and the task list for the full cluster experiment grid.

Languages: en-US plus the seven South Asian MASSIVE locales.
Conditions (one config each):
  A   checkpoint weights, 5 epochs, LR 2e-5
  A+  checkpoint weights, 15 epochs, LR from {2e-5, 1e-4} on dev
  (all conditions: per-device batch 16, no gradient accumulation; effective batch 16)
  B   random weights, released tokenizer, 5 epochs, LR 2e-5
  B+  random weights, released tokenizer, 15 epochs, LR from {1e-4, 3e-4}
  C   random weights, controlled 4k tokenizer, 5 epochs, LR 2e-5
  C+  random weights, controlled 4k tokenizer, 15 epochs, LR from {1e-4, 3e-4}
Model families: Gemma 3 270M, Qwen3 0.6B (decoders), XLM-R base (encoder).
Data scopes:
  full                 official MASSIVE splits, all eight locales
  q_<loc>_clean        IDs whose <loc> localization passes the strict judge filter in every split,
                       paired with English on the same IDs
  q_<loc>_control      train/dev: random IDs (judge scores ignored) with the clean subset's per-intent
                       counts; test: the clean test IDs. Paired with English on the same IDs.
Every task runs seed 42 (with LR selection where applicable) and seeds 43 and 44.
Outputs: data/processed/massive8, data/processed/massive_quality, configs/cluster, cluster/tasks.tsv
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import copy
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = REPO_ROOT
RAW = ROOT / "data/raw/massive_full/1.1/data"
EN = "en-US"
SOUTH_ASIAN = ["ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]
LOCALES = [EN, *SOUTH_ASIAN]
SEED = 20261218
EXTRA_SEEDS = [43, 44]

FULL_DIR = ROOT / "data/processed/massive8"
QUALITY_DIR = ROOT / "data/processed/massive_quality"
CONFIG_DIR = ROOT / "configs/cluster"
TASK_FILE = ROOT / "cluster/tasks.tsv"
TOKENIZER_ROOT = "artifacts/controlled_tokenizers"

MODELS = {  # family -> (pretrained key, random-init key, controlled-tokenizer key)
    "gemma": ("gemma_3_270m_it_classifier", "gemma_3_270m_it_random_init_classifier",
              "gemma_3_270m_controlled_tokenizer_random_classifier"),
    "qwen": ("qwen3_0_6b_classifier", "qwen3_0_6b_random_init_classifier",
             "qwen3_0_6b_controlled_tokenizer_random_classifier"),
    "xlmr": ("xlm_roberta_base", "xlm_roberta_base_random_init_classifier",
             "xlm_roberta_base_controlled_tokenizer_random_classifier"),
}
XLMR_ID, XLMR_REVISION = "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"


def strict_ok(row: dict) -> bool:
    judgments = row.get("judgments") or []
    return len(judgments) >= 3 and all(
        int(j["intent_score"]) in (1, 2) and int(j["grammar_score"]) >= 3 and int(j["spelling_score"]) == 2
        for j in judgments
    )


def load(locale: str) -> list[dict]:
    with (RAW / f"{locale}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_data(rows: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    for locale in LOCALES:
        shutil.copyfile(RAW / f"{locale}.jsonl", FULL_DIR / f"{locale}.jsonl")
    sizes = {"full": dict(Counter(r["partition"] for r in rows[EN]))}
    by_en = {(r["partition"], r["id"]): r for r in rows[EN]}
    for locale in SOUTH_ASIAN:
        by_loc = {(r["partition"], r["id"]): r for r in rows[locale]}
        assert by_loc.keys() == by_en.keys(), locale
        clean = {key for key, row in by_loc.items() if strict_ok(row)}
        rng = random.Random(f"{SEED}-{locale}")
        control = {key for key in clean if key[0] == "test"}
        for split in ("train", "dev"):
            need = Counter(by_en[key]["intent"] for key in clean if key[0] == split)
            pool: dict[str, list] = defaultdict(list)
            for key, row in by_en.items():
                if key[0] == split:
                    pool[row["intent"]].append(key)
            for intent, count in sorted(need.items()):
                control |= set(rng.sample(sorted(pool[intent]), count))
        for name, keep in (("clean", clean), ("control", control)):
            for loc in (EN, locale):
                write_rows(QUALITY_DIR / locale / name / f"{loc}.jsonl",
                           [r for r in rows[loc] if (r["partition"], r["id"]) in keep])
            sizes[f"q_{locale}_{name}"] = dict(Counter(key[0] for key in keep))
        failing = sum(not strict_ok(by_loc[key]) for key in control if key[0] == "train")
        print(f"{locale}: clean {sizes[f'q_{locale}_clean']}  control train items failing filter: {failing}")
        assert sizes[f"q_{locale}_clean"] == sizes[f"q_{locale}_control"]
    return sizes


def model_entries() -> dict[str, dict]:
    """Collect the frozen Gemma/Qwen entries and derive matching XLM-R entries."""
    sources = {
        "gemma_pretraining_ablation_multilingual": ("gemma_3_270m_it_classifier", "gemma_3_270m_it_random_init_classifier"),
        "qwen_pretraining_ablation_multilingual": ("qwen3_0_6b_classifier", "qwen3_0_6b_random_init_classifier"),
        "controlled_tokenizer_extended_sweep": ("gemma_3_270m_controlled_tokenizer_random_classifier",
                                                "qwen3_0_6b_controlled_tokenizer_random_classifier"),
    }
    entries: dict[str, dict] = {}
    for config_name, keys in sources.items():
        config = json.loads((ROOT / f"configs/{config_name}.json").read_text(encoding="utf-8"))
        for key in keys:
            entries[key] = copy.deepcopy(config["pretrained_encoders"][key])
    for gemma_key, xlmr_key, tokenizer_init in (
        ("gemma_3_270m_it_classifier", "xlm_roberta_base", "pretrained_from_pinned_xlmr_checkpoint"),
        ("gemma_3_270m_it_random_init_classifier", "xlm_roberta_base_random_init_classifier",
         "pretrained_from_pinned_xlmr_checkpoint"),
        ("gemma_3_270m_controlled_tokenizer_random_classifier",
         "xlm_roberta_base_controlled_tokenizer_random_classifier", None),
    ):
        entry = copy.deepcopy(entries[gemma_key])
        entry["model_id"], entry["revision"] = XLMR_ID, XLMR_REVISION
        if tokenizer_init:
            entry["tokenizer_initialization"] = tokenizer_init
        entries[xlmr_key] = entry
    paths = {loc: f"{TOKENIZER_ROOT}/{loc}" for loc in LOCALES}
    for key, entry in entries.items():
        entry["locales"] = list(LOCALES)
        entry["enabled"] = entry["run_by_default"] = True
        if "tokenizer_paths" in entry:
            entry["tokenizer_paths"] = dict(paths)
    return entries


def condition_configs() -> dict[str, dict]:
    base5 = json.loads((ROOT / "configs/gemma_pretraining_ablation_multilingual.json").read_text(encoding="utf-8"))
    base15 = json.loads((ROOT / "configs/controlled_tokenizer_extended_sweep.json").read_text(encoding="utf-8"))
    entries = model_entries()
    tokenizer_block = copy.deepcopy(base15["controlled_tokenizer"])
    tokenizer_block["paths"] = {loc: f"{TOKENIZER_ROOT}/{loc}" for loc in LOCALES}
    tokenizer_block["reuse_policy"] = ("One fixed independently trained tokenizer per language, trained on that "
                                       "language's full official training split, is reused across model families, "
                                       "seeds, and data subsets.")
    plan = {  # condition -> (shared template, LR grid, model slot, note)
        "A": (base5, [2e-05], 0, "Checkpoint weights, five-epoch schedule."),
        "A_plus": (base15, [2e-05, 1e-04], 0, "Checkpoint weights, extended schedule; LR selected on dev with seed 42."),
        "B": (base5, [2e-05], 1, "Random weights, released tokenizer, five-epoch schedule."),
        "B_plus": (base15, [1e-04, 3e-04], 1, "Random weights, released tokenizer, extended schedule."),
        "C": (base5, [2e-05], 2, "Random weights, controlled 4k tokenizer, five-epoch schedule."),
        "C_plus": (base15, [1e-04, 3e-04], 2, "Random weights, controlled 4k tokenizer, extended schedule."),
    }
    configs = {}
    for condition, (template, grid, slot, note) in plan.items():
        shared = copy.deepcopy(template["pretrained_encoders"]["shared"])
        shared["learning_rate_grid"] = grid
        # All conditions use per-device batch 16 without accumulation (effective batch 16).
        shared["batch_size"], shared["gradient_accumulation_steps"], shared["effective_batch_size"] = 16, 1, 16
        shared["alignment_note"] = (note + " Identical data, architecture, precision, selection rule, and test policy "
                                    "across languages; seeds 43 and 44 reuse the LR selected with seed 42.")
        config = {"protocol": copy.deepcopy(base15["protocol"]), "pretrained_encoders": {"shared": shared}}
        if slot == 2:
            config["controlled_tokenizer"] = copy.deepcopy(tokenizer_block)
        for family_keys in MODELS.values():
            config["pretrained_encoders"][family_keys[slot]] = copy.deepcopy(entries[family_keys[slot]])
        configs[condition] = config
    return configs


def main() -> None:
    rows = {loc: load(loc) for loc in LOCALES}
    sizes = build_data(rows)
    configs = condition_configs()
    tasks = []
    scopes = ["full"] + [f"q_{loc}_{kind}" for loc in SOUTH_ASIAN for kind in ("clean", "control")]
    for scope in scopes:
        size = sizes[scope]
        for condition, config in configs.items():
            config = copy.deepcopy(config)
            protocol = config["protocol"]
            protocol["train_examples"], protocol["selection_examples"], protocol["test_examples"] = (
                size["train"], size["dev"], size["test"])
            protocol["locales"] = list(LOCALES)
            protocol["dataset"] = f"MASSIVE 1.1; scope {scope}"
            path = CONFIG_DIR / scope / f"{condition}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            # XLM-R gets its own config: FP32 master weights with bf16 autocast; loading the encoder
            # directly in bf16 stalls training at LR 2e-5. Gemma/Qwen keep bf16 weights here.
            xlmr_config = copy.deepcopy(config)
            xlmr_key = MODELS["xlmr"][{"A": 0, "A_plus": 0, "B": 1, "B_plus": 1, "C": 2, "C_plus": 2}[condition]]
            xlmr_config["pretrained_encoders"] = {
                "shared": xlmr_config["pretrained_encoders"]["shared"],
                xlmr_key: {**xlmr_config["pretrained_encoders"][xlmr_key], "load_in_mixed_precision": False},
            }
            xlmr_path = CONFIG_DIR / scope / f"{condition}_xlmr.json"
            xlmr_path.write_text(json.dumps(xlmr_config, ensure_ascii=False, indent=2), encoding="utf-8")
            if scope == "full":
                pairs = [(loc, FULL_DIR / f"{loc}.jsonl") for loc in LOCALES]
            else:
                _, loc, kind = scope.split("_", 2)
                pairs = [(l, QUALITY_DIR / loc / kind / f"{l}.jsonl") for l in (EN, loc)]
            for family, keys in MODELS.items():
                model = keys[{"A": 0, "A_plus": 0, "B": 1, "B_plus": 1, "C": 2, "C_plus": 2}[condition]]
                for locale, data in pairs:
                    tasks.append({
                        "task": f"{scope}|{condition}|{family}|{locale}",
                        "config": (xlmr_path if family == "xlmr" else path).relative_to(ROOT).as_posix(),
                        "data": data.relative_to(ROOT).as_posix(),
                        "output": f"results/cluster/{scope}/{condition}/{locale}/{family}",
                        "model": model,
                        "extended": int(condition.endswith("_plus")),
                        "train_examples": size["train"],
                    })
    # Priority tiers (most important first); within a tier, longest tasks first.
    #   1  full data: A, A+, B+, C+                  (main model-side results, 8 languages)
    #   2  clean vs control: A and C+                 (data-quality effect with and without pretraining)
    #   3  clean vs control: A+ and B+
    #   4  five-epoch random-weight conditions B and C (full data, then clean vs control)
    def tier(t: dict) -> int:
        scope, condition = t["task"].split("|")[:2]
        if scope == "full":
            return 4 if condition in ("B", "C") else 1
        return {"A": 2, "C_plus": 2, "A_plus": 3, "B_plus": 3}.get(condition, 4)
    # Urdu and Kannada clean/control sets are ~95% identical (only 4.5-6.3% of control
    # training items differ), so only A and C+ are run there as near-clean anchors.
    near_clean = ("q_ur-PK_clean", "q_ur-PK_control", "q_kn-IN_clean", "q_kn-IN_control")
    tasks = [t for t in tasks if not (t["task"].split("|")[0] in near_clean
                                      and t["task"].split("|")[1] in ("A_plus", "B_plus", "B", "C"))]
    family_rank = {"qwen": 0, "gemma": 1, "xlmr": 2}
    tasks.sort(key=lambda t: (tier(t), -t["extended"], -t["train_examples"],
                              family_rank[t["task"].split("|")[2]], t["task"]))
    for t in tasks:
        t["tier"] = tier(t)
    TASK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TASK_FILE.open("w", encoding="utf-8") as handle:
        for t in tasks:
            handle.write("\t".join([t["task"], t["config"], t["data"], t["output"], t["model"]]) + "\n")
    print(f"{len(tasks)} tasks written to {TASK_FILE.relative_to(ROOT)}")
    print("tasks per tier:", dict(sorted(Counter(t["tier"] for t in tasks).items())))


if __name__ == "__main__":
    main()
