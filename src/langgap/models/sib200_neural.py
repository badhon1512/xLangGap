#!/usr/bin/env python
"""Second benchmark, neural models: the four models on SIB-200 topic classification, conditions A and B, same folds as TF-IDF.

Trains Gemma-3-270M, Qwen3-0.6B, XLM-R and MuRIL on English and the seven South Asian languages of SIB-200 with the
five cross-validation folds of `langgap classical tfidf_sib200` (imported from there, cv_rows/cv_folds: 70% fit,
10% dev for checkpoint and learning-rate selection, 20% scored; the same sentence IDs in every language), in
  A  released checkpoint, released tokenizer   (configs/cluster/full/A.json, A_xlmr.json, muril/full/A.json)
  B  random weights, released tokenizer        (configs/cluster/full/B.json, B_xlmr.json, muril/full/B.json)
with the training code of langgap.models.classifier and the hyperparameters of those configs (5 epochs, LR grid
[2e-5], batch 16, max length 256, seed 42, best of at most 10 dev evaluations by Macro-F1, ties by lower dev loss).
Decoder weights are loaded in float32 (FP32 master weights, bfloat16 autocast on a GPU that supports it), as in
the FP32 rerun of the paper (build_fp32_tasks); the encoders already train that way. Labels: the seven topics.

Output, one directory per (model, condition, language, seed, fold), resumable (a fold with fold_result.json is
skipped; an unfinished one is cleared and retrained):
  results/cluster/sib200_neural/<cond>/<lang>/<family>/seed<seed>/fold<k>/
      test_predictions.jsonl  per-item predictions on the scored 20% of the fold
      test_metrics.json, tuning/lr*/run_manifest.json (training log, selected step)
      fold_result.json        effective config, git commit, seed, fold IDs, data and config hashes, environment
  .../seed<seed>/cv_predictions.jsonl   all 1,004 sentences once (id, gold_label, predicted_label, fold), the format
                                        of results/cluster/tfidf/sib200_cv/, written when all five folds are done
  .../seed<seed>/cv_summary.json
Model weights are deleted after each fold's predictions are written (--keep-models keeps them).

    langgap models sib200_neural fetch                 # download the 8 languages (pinned revision) and build splits
    langgap models sib200_neural run --require-cuda --continue-on-error
    langgap models sib200_neural run --families muril --langs eng_Latn --folds 0 --smoke 32   # tiny check
    langgap models sib200_neural status
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from langgap.classical import run_tfidf_grid as g
from langgap.classical import tfidf_sib200 as t
from langgap.paths import REPO_ROOT

ROOT = REPO_ROOT
DATASET = "Davlan/sib200"
DATASET_REVISION = "38977a667f6fc264d5c26ec57a01e16db040b358"  # data/README.md
EN = "eng_Latn"
SOUTH_ASIAN = ["urd_Arab", "kan_Knda", "mal_Mlym", "ben_Beng", "tel_Telu", "hin_Deva", "tam_Taml"]  # = sib200_gaps
LANGS = [EN, *SOUTH_ASIAN]
CONDITIONS = ("A", "B")
# family -> condition -> (config, model key); smallest first, Qwen3 last (largest; see run script on 8 GB GPUs)
FAMILIES: dict[str, dict[str, tuple[str, str]]] = {
    "muril": {"A": ("configs/cluster/muril/full/A.json", "muril_base"),
              "B": ("configs/cluster/muril/full/B.json", "muril_base_random_init_classifier")},
    "xlmr": {"A": ("configs/cluster/full/A_xlmr.json", "xlm_roberta_base"),
             "B": ("configs/cluster/full/B_xlmr.json", "xlm_roberta_base_random_init_classifier")},
    "gemma": {"A": ("configs/cluster/full/A.json", "gemma_3_270m_it_classifier"),
              "B": ("configs/cluster/full/B.json", "gemma_3_270m_it_random_init_classifier")},
    "qwen": {"A": ("configs/cluster/full/A.json", "qwen3_0_6b_classifier"),
             "B": ("configs/cluster/full/B.json", "qwen3_0_6b_random_init_classifier")},
}
OUT = ROOT / "results/cluster/sib200_neural"
SMOKE_OUT = ROOT / "results/cluster/sib200_neural_smoke"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status), "dirty_files": status.splitlines() if status else []}


def fetch(_: argparse.Namespace) -> None:
    """Download the eight languages at the pinned revision into data/raw/sib200 and build data/processed/sib200."""
    from huggingface_hub import hf_hub_download

    for lang in LANGS:
        target = ROOT / t.RAW / lang
        target.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            path = hf_hub_download(DATASET, f"data/{lang}/{split}.tsv", repo_type="dataset", revision=DATASET_REVISION)
            shutil.copyfile(path, target / f"{split}.tsv")
        t.build(lang)
        print(f"{lang}: {sum(1 for _ in (ROOT / t.PROCESSED / f'{lang}.jsonl').open(encoding='utf-8'))} sentences")


def load_language(lang: str):
    """Rows in fold order, as Examples, and the topic inventory."""
    from langgap.core.data import Example

    rows = t.cv_rows(lang)
    examples = [Example(str(r["id"]), r["utt"], r["intent"], "sib200", "", lang) for r in rows]
    return examples, np.array([r["intent"] for r in rows])


def condition_config(family: str, cond: str, smoke: int | None) -> tuple[str, dict, dict, dict]:
    config_path, key = FAMILIES[family][cond]
    config = json.loads((ROOT / config_path).read_text(encoding="utf-8"))
    shared = copy.deepcopy(config["pretrained_encoders"]["shared"])
    spec = copy.deepcopy(config["pretrained_encoders"][key])
    spec["load_in_mixed_precision"] = False  # FP32 master weights (build_fp32_tasks); no-op for the encoders
    shared.pop("reuse_from", None)
    if smoke:
        shared["epochs"] = 1
        shared["maximum_evaluations"] = 2
    source = {"path": config_path, "sha256": _sha256(ROOT / config_path), "model_key": key,
              "changes": ["num_labels: 7 SIB-200 topics", "load_in_mixed_precision: false"]
              + (["SMOKE: epochs 1, maximum_evaluations 2"] if smoke else [])}
    return key, spec, shared, source


def run_fold(family: str, cond: str, lang: str, seed: int, fold: int, args: argparse.Namespace) -> dict:
    import torch

    from langgap.core.common import atomic_json, runtime_environment
    from langgap.models import classifier as clf

    root = SMOKE_OUT if args.smoke else OUT
    seed_dir = root / cond / lang / family / f"seed{seed}"
    fold_dir = seed_dir / f"fold{fold}"
    if (fold_dir / "fold_result.json").exists():
        return json.loads((fold_dir / "fold_result.json").read_text(encoding="utf-8"))
    if fold_dir.exists():  # interrupted attempt: start the fold again
        shutil.rmtree(fold_dir)
    fold_dir.mkdir(parents=True)
    rows, y = load_language(lang)
    topics = tuple(sorted(set(y.tolist())))
    assert len(topics) == 7, topics
    fit, dev, test = next((f, d, s) for k, f, d, s in t.cv_folds(y) if k == fold)
    if args.smoke:
        fit, dev, test = fit[: args.smoke], dev[: max(8, args.smoke // 2)], test[: max(8, args.smoke // 2)]
    split = lambda idx, name: [r.__class__(r.id, r.utterance, r.intent, r.domain, name, r.locale) for r in
                               (rows[i] for i in idx)]
    fit_rows, dev_rows, test_rows = split(fit, "train"), split(dev, "dev"), split(test, "test")
    key, spec, shared, source = condition_config(family, cond, args.smoke)
    started = time.perf_counter()
    tuning = []
    for lr in shared["learning_rate_grid"]:
        run_dir = fold_dir / "tuning" / f"lr{float(lr):g}"
        manifest = clf._train_encoder_run(key, spec, shared, float(lr), seed, fit_rows, dev_rows, run_dir,
                                          label_names=topics)
        tuning.append((float(lr), manifest, run_dir))
    # same rule as run_encoder_suite: dev Macro-F1, ties by lower dev loss
    lr, manifest, run_dir = max(tuning, key=lambda x: (x[1]["best"]["macro_f1"], -x[1]["best"]["eval_loss"]))
    metrics = clf._predict_encoder(run_dir / "best_model", test_rows, int(shared["max_length"]),
                                   int(shared["batch_size"]), key, spec, seed, fold_dir, label_names=topics)
    if not args.keep_models:
        for _, _, d in tuning:
            shutil.rmtree(d / "best_model", ignore_errors=True)
    for _, _, d in tuning:
        shutil.rmtree(d / "checkpoints", ignore_errors=True)
    data_path = ROOT / t.PROCESSED / f"{lang}.jsonl"
    result = {
        "status": "complete", "smoke_test": bool(args.smoke),
        "note": "SMOKE TEST ON A TINY SUBSET; NOT A RESULT" if args.smoke else None,
        "family": family, "condition": cond, "model_key": key, "language": lang, "seed": seed, "fold": fold,
        "selected_learning_rate": lr, "best_dev": manifest["best"], "test_macro_f1": 100 * metrics["macro_f1"],
        "test_items": len(test_rows), "wall_seconds": time.perf_counter() - started,
        "training_seconds": manifest["training_seconds"], "total_updates": manifest["total_updates"],
        "evaluation_steps": manifest["evaluation_steps"], "peak_gpu_allocated_bytes": manifest["peak_gpu_allocated_bytes"],
        "device": "cuda" if torch.cuda.is_available() else ("cpu" if args.cpu or not torch.backends.mps.is_available()
                                                             else "mps"),
        "labels": list(topics), "config_source": source, "effective_model_spec": spec, "effective_shared": shared,
        "folds": {"source": "langgap.classical.tfidf_sib200.cv_folds", "cv_folds": t.CV_FOLDS, "cv_seed": t.CV_SEED,
                  "fit_ids": [rows[i].id for i in fit], "dev_ids": [rows[i].id for i in dev],
                  "test_ids": [rows[i].id for i in test]},
        "data": {"dataset": DATASET, "revision": DATASET_REVISION, "license": "CC BY-SA 4.0",
                 "processed_path": data_path.relative_to(ROOT).as_posix(), "processed_sha256": _sha256(data_path)},
        "preprocessing": "none (raw text, as the MASSIVE runs; TF-IDF applies NFKC)",
        "git": git_state(), "command": sys.argv, "environment": runtime_environment(),
    }
    atomic_json(fold_dir / "fold_result.json", result)
    return result


def merge(seed_dir: Path) -> bool:
    """Write cv_predictions.jsonl when all five folds are done."""
    from langgap.core.common import atomic_json

    results = [seed_dir / f"fold{k}" / "fold_result.json" for k in range(t.CV_FOLDS)]
    if not all(p.exists() for p in results):
        return False
    items = []
    for k in range(t.CV_FOLDS):
        for line in (seed_dir / f"fold{k}" / "test_predictions.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            items.append({"id": r["id"], "gold_label": r["gold_label"], "predicted_label": r["predicted_label"],
                          "fold": k})
    items.sort(key=lambda r: int(r["id"]))
    assert len({r["id"] for r in items}) == len(items), "a sentence was scored twice"
    with (seed_dir / "cv_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for r in items:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in results]
    atomic_json(seed_dir / "cv_summary.json", {
        "items": len(items), "smoke_test": any(f["smoke_test"] for f in folds),
        "cv_macro_f1": 100 * g.macro_f1([r["gold_label"] for r in items], [r["predicted_label"] for r in items]),
        "fold_test_macro_f1": [f["test_macro_f1"] for f in folds],
        "selected_learning_rate": [f["selected_learning_rate"] for f in folds],
        "git_commits": sorted({str(f["git"]["commit"]) for f in folds})})
    return True


def jobs(args: argparse.Namespace):
    for family in args.families:
        for cond in args.conditions:
            for lang in args.langs:
                for seed in args.seeds:
                    for fold in args.folds:
                        yield family, cond, lang, seed, fold


def run(args: argparse.Namespace) -> None:
    import torch

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but not available")
    if args.cpu:  # Mac smoke tests: MPS has no deterministic embedding backward, and the trainer uses full_determinism
        os.environ["ACCELERATE_USE_CPU"] = "true"  # read by TrainingArguments and accelerate
        import transformers.trainer  # noqa: F401  (import first; then hide MPS from device placement)
        torch.backends.mps.is_available = lambda: False
    missing = [lang for lang in args.langs if not (ROOT / t.PROCESSED / f"{lang}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"no processed SIB-200 data for {missing}; run `langgap models sib200_neural fetch`")
    todo = list(jobs(args))
    if git_state()["dirty"] and not args.smoke:
        print("WARNING: uncommitted changes; the recorded git commit does not fully describe this code", flush=True)
    failures = 0
    for n, (family, cond, lang, seed, fold) in enumerate(todo, 1):
        label = f"[{n}/{len(todo)}] {family} {cond} {lang} seed{seed} fold{fold}"
        try:
            fold_dir = (SMOKE_OUT if args.smoke else OUT) / cond / lang / family / f"seed{seed}" / f"fold{fold}"
            earlier = (fold_dir / "fold_result.json").exists()
            r = run_fold(family, cond, lang, seed, fold, args)
            print(f"{label}: test Macro-F1 {r['test_macro_f1']:.1f}, "
                  + ("done earlier" if earlier else f"{r['wall_seconds']:.0f}s"), flush=True)
        except Exception as error:
            failures += 1
            root = SMOKE_OUT if args.smoke else OUT
            target = root / cond / lang / family / f"seed{seed}" / f"fold{fold}" / "failure.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"type": type(error).__name__, "message": str(error),
                                          "traceback": traceback.format_exc()}, indent=1), encoding="utf-8")
            print(f"{label}: FAILED {type(error).__name__}: {error}", flush=True)
            if "out of memory" in str(error).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not args.continue_on_error:
                raise
        merge((SMOKE_OUT if args.smoke else OUT) / cond / lang / family / f"seed{seed}")
    print(f"{len(todo) - failures} of {len(todo)} folds done, {failures} failed")


def status(args: argparse.Namespace) -> None:
    root = SMOKE_OUT if args.smoke else OUT
    done = failed = 0
    todo = list(jobs(args))
    for family, cond, lang, seed, fold in todo:
        d = root / cond / lang / family / f"seed{seed}" / f"fold{fold}"
        done += (d / "fold_result.json").exists()
        failed += (d / "failure.json").exists() and not (d / "fold_result.json").exists()
    print(f"{done} of {len(todo)} folds done, {failed} with a failure record, under {root.relative_to(ROOT)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["fetch", "run", "status"])
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--langs", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(t.CV_FOLDS), default=list(range(t.CV_FOLDS)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="protocol seed 42; more seeds are optional")
    parser.add_argument("--smoke", type=int, metavar="N",
                        help="tiny subset (N fit, N/2 dev, N/2 scored items), 1 epoch, separate output folder")
    parser.add_argument("--keep-models", action="store_true", help="keep best_model weights (about 1 GB per fold)")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="hide Apple MPS (smoke tests on a Mac)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    {"fetch": fetch, "run": run, "status": status}[args.action](args)


if __name__ == "__main__":
    main()
