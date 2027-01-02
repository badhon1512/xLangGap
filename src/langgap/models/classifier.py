"""Shared Hugging Face sequence-classification pipeline for encoder baselines."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from langgap.core.common import (
    atomic_json,
    classification_metrics,
    file_sha256,
    is_better,
    load_protocol_data,
    parameter_counts,
    persistent_trainer_callback,
    prediction_records,
    runtime_environment,
    set_seed,
    utc_now,
    write_jsonl,
)
from langgap.core.catalog import INTENT_NAMES

# Label inventory: the 60 MASSIVE intents.
LABEL_NAMES: tuple[str, ...] = INTENT_NAMES
from langgap.core.data import DEFAULT_DATA_PATH, Example

MODEL_ORDER = (
    "xlm_roberta_base",
    "xlm_roberta_base_random_init_classifier",
    "xlm_roberta_base_controlled_tokenizer_random_classifier",
    "gemma_3_270m_it_classifier",
    "gemma_3_270m_it_random_init_classifier",
    "gemma_3_270m_controlled_tokenizer_random_classifier",
    "qwen3_0_6b_classifier",
    "qwen3_0_6b_random_init_classifier",
    "qwen3_0_6b_controlled_tokenizer_random_classifier",
    "muril_base",
    "muril_base_random_init_classifier",
    "muril_base_controlled_tokenizer_random_classifier",
)


def build_text_preprocessor(
    model_key: str, model_spec: dict[str, Any]
) -> tuple[Callable[[str], str], dict[str, Any]]:
    """Return the text preprocessing and its audit metadata (the four models use the raw text)."""
    preprocessing = model_spec.get("preprocessing", "none")
    if preprocessing != "none":
        raise ValueError(f"Unsupported preprocessing for {model_key}: {preprocessing!r}")
    return (lambda text: text), {"name": "none"}


def _tokenizer_source(
    model_spec: dict[str, Any], locale: str
) -> tuple[str, str | None, bool]:
    """Resolve either the pinned checkpoint tokenizer or a locale-specific tokenizer."""
    tokenizer_paths = model_spec.get("tokenizer_paths")
    if tokenizer_paths is None:
        return (
            str(model_spec["model_id"]),
            model_spec.get("revision"),
            bool(model_spec.get("tokenizer_use_fast", True)),
        )
    if locale not in tokenizer_paths:
        raise ValueError(f"No controlled tokenizer path configured for locale {locale!r}")
    path = Path(tokenizer_paths[locale])
    if not path.exists():
        raise FileNotFoundError(
            f"Controlled tokenizer for {locale} does not exist: {path.resolve()}"
        )
    return str(path), None, bool(model_spec.get("tokenizer_use_fast", False))


def _configure_model_vocabulary(model_config: Any, tokenizer: Any) -> None:
    """Match a random model configuration to the controlled tokenizer."""
    model_config.vocab_size = len(tokenizer)
    model_config.pad_token_id = tokenizer.pad_token_id
    model_config.bos_token_id = tokenizer.bos_token_id
    model_config.eos_token_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is None:
        raise ValueError("The controlled tokenizer must define a padding token")


class EncoderDataset(Dataset):
    def __init__(
        self,
        rows: list[Example],
        tokenizer: Any,
        max_length: int,
        preprocess: Callable[[str], str] | None = None,
        label_names: tuple[str, ...] = LABEL_NAMES,
    ) -> None:
        self.rows = rows
        transform = preprocess or (lambda text: text)
        self.encodings = tokenizer(
            [transform(row.utterance) for row in rows],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        label_to_id = {label: index for index, label in enumerate(label_names)}
        self.labels = [label_to_id[row.intent] for row in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def _metrics_for(label_names: tuple[str, ...]) -> Callable[[Any], dict[str, float]]:
    def compute(evaluation_prediction: Any) -> dict[str, float]:
        predictions = evaluation_prediction.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        predicted_ids = predictions.argmax(axis=-1).tolist()
        labels = evaluation_prediction.label_ids.tolist()
        pseudo_rows = [
            Example(str(index), "", label_names[label], "", "dev", "bn-BD")
            for index, label in enumerate(labels)
        ]
        metrics = classification_metrics(pseudo_rows, [label_names[index] for index in predicted_ids])
        return {
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "accuracy": metrics["accuracy"],
            "weighted_f1": metrics["weighted_f1"],
        }

    return compute


_compute_metrics = _metrics_for(LABEL_NAMES)


def _best_saver(output_dir: Path, tokenizer: Any):
    from transformers import TrainerCallback

    best = {"macro_f1": -1.0, "loss": math.inf}

    class BestSaver(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            values = metrics or {}
            macro_f1 = float(values.get("eval_macro_f1", -1.0))
            loss = float(values.get("eval_loss", math.inf))
            if is_better(macro_f1, loss, best["macro_f1"], best["loss"]):
                best.update({"macro_f1": macro_f1, "loss": loss})
                destination = output_dir / "best_model"
                model.save_pretrained(destination)
                tokenizer.save_pretrained(destination)
                atomic_json(
                    output_dir / "best_checkpoint.json",
                    {
                        "global_step": state.global_step,
                        "epoch": state.epoch,
                        "macro_f1": macro_f1,
                        "eval_loss": loss,
                        "metrics": values,
                        "path": str(destination.resolve()),
                    },
                )
            return control

    return BestSaver()


def _train_encoder_run(
    model_key: str,
    model_spec: dict[str, Any],
    shared: dict[str, Any],
    learning_rate: float,
    seed: int,
    train_rows: list[Example],
    dev_rows: list[Example],
    output_dir: Path,
    label_names: tuple[str, ...] = LABEL_NAMES,
) -> dict[str, Any]:
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocess, preprocessing_metadata = build_text_preprocessor(model_key, model_spec)
    locale = train_rows[0].locale
    tokenizer_source, tokenizer_revision, tokenizer_use_fast = _tokenizer_source(
        model_spec, locale
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=tokenizer_revision,
        use_fast=tokenizer_use_fast,
    )
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    model_config = AutoConfig.from_pretrained(
        model_spec["model_id"],
        revision=model_spec.get("revision"),
        num_labels=len(label_names),
        label2id=label_to_id,
        id2label=id_to_label,
    )
    controlled_vocabulary_size = model_spec.get("controlled_vocabulary_size")
    if isinstance(controlled_vocabulary_size, dict):  # per-locale sizes (vocabulary-size sweep, "max" size)
        controlled_vocabulary_size = controlled_vocabulary_size[locale]
    if controlled_vocabulary_size is not None:
        if len(tokenizer) != int(controlled_vocabulary_size):
            raise ValueError(
                f"Controlled tokenizer for {locale} contains {len(tokenizer)} tokens; "
                f"expected {controlled_vocabulary_size}"
            )
        checkpoint_vocabulary_size = model_config.vocab_size
        _configure_model_vocabulary(model_config, tokenizer)
        if bool(model_spec.get("pad_embeddings_to_checkpoint_vocab", False)):
            # Confounder control: keep the per-language tokenizer (ids < len(tokenizer)) but give the
            # embedding table the checkpoint's original number of rows; the extra rows are never looked up.
            model_config.vocab_size = int(checkpoint_vocabulary_size)
    # Sequence classification pools the last non-padding token. Some decoder configs
    # (e.g. Qwen3) define no pad id, which only matters once batches are padded
    # (per-device batch size > 1). Inherit the tokenizer's pad id in that case; with
    # unpadded single-example batches the pooled position is unchanged.
    if getattr(model_config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model_config.pad_token_id = tokenizer.pad_token_id
    # Always request an explicit dtype: with dtype=None, recent transformers versions load a
    # checkpoint in its stored dtype (bfloat16 for Gemma 3 and Qwen3), so "no mixed precision"
    # would silently train in bfloat16. Without load_in_mixed_precision we keep FP32 weights
    # (FP32 master weights; the trainer's bf16 flag then only adds autocast).
    load_dtype = torch.float32
    if bool(model_spec.get("load_in_mixed_precision", False)) and torch.cuda.is_available():
        load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    weight_initialization = model_spec.get("weight_initialization", "pretrained")
    if weight_initialization == "pretrained":
        model = AutoModelForSequenceClassification.from_pretrained(
            model_spec["model_id"],
            revision=model_spec.get("revision"),
            config=model_config,
            dtype=load_dtype,
        )
    elif weight_initialization == "native_random_from_config":
        # Constructing from the pinned checkpoint config invokes the architecture's
        # native `_init_weights`/`post_init` implementation. Initialize in FP32
        # for numerically clean random draws, then cast to the same training
        # precision used by the matched pretrained model.
        model = AutoModelForSequenceClassification.from_config(model_config)
        model = model.to(dtype=load_dtype)
    else:
        raise ValueError(
            f"Unsupported weight_initialization for {model_key}: "
            f"{weight_initialization!r}"
        )
    parameter_dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    # Decoder checkpoints such as Gemma and Qwen normally cache autoregressive keys. They are
    # unnecessary for discriminative training and conflict with gradient checkpointing.
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if bool(shared.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
    train_dataset = EncoderDataset(
        train_rows, tokenizer, int(shared["max_length"]), preprocess=preprocess,
        label_names=label_names,
    )
    dev_dataset = EncoderDataset(
        dev_rows, tokenizer, int(shared["max_length"]), preprocess=preprocess,
        label_names=label_names,
    )
    batch_size = int(shared["batch_size"])
    accumulation = int(shared["gradient_accumulation_steps"])
    updates_per_epoch = math.ceil(math.ceil(len(train_rows) / batch_size) / accumulation)
    total_updates = updates_per_epoch * int(shared["epochs"])
    eval_steps = max(1, math.ceil(total_updates / int(shared["maximum_evaluations"])))
    warmup_steps = (
        max(1, round(total_updates * float(shared["warmup_ratio"])))
        if float(shared["warmup_ratio"]) > 0
        else 0
    )
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=float(shared["epochs"]),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=accumulation,
        weight_decay=float(shared["weight_decay"]),
        warmup_steps=warmup_steps,
        max_grad_norm=float(shared["max_grad_norm"]),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=max(1, min(25, eval_steps)),
        bf16=bf16,
        fp16=bool(torch.cuda.is_available() and not bf16),
        report_to="none",
        seed=seed,
        data_seed=seed,
        full_determinism=True,
        remove_unused_columns=True,
        optim=str(shared.get("optimizer", "adamw_torch")),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        processing_class=tokenizer,
        compute_metrics=_metrics_for(label_names),
        callbacks=[
            _best_saver(output_dir, tokenizer),
            persistent_trainer_callback(output_dir),
        ],
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - started
    best = json.loads((output_dir / "best_checkpoint.json").read_text(encoding="utf-8"))
    resolved_revision = getattr(model.config, "_commit_hash", None)
    manifest = {
        "status": "complete",
        "model_key": model_key,
        "model_id": model_spec["model_id"],
        "requested_revision": model_spec.get("revision"),
        "resolved_revision": resolved_revision,
        "preprocessing": preprocessing_metadata,
        "training_regime": model_spec.get("training_regime", "full_finetuning"),
        "weight_initialization": weight_initialization,
        "initializer_range": getattr(model.config, "initializer_range", None),
        "tokenizer_initialization": model_spec.get(
            "tokenizer_initialization", "pretrained_from_model_id"
        ),
        "tokenizer_source": tokenizer_source,
        "tokenizer_use_fast": tokenizer_use_fast,
        "tokenizer_length": len(tokenizer),
        "tokenizer_special_token_ids": {
            "pad": tokenizer.pad_token_id,
            "unk": tokenizer.unk_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
        },
        "quantization": model_spec.get("quantization", "none"),
        "adapter": model_spec.get("adapter", "none"),
        "loaded_dtype": str(load_dtype).removeprefix("torch."),
        "parameter_dtype": parameter_dtype,
        "embedding_rows": int(model.get_input_embeddings().weight.shape[0]),
        "tokenizer_entries": len(tokenizer),
        "seed": seed,
        "learning_rate": learning_rate,
        "optimizer": str(shared.get("optimizer", "adamw_torch")),
        "optimizer_note": shared.get("optimizer_note"),
        "weight_decay": float(shared["weight_decay"]),
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": batch_size * accumulation,
        "parameters": parameter_counts(model),
        "updates_per_epoch": updates_per_epoch,
        "total_updates": total_updates,
        "warmup_steps": warmup_steps,
        "evaluation_steps": eval_steps,
        "maximum_evaluations": int(shared["maximum_evaluations"]),
        "best": best,
        "training_seconds": elapsed,
        "training_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "structured_metrics_path": str((output_dir / "training_metrics.jsonl").resolve()),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()
        if torch.cuda.is_available()
        else None,
        "completed_at_utc": utc_now(),
    }
    atomic_json(output_dir / "run_manifest.json", manifest)
    return manifest


def _predict_encoder(
    model_dir: Path,
    rows: list[Example],
    max_length: int,
    batch_size: int,
    model_key: str,
    model_spec: dict[str, Any],
    seed: int,
    output_dir: Path,
    label_names: tuple[str, ...] = LABEL_NAMES,
) -> dict[str, Any]:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, use_fast=bool(model_spec.get("tokenizer_use_fast", True))
    )
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    preprocess, preprocessing_metadata = build_text_preprocessor(model_key, model_spec)
    dataset = EncoderDataset(rows, tokenizer, max_length, preprocess=preprocess, label_names=label_names)
    arguments = TrainingArguments(
        output_dir=str(output_dir / "prediction_tmp"),
        per_device_eval_batch_size=batch_size,
        report_to="none",
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        processing_class=tokenizer,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    output = trainer.predict(dataset)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    logits = output.predictions[0] if isinstance(output.predictions, tuple) else output.predictions
    predictions = [label_names[index] for index in logits.argmax(axis=-1).tolist()]
    metrics = classification_metrics(rows, predictions)
    metrics.update(
        {
            "loss": float(output.metrics.get("test_loss", math.nan)),
            "timing": {
                "total_seconds": elapsed,
                "seconds_per_example": elapsed / len(rows),
                "examples_per_second": len(rows) / elapsed,
            },
            "parameters": parameter_counts(model),
            "preprocessing": preprocessing_metadata,
            "peak_gpu_allocated_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
            ),
        }
    )
    write_jsonl(
        output_dir / "test_predictions.jsonl",
        prediction_records(
            rows,
            predictions,
            model_key,
            elapsed,
            {
                "method": "full_parameter_sequence_classification",
                "model_id": model_spec["model_id"],
                "model_revision": model_spec.get("revision"),
                "seed": seed,
                "checkpoint_identifier": str(model_dir.resolve()),
            },
        ),
    )
    atomic_json(output_dir / "test_metrics.json", metrics)
    shutil.rmtree(output_dir / "prediction_tmp", ignore_errors=True)
    return metrics


def run_encoder_suite(args: argparse.Namespace) -> Path:
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this encoder run but is not available")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    configured_seeds = [int(value) for value in config["protocol"]["seeds"]]
    extra_seeds = [int(value) for value in (args.extra_seeds or [])]
    run_seeds = list(dict.fromkeys([*configured_seeds, *extra_seeds]))
    if not run_seeds or any(seed < 0 for seed in run_seeds):
        raise ValueError("Seeds must be non-negative integers")
    protocol = load_protocol_data(args.data, config)
    locale = protocol.train[0].locale
    supported_models = [
        key
        for key in MODEL_ORDER
        if key in config["pretrained_encoders"]
        and locale in config["pretrained_encoders"][key].get("locales", [locale])
    ]
    default_models = [
        key
        for key in supported_models
        if config["pretrained_encoders"][key].get("run_by_default", True)
    ]
    models = args.models or default_models
    unsupported = [key for key in models if key not in supported_models]
    if unsupported:
        raise ValueError(f"Encoder models not applicable to {locale}: {unsupported}")
    execution_models = args.execute_models or models
    invalid_execution_models = [key for key in execution_models if key not in models]
    if invalid_execution_models:
        raise ValueError(
            "--execute-models must be a subset of the suite's --models: "
            f"{invalid_execution_models}"
        )
    root = args.output_dir
    if args.overwrite and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    suite = {
        "status": "validated" if args.dry_run else "running",
        "created_at_utc": utc_now(),
        "models": models,
        "locale": locale,
        "seeds": run_seeds,
        "dataset_sha256": file_sha256(args.data),
        "config_sha256": file_sha256(args.config),
        "split_manifest": protocol.manifest,
        "environment": runtime_environment(),
    }
    suite_path = root / "suite_manifest.json"
    if suite_path.exists() and not args.overwrite:
        previous = json.loads(suite_path.read_text(encoding="utf-8"))
        identity_keys = ("models", "dataset_sha256", "config_sha256", "split_manifest")
        if any(previous.get(key) != suite.get(key) for key in identity_keys):
            raise RuntimeError("Existing encoder suite has a different immutable run identity")
        suite["created_at_utc"] = previous.get("created_at_utc", utc_now())
    atomic_json(suite_path, suite)
    if args.dry_run:
        return root
    shared = config["pretrained_encoders"]["shared"]
    existing_summaries = (
        json.loads((root / "summary.json").read_text(encoding="utf-8"))
        if (root / "summary.json").exists()
        else []
    )
    summaries_by_model = {
        item["model"]: item for item in existing_summaries if item.get("model") in models
    }
    failures = []
    for model_key in execution_models:
        model_root = root / model_key
        model_root.mkdir(parents=True, exist_ok=True)
        try:
            # A resumed run may contain a failure record from an interrupted attempt.
            # Remove it only when retrying; successful artifacts remain immutable.
            stale_failure = model_root / "failure.json"
            if stale_failure.exists() and not (model_root / "summary.json").exists():
                stale_failure.unlink()
            spec = config["pretrained_encoders"][model_key]
            tuning = []
            tuning_seed = run_seeds[0]
            # Optional reuse of another condition with a smaller LR grid (common-grid extension):
            # shared["reuse_from"] = ["/<new condition>/", "/<old condition>/"] maps this model root to
            # the old one. Finished old tuning runs are linked instead of retrained, and old final
            # seeds are linked only if the old selection picked the same learning rate.
            old_root = None
            if shared.get("reuse_from"):
                new_part, old_part = shared["reuse_from"]
                candidate = Path(model_root.resolve().as_posix().replace(new_part, old_part))
                if candidate != model_root.resolve() and candidate.exists():
                    old_root = candidate
            for learning_rate in shared["learning_rate_grid"]:
                run_dir = model_root / "tuning" / f"lr{float(learning_rate):g}"
                old_run = old_root / "tuning" / run_dir.name if old_root else None
                if (old_run is not None and not run_dir.exists()
                        and (old_run / "run_manifest.json").exists()):
                    run_dir.parent.mkdir(parents=True, exist_ok=True)
                    run_dir.symlink_to(old_run, target_is_directory=True)
                manifest = (
                    json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
                    if (run_dir / "run_manifest.json").exists()
                    else _train_encoder_run(
                        model_key,
                        spec,
                        shared,
                        float(learning_rate),
                        tuning_seed,
                        protocol.train,
                        protocol.dev,
                        run_dir,
                    )
                )
                tuning.append((float(learning_rate), manifest, run_dir))
            selected_lr, selected_manifest, selected_dir = max(
                tuning,
                key=lambda item: (
                    item[1]["best"]["macro_f1"],
                    -item[1]["best"]["eval_loss"],
                ),
            )
            selection = {
                "selected_on": "full_dev",
                "selected_at_utc": utc_now(),
                "learning_rate": selected_lr,
                "metric": "macro_f1",
                "tie_breaker": "lower_eval_loss",
                "best_dev": selected_manifest["best"],
            }
            atomic_json(model_root / "selected_config.json", selection)
            old_same_lr = False
            if old_root is not None and (old_root / "selected_config.json").exists():
                old_lr = float(json.loads((old_root / "selected_config.json").read_text(encoding="utf-8"))["learning_rate"])
                old_same_lr = abs(old_lr - selected_lr) < 1e-12
            final_runs = []
            for seed in run_seeds:
                final_dir = model_root / "final" / f"seed{seed}"
                old_final = old_root / "final" / f"seed{seed}" if old_root else None
                if (old_same_lr and not final_dir.exists()
                        and (old_final / "test_metrics.json").exists()):
                    final_dir.parent.mkdir(parents=True, exist_ok=True)
                    final_dir.symlink_to(old_final, target_is_directory=True)
                if seed == tuning_seed:
                    if not (final_dir / "run_manifest.json").exists():
                        final_dir.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(selected_dir, final_dir, dirs_exist_ok=True)
                elif not (final_dir / "run_manifest.json").exists():
                    _train_encoder_run(
                        model_key,
                        spec,
                        shared,
                        selected_lr,
                        seed,
                        protocol.train,
                        protocol.dev,
                        final_dir,
                    )
                final_runs.append((seed, final_dir))
            atomic_json(
                model_root / "test_authorization.json",
                {
                    "authorized_at_utc": utc_now(),
                    "selected_config_sha256": file_sha256(model_root / "selected_config.json"),
                    "final_seeds": [seed for seed, _ in final_runs],
                },
            )
            per_seed = []
            for seed, final_dir in final_runs:
                metrics_path = final_dir / "test_metrics.json"
                metrics = (
                    json.loads(metrics_path.read_text(encoding="utf-8"))
                    if metrics_path.exists()
                    else _predict_encoder(
                        final_dir / "best_model",
                        protocol.test,
                        int(shared["max_length"]),
                        int(shared["batch_size"]),
                        model_key,
                        spec,
                        seed,
                        final_dir,
                    )
                )
                per_seed.append({"seed": seed, **metrics})
            summary = {
                "model": model_key,
                "selected_learning_rate": selected_lr,
                "seed": per_seed[0]["seed"],
                "test_macro_f1": per_seed[0]["macro_f1"],
                "test_accuracy": per_seed[0]["accuracy"],
                "test_macro_f1_mean": statistics.mean(
                    float(item["macro_f1"]) for item in per_seed
                ),
                "test_macro_f1_std": (
                    statistics.stdev(float(item["macro_f1"]) for item in per_seed)
                    if len(per_seed) > 1
                    else 0.0
                ),
                "test_accuracy_mean": statistics.mean(
                    float(item["accuracy"]) for item in per_seed
                ),
                "test_accuracy_std": (
                    statistics.stdev(float(item["accuracy"]) for item in per_seed)
                    if len(per_seed) > 1
                    else 0.0
                ),
                "per_seed": per_seed,
            }
            atomic_json(model_root / "summary.json", summary)
            summaries_by_model[model_key] = summary
        except Exception as error:
            failure = {
                "model": model_key,
                "failed_at_utc": utc_now(),
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            atomic_json(model_root / "failure.json", failure)
            if not args.continue_on_error:
                raise
    summaries = [
        summaries_by_model[model_key]
        for model_key in models
        if model_key in summaries_by_model
    ]
    atomic_json(root / "summary.json", summaries)
    if failures:
        atomic_json(root / "failures.json", failures)
    elif (root / "failures.json").exists():
        (root / "failures.json").unlink()
    completed_seed_sets = {
        item["model"]: {int(run["seed"]) for run in item.get("per_seed", [])}
        for item in summaries
    }
    all_requested_complete = all(
        model_key in completed_seed_sets
        and set(run_seeds).issubset(completed_seed_sets[model_key])
        for model_key in models
    )
    suite["status"] = (
        "complete_with_failures"
        if failures
        else "complete" if all_requested_complete else "partial"
    )
    suite["completed_at_utc"] = utc_now()
    atomic_json(root / "suite_manifest.json", suite)
    return root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train language-specific/multilingual encoder baselines."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.json"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/manual"))
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER)
    parser.add_argument(
        "--execute-models",
        nargs="+",
        choices=MODEL_ORDER,
        help=(
            "Execute only this subset while retaining --models as the immutable "
            "suite identity. This enables model-by-model scheduling and safe resume."
        ),
    )
    parser.add_argument(
        "--extra-seeds",
        nargs="+",
        type=int,
        help="Additional final-training seeds. Existing completed seeds are reused.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    run_encoder_suite(build_parser().parse_args())


if __name__ == "__main__":
    main()
