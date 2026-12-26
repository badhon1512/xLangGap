"""Shared protocol, persistence, metrics, and reproducibility helpers for baselines."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from langgap.core.classical import validate_protocol_splits
from langgap.core.data import Example, load_massive
from langgap.core.metrics import evaluate_predictions


@dataclass(frozen=True)
class ProtocolData:
    train: list[Example]
    dev: list[Example]
    test: list[Example]
    manifest: dict[str, Any]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def runtime_environment() -> dict[str, Any]:
    """Capture paper-relevant software and hardware metadata without external commands."""
    import torch

    package_versions: dict[str, str | None] = {}
    for package in (
        "accelerate",
        "datasets",
        "joblib",
        "numpy",
        "scikit-learn",
        "sentencepiece",
        "torch",
        "transformers",
    ):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None
    gpu = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu = {
            "count": torch.cuda.device_count(),
            "name": torch.cuda.get_device_name(0),
            "total_memory_bytes": properties.total_memory,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        }
    memory_bytes = None
    try:
        import psutil

        memory_bytes = int(psutil.virtual_memory().total)
    except ImportError:
        pass
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "system_memory_bytes": memory_bytes,
        "packages": package_versions,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": gpu,
    }


def persistent_trainer_callback(output_dir: Path):
    """Persist Trainer logs incrementally so interrupted runs retain their evidence."""
    import torch
    from transformers import TrainerCallback

    metrics_path = output_dir / "training_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    started = time.perf_counter()

    class PersistentMetricsCallback(TrainerCallback):
        def _write(self, event: str, state: Any, values: dict[str, Any] | None = None) -> None:
            append_jsonl(
                metrics_path,
                {
                    "event": event,
                    "timestamp_utc": utc_now(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "global_step": state.global_step,
                    "max_steps": state.max_steps,
                    "epoch": state.epoch,
                    "metrics": values or {},
                    "gpu_allocated_bytes": (
                        torch.cuda.memory_allocated() if torch.cuda.is_available() else None
                    ),
                    "gpu_reserved_bytes": (
                        torch.cuda.memory_reserved() if torch.cuda.is_available() else None
                    ),
                    "gpu_peak_allocated_bytes": (
                        torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
                    ),
                },
            )

        def on_train_begin(self, args, state, control, **kwargs):
            self._write("train_begin", state)

        def on_log(self, args, state, control, logs=None, **kwargs):
            self._write("log", state, logs)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            self._write("evaluation", state, metrics)

        def on_train_end(self, args, state, control, **kwargs):
            self._write("train_end", state)

    return PersistentMetricsCallback()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows_sha256(rows: list[Example]) -> str:
    payload = json.dumps(
        [asdict(row) for row in rows], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_protocol_data(data_path: Path, baseline_config: dict[str, Any]) -> ProtocolData:
    if baseline_config["protocol"].get("seeds") != [42]:
        raise ValueError("The frozen research protocol requires exactly one seed: [42]")
    rows = load_massive(data_path)
    train, dev, test, manifest = validate_protocol_splits(rows, baseline_config["protocol"])
    locale = train[0].locale
    configured_locales = baseline_config["protocol"].get("locales", [locale])
    if locale not in configured_locales:
        raise ValueError(f"Locale {locale!r} is not enabled by the baseline protocol")
    manifest["locale"] = locale
    manifest["row_hashes"] = {
        "train": rows_sha256(train),
        "dev": rows_sha256(dev),
        "test": rows_sha256(test),
    }
    return ProtocolData(train, dev, test, manifest)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluation_epochs(epochs: int, maximum_evaluations: int) -> list[int]:
    if epochs < 1 or maximum_evaluations < 1:
        raise ValueError("epochs and maximum_evaluations must be positive")
    count = min(epochs, maximum_evaluations)
    return sorted({math.ceil(index * epochs / count) for index in range(1, count + 1)})


def is_better(
    macro_f1: float,
    loss: float,
    best_macro_f1: float,
    best_loss: float,
) -> bool:
    return macro_f1 > best_macro_f1 or (
        math.isclose(macro_f1, best_macro_f1, abs_tol=1e-12) and loss < best_loss
    )


def classification_metrics(rows: list[Example], predictions: list[str]) -> dict[str, Any]:
    gold = [row.intent for row in rows]
    metrics = evaluate_predictions(gold, predictions, ["native_classifier"] * len(rows))
    pairs: Counter[tuple[str, str]] = Counter()
    confusion: dict[str, Counter[str]] = {}
    for actual, predicted in zip(gold, predictions):
        confusion.setdefault(actual, Counter())[predicted] += 1
        if actual != predicted:
            pairs[(actual, predicted)] += 1
    metrics["confusion_matrix"] = {
        label: dict(sorted(counts.items())) for label, counts in sorted(confusion.items())
    }
    metrics["top_confusions"] = [
        {"gold_label": gold_label, "predicted_label": predicted, "count": count}
        for (gold_label, predicted), count in pairs.most_common(20)
    ]
    return metrics


def prediction_records(
    rows: list[Example],
    predictions: list[str],
    model_name: str,
    elapsed_seconds: float,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    per_example = elapsed_seconds / len(rows)
    shared = metadata or {}
    return [
        {
            "id": row.id,
            "split": row.split,
            "locale": row.locale,
            "domain": row.domain,
            "utterance": row.utterance,
            "gold_label": row.intent,
            "predicted_label": prediction,
            "correct": prediction == row.intent,
            "model": model_name,
            "inference_seconds_per_example_aggregate": per_example,
            **shared,
        }
        for row, prediction in zip(rows, predictions)
    ]


def parameter_counts(model: Any) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }


def timed_call(function, *args, **kwargs) -> tuple[Any, float]:
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def device_name(requested: str = "auto") -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return requested
