"""Leakage-safe sequential classical baselines for multilingual MASSIVE intent detection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
import traceback
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Self

from .data import DEFAULT_DATA_PATH, Example, get_split, load_massive
from .metrics import evaluate_predictions

MODEL_ORDER = ("majority", "char_tfidf_logreg", "word_char_tfidf_svm")


def normalize_nfkc(text: str) -> str:
    """Apply the configured Unicode normalization without case folding."""
    return unicodedata.normalize("NFKC", text)


def whitespace_tokenize(text: str) -> list[str]:
    """Tokenize normalized Bengali text without Latin-centric word-boundary rules."""
    return text.split()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _split_manifest(rows: list[Example]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row.id)
    return {
        "examples": len(rows),
        "observed_intents": len({row.intent for row in rows}),
        "id_sha256": _sha256_text("\n".join(row.id for row in ordered)),
        "record_sha256": _sha256_text(
            "\n".join(
                _canonical_json(
                    {
                        "id": row.id,
                        "utterance": row.utterance,
                        "intent": row.intent,
                        "domain": row.domain,
                        "split": row.split,
                        "locale": row.locale,
                    }
                )
                for row in ordered
            )
        ),
    }


def validate_protocol_splits(
    rows: list[Example], protocol: dict[str, Any]
) -> tuple[list[Example], list[Example], list[Example], dict[str, Any]]:
    """Resolve and validate the immutable train/dev/test protocol."""
    train_name = str(protocol["train_split"])
    dev_name = str(protocol["selection_split"])
    test_name = str(protocol["final_split"])
    if len({train_name, dev_name, test_name}) != 3:
        raise ValueError("train, selection, and final split names must be distinct")

    train_rows = get_split(rows, train_name)
    dev_rows = get_split(rows, dev_name)
    test_rows = get_split(rows, test_name)
    expected = {
        train_name: protocol.get("train_examples"),
        dev_name: protocol.get("selection_examples"),
        test_name: protocol.get("test_examples"),
    }
    actual = {train_name: len(train_rows), dev_name: len(dev_rows), test_name: len(test_rows)}
    for split, expected_count in expected.items():
        if expected_count is not None and actual[split] != int(expected_count):
            raise ValueError(
                f"Split {split!r} has {actual[split]} examples; expected {expected_count}"
            )

    ids = {
        train_name: {row.id for row in train_rows},
        dev_name: {row.id for row in dev_rows},
        test_name: {row.id for row in test_rows},
    }
    for left, right in ((train_name, dev_name), (train_name, test_name), (dev_name, test_name)):
        overlap = ids[left] & ids[right]
        if overlap:
            raise ValueError(f"Found {len(overlap)} overlapping IDs between {left} and {right}")

    train_labels = {row.intent for row in train_rows}
    unseen = ({row.intent for row in dev_rows} | {row.intent for row in test_rows}) - train_labels
    if unseen:
        raise ValueError(f"Evaluation labels absent from training: {sorted(unseen)}")

    manifest = {
        "split_names": {"train": train_name, "selection": dev_name, "final": test_name},
        "splits": {
            "train": _split_manifest(train_rows),
            "dev": _split_manifest(dev_rows),
            "test": _split_manifest(test_rows),
        },
        "training_intents": sorted(train_labels),
        "training_intent_count": len(train_labels),
    }
    return train_rows, dev_rows, test_rows, manifest


class PeakMemoryMonitor:
    """Sample process RSS while a fitting or inference stage runs."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import psutil

            self._process = psutil.Process(os.getpid())
        except ImportError:
            self._process = None

    def _sample(self) -> None:
        assert self._process is not None
        while not self._stop.is_set():
            rss = int(self._process.memory_info().rss)
            self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> Self:
        if self._process is not None:
            self._sample_once()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample_once(self) -> None:
        if self._process is not None:
            rss = int(self._process.memory_info().rss)
            self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)

    def __exit__(self, *args: object) -> None:
        self._sample_once()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _vectorizer_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    normalization = config.get("unicode_normalization")
    if normalization != "NFKC":
        raise ValueError(f"Unsupported Unicode normalization: {normalization!r}")
    kwargs = {
        "analyzer": config["analyzer"],
        "ngram_range": tuple(config["ngram_range"]),
        "min_df": int(config["min_df"]),
        "max_features": int(config["max_features"]),
        "sublinear_tf": bool(config["sublinear_tf"]),
        "lowercase": bool(config["lowercase"]),
        "preprocessor": normalize_nfkc,
        "dtype": np.float32,
    }
    if config["analyzer"] == "word":
        kwargs["tokenizer"] = whitespace_tokenize
        kwargs["token_pattern"] = None
    return kwargs


def _build_vectorizer(model_name: str, config: dict[str, Any]) -> Any:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion
    except ImportError as error:
        raise RuntimeError(
            "Classical baselines require the optional dependencies: pip install -e .[baselines]"
        ) from error

    if model_name == "char_tfidf_logreg":
        return TfidfVectorizer(**_vectorizer_kwargs(config["vectorizer"]))
    if model_name == "word_char_tfidf_svm":
        return FeatureUnion(
            [
                ("word", TfidfVectorizer(**_vectorizer_kwargs(config["word_vectorizer"]))),
                (
                    "character",
                    TfidfVectorizer(**_vectorizer_kwargs(config["character_vectorizer"])),
                ),
            ]
        )
    raise ValueError(f"No vectorizer registered for {model_name!r}")


def _build_classifier(model_name: str, classifier_config: dict[str, Any], c_value: float) -> Any:
    if model_name == "char_tfidf_logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            C=c_value,
            max_iter=int(classifier_config["max_iter"]),
            solver=str(classifier_config["solver"]),
            class_weight=classifier_config.get("class_weight"),
            random_state=42,
        )
    if model_name == "word_char_tfidf_svm":
        from sklearn.svm import LinearSVC

        return LinearSVC(
            C=c_value,
            class_weight=classifier_config.get("class_weight"),
            dual="auto",
            random_state=42,
        )
    raise ValueError(f"No classifier registered for {model_name!r}")


def _evaluation_loss(classifier: Any, features: Any, gold: list[str]) -> float:
    from sklearn.metrics import hinge_loss, log_loss

    if hasattr(classifier, "predict_proba"):
        return float(log_loss(gold, classifier.predict_proba(features), labels=classifier.classes_))
    return float(hinge_loss(gold, classifier.decision_function(features), labels=classifier.classes_))


def _is_better_trial(candidate: dict[str, Any], best: dict[str, Any] | None) -> bool:
    if best is None:
        return True
    candidate_f1 = float(candidate["metrics"]["macro_f1"])
    best_f1 = float(best["metrics"]["macro_f1"])
    if candidate_f1 != best_f1:
        return candidate_f1 > best_f1
    candidate_loss = float(candidate["selection_loss"])
    best_loss = float(best["selection_loss"])
    if candidate_loss != best_loss:
        return candidate_loss < best_loss
    return float(candidate["C"]) < float(best["C"])


def _parameter_count(classifier: Any) -> int:
    coefficients = int(getattr(classifier, "coef_", []).size)
    intercepts = int(getattr(classifier, "intercept_", []).size)
    return coefficients + intercepts


def _metrics_with_analysis(rows: list[Example], predicted: list[str]) -> dict[str, Any]:
    gold = [row.intent for row in rows]
    metrics = evaluate_predictions(gold, predicted, ["native_classifier"] * len(rows))
    confusion: dict[str, Counter[str]] = {}
    pairs: Counter[tuple[str, str]] = Counter()
    for actual, output in zip(gold, predicted):
        confusion.setdefault(actual, Counter())[output] += 1
        if actual != output:
            pairs[(actual, output)] += 1
    metrics["confusion_matrix"] = {
        label: dict(sorted(counts.items())) for label, counts in sorted(confusion.items())
    }
    metrics["top_confusions"] = [
        {"gold_label": actual, "predicted_label": output, "count": count}
        for (actual, output), count in pairs.most_common(20)
    ]
    return metrics


def _prediction_records(
    rows: list[Example], predicted: list[str], model_name: str, elapsed_seconds: float
) -> list[dict[str, Any]]:
    mean_seconds = elapsed_seconds / len(rows)
    return [
        {
            "id": row.id,
            "split": row.split,
            "locale": row.locale,
            "domain": row.domain,
            "utterance": row.utterance,
            "gold_label": row.intent,
            "predicted_label": output,
            "correct": row.intent == output,
            "model": model_name,
            "inference_seconds_per_example_aggregate": mean_seconds,
        }
        for row, output in zip(rows, predicted)
    ]


def _predict_timed(classifier: Any, features: Any) -> tuple[list[str], dict[str, Any]]:
    with PeakMemoryMonitor() as memory:
        started = time.perf_counter()
        predicted = [str(value) for value in classifier.predict(features)]
        elapsed = time.perf_counter() - started
    return predicted, {
        "total_seconds": elapsed,
        "seconds_per_example": elapsed / len(predicted),
        "examples_per_second": len(predicted) / elapsed if elapsed else None,
        "peak_process_rss_bytes": memory.peak_rss_bytes,
    }


def _fit_majority(
    train_rows: list[Example], dev_rows: list[Example], model_dir: Path
) -> tuple[dict[str, Any], str]:
    counts = Counter(row.intent for row in train_rows)
    majority_label, support = min(counts.items(), key=lambda item: (-item[1], item[0]))
    selected = {
        "model": "majority",
        "selected_on": "dev",
        "selection_metric": "macro_f1",
        "majority_label": majority_label,
        "training_support": support,
        "parameter_count": 0,
    }
    dev_predictions = [majority_label] * len(dev_rows)
    dev_metrics = _metrics_with_analysis(dev_rows, dev_predictions)
    _atomic_json(model_dir / "selected_config.json", selected)
    _atomic_json(model_dir / "dev_metrics.json", dev_metrics)
    _write_jsonl(
        model_dir / "dev_predictions.jsonl",
        _prediction_records(dev_rows, dev_predictions, "majority", 0.0),
    )
    return dev_metrics, majority_label


def _run_majority(
    train_rows: list[Example], dev_rows: list[Example], test_rows: list[Example], model_dir: Path
) -> dict[str, Any]:
    dev_metrics, majority_label = _fit_majority(train_rows, dev_rows, model_dir)
    _atomic_json(
        model_dir / "status.json",
        {"state": "selected", "test_accessed": False, "updated_at_utc": _utc_now()},
    )
    _atomic_json(
        model_dir / "status.json",
        {"state": "testing", "test_accessed": True, "updated_at_utc": _utc_now()},
    )
    started = time.perf_counter()
    test_predictions = [majority_label] * len(test_rows)
    elapsed = time.perf_counter() - started
    test_metrics = _metrics_with_analysis(test_rows, test_predictions)
    test_metrics["timing"] = {
        "total_seconds": elapsed,
        "seconds_per_example": elapsed / len(test_rows),
        "examples_per_second": len(test_rows) / elapsed if elapsed else None,
    }
    _write_jsonl(
        model_dir / "test_predictions.jsonl",
        _prediction_records(test_rows, test_predictions, "majority", elapsed),
    )
    _atomic_json(model_dir / "test_metrics.json", test_metrics)
    _atomic_json(
        model_dir / "status.json",
        {"state": "test_complete", "test_accessed": True, "updated_at_utc": _utc_now()},
    )
    return {"model": "majority", "dev": dev_metrics, "test": test_metrics}


def _run_linear_model(
    model_name: str,
    config: dict[str, Any],
    train_rows: list[Example],
    dev_rows: list[Example],
    test_rows: list[Example],
    model_dir: Path,
) -> dict[str, Any]:
    import joblib

    train_text = [row.utterance for row in train_rows]
    train_gold = [row.intent for row in train_rows]
    dev_text = [row.utterance for row in dev_rows]
    dev_gold = [row.intent for row in dev_rows]

    _atomic_json(
        model_dir / "status.json",
        {"state": "selecting", "test_accessed": False, "updated_at_utc": _utc_now()},
    )
    vectorizer = _build_vectorizer(model_name, config)
    with PeakMemoryMonitor() as memory:
        vectorizer_started = time.perf_counter()
        train_features = vectorizer.fit_transform(train_text)
        dev_features = vectorizer.transform(dev_text)
        vectorizer_seconds = time.perf_counter() - vectorizer_started

    classifier_config = config["classifier"]
    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_classifier: Any = None
    best_predictions: list[str] = []
    for c_value in classifier_config["c_grid"]:
        classifier = _build_classifier(model_name, classifier_config, float(c_value))
        with PeakMemoryMonitor() as fit_memory:
            fit_started = time.perf_counter()
            classifier.fit(train_features, train_gold)
            fit_seconds = time.perf_counter() - fit_started
        dev_predictions, prediction_timing = _predict_timed(classifier, dev_features)
        metrics = _metrics_with_analysis(dev_rows, dev_predictions)
        trial = {
            "C": float(c_value),
            "metrics": metrics,
            "selection_loss": _evaluation_loss(classifier, dev_features, dev_gold),
            "fit_seconds": fit_seconds,
            "dev_prediction_timing": prediction_timing,
            "peak_process_rss_bytes": fit_memory.peak_rss_bytes,
        }
        trials.append(trial)
        if _is_better_trial(trial, best_trial):
            best_trial = trial
            best_classifier = classifier
            best_predictions = dev_predictions

    assert best_trial is not None and best_classifier is not None
    feature_count = int(train_features.shape[1])
    selected = {
        "model": model_name,
        "selected_on": "dev",
        "selection_examples": len(dev_rows),
        "selection_metric": "macro_f1",
        "selection_tie_breaker": "lower_eval_loss_then_lower_C",
        "selected_C": best_trial["C"],
        "selection_loss": best_trial["selection_loss"],
        "feature_count": feature_count,
        "parameter_count": _parameter_count(best_classifier),
        "vectorizer_fit_transform_seconds": vectorizer_seconds,
        "vectorizer_peak_process_rss_bytes": memory.peak_rss_bytes,
    }
    artifact_path = model_dir / "model.joblib"
    joblib.dump(
        {"model_name": model_name, "vectorizer": vectorizer, "classifier": best_classifier},
        artifact_path,
    )
    selected["artifact_bytes"] = artifact_path.stat().st_size
    _atomic_json(model_dir / "dev_trials.json", trials)
    _atomic_json(model_dir / "selected_config.json", selected)
    _atomic_json(model_dir / "dev_metrics.json", best_trial["metrics"])
    _write_jsonl(
        model_dir / "dev_predictions.jsonl",
        _prediction_records(dev_rows, best_predictions, model_name, best_trial["dev_prediction_timing"]["total_seconds"]),
    )

    # The selected configuration and fitted artifact are persisted before test is loaded/transformed.
    _atomic_json(
        model_dir / "status.json",
        {"state": "selected", "test_accessed": False, "updated_at_utc": _utc_now()},
    )
    _atomic_json(
        model_dir / "status.json",
        {"state": "testing", "test_accessed": True, "updated_at_utc": _utc_now()},
    )
    test_text = [row.utterance for row in test_rows]
    with PeakMemoryMonitor() as transform_memory:
        transform_started = time.perf_counter()
        test_features = vectorizer.transform(test_text)
        transform_seconds = time.perf_counter() - transform_started
    test_predictions, test_timing = _predict_timed(best_classifier, test_features)
    test_metrics = _metrics_with_analysis(test_rows, test_predictions)
    test_metrics["timing"] = test_timing
    test_metrics["feature_transform_seconds"] = transform_seconds
    test_metrics["feature_transform_peak_process_rss_bytes"] = transform_memory.peak_rss_bytes
    test_metrics["parameter_count"] = selected["parameter_count"]
    test_metrics["feature_count"] = feature_count
    test_metrics["artifact_bytes"] = selected["artifact_bytes"]
    _write_jsonl(
        model_dir / "test_predictions.jsonl",
        _prediction_records(test_rows, test_predictions, model_name, test_timing["total_seconds"]),
    )
    _atomic_json(model_dir / "test_metrics.json", test_metrics)
    _atomic_json(
        model_dir / "status.json",
        {"state": "test_complete", "test_accessed": True, "updated_at_utc": _utc_now()},
    )
    return {"model": model_name, "dev": best_trial["metrics"], "test": test_metrics}


def _load_completed_result(model_name: str, model_dir: Path) -> dict[str, Any] | None:
    status_path = model_dir / "status.json"
    dev_path = model_dir / "dev_metrics.json"
    test_path = model_dir / "test_metrics.json"
    if not (status_path.exists() and dev_path.exists() and test_path.exists()):
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("state") != "test_complete":
        return None
    return {
        "model": model_name,
        "dev": json.loads(dev_path.read_text(encoding="utf-8")),
        "test": json.loads(test_path.read_text(encoding="utf-8")),
    }


def _write_summary(output_dir: Path, results: list[dict[str, Any]]) -> None:
    summary = []
    for result in results:
        test = result["test"]
        dev = result["dev"]
        summary.append(
            {
                "model": result["model"],
                "dev_macro_f1": dev["macro_f1"],
                "dev_balanced_accuracy": dev["balanced_accuracy"],
                "dev_accuracy": dev["accuracy"],
                "test_macro_f1": test["macro_f1"],
                "test_balanced_accuracy": test["balanced_accuracy"],
                "test_accuracy": test["accuracy"],
                "test_weighted_f1": test["weighted_f1"],
                "parameter_count": test.get("parameter_count", 0),
                "test_examples_per_second": test.get("timing", {}).get("examples_per_second"),
            }
        )
    _atomic_json(output_dir / "summary.json", summary)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def run_suite(
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    requested_models: list[str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = load_massive(data_path)
    train_rows, dev_rows, test_rows, split_manifest = validate_protocol_splits(
        rows, config["protocol"]
    )
    enabled = [
        name
        for name in MODEL_ORDER
        if config["classical"].get(name, {}).get("enabled", False)
    ]
    selected_models = requested_models or enabled
    unknown = set(selected_models) - set(MODEL_ORDER)
    if unknown:
        raise ValueError(f"Unknown classical models: {sorted(unknown)}")
    disabled = set(selected_models) - set(enabled)
    if disabled:
        raise ValueError(f"Requested models are disabled in the configuration: {sorted(disabled)}")

    run_identity = {
        "created_at_utc": _utc_now(),
        "dataset": config["protocol"]["dataset"],
        "dataset_path": str(data_path.resolve()),
        "dataset_sha256": _sha256_file(data_path),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256_file(config_path),
        "models": selected_models,
        "protocol": config["protocol"],
        "split_manifest": split_manifest,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scikit_learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
            "psutil": _package_version("psutil"),
        },
    }
    if dry_run:
        print(json.dumps(run_identity, ensure_ascii=False, indent=2))
        return []

    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    identity_path = output_dir / "run_manifest.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text(encoding="utf-8"))
        immutable_keys = ("dataset_sha256", "config_sha256", "models", "split_manifest")
        if any(previous.get(key) != run_identity.get(key) for key in immutable_keys):
            raise RuntimeError(
                "Existing run was created with a different dataset/configuration/model list. "
                "Use another output directory or pass --overwrite."
            )
    else:
        _atomic_json(identity_path, run_identity)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for model_name in selected_models:
        model_dir = output_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        completed = _load_completed_result(model_name, model_dir)
        if completed is not None:
            print(f"[skip] {model_name}: completed")
            results.append(completed)
            continue
        print(f"[run] {model_name}")
        try:
            if model_name == "majority":
                result = _run_majority(train_rows, dev_rows, test_rows, model_dir)
            else:
                result = _run_linear_model(
                    model_name,
                    config["classical"][model_name],
                    train_rows,
                    dev_rows,
                    test_rows,
                    model_dir,
                )
        except Exception as error:  # noqa: BLE001 - preserve later models after any fit failure
            previous_status_path = model_dir / "status.json"
            previous_status = (
                json.loads(previous_status_path.read_text(encoding="utf-8"))
                if previous_status_path.exists()
                else {}
            )
            failure = {
                "model": model_name,
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
                "failed_at_utc": _utc_now(),
            }
            failures.append(failure)
            _atomic_json(model_dir / "failure.json", failure)
            _atomic_json(
                model_dir / "status.json",
                {
                    "state": "failed",
                    "test_accessed": bool(previous_status.get("test_accessed", False)),
                    "failed_during_state": str(previous_status.get("state", "unknown")),
                    "updated_at_utc": _utc_now(),
                },
            )
            print(f"[failed] {model_name}: {type(error).__name__}: {error}")
            continue
        results.append(result)
        _write_summary(output_dir, results)
    if failures:
        _atomic_json(output_dir / "failures.json", failures)
        raise RuntimeError(
            f"{len(failures)} classical model(s) failed; completed results were preserved"
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, select, and test classical MASSIVE baselines sequentially."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.json"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/manual_classical"))
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate exact split counts/disjointness and print the run manifest without fitting.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_suite(
        config_path=args.config,
        data_path=args.data,
        output_dir=args.output_dir,
        requested_models=args.models,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
