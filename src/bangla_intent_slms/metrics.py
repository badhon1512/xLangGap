from __future__ import annotations

import random
import statistics
from collections import Counter
from typing import Any

INVALID_LABEL = "__INVALID__"

def evaluate_predictions(
    gold: list[str], predicted: list[str | None], parse_statuses: list[str]
) -> dict[str, Any]:
    if not gold or len(gold) != len(predicted) or len(gold) != len(parse_statuses):
        raise ValueError("gold, predicted, and parse_statuses must be non-empty and equal length")

    labels = sorted(set(gold))
    per_intent = {}
    precisions = []
    recalls = []
    f1_scores = []
    supports = []
    for label in labels:
        true_positive = sum(g == label and p == label for g, p in zip(gold, predicted))
        false_positive = sum(g != label and p == label for g, p in zip(gold, predicted))
        false_negative = sum(g == label and p != label for g, p in zip(gold, predicted))
        support = sum(g == label for g in gold)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        supports.append(support)
        per_intent[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    total_support = sum(supports)
    weighted = lambda values: sum(
        value * support for value, support in zip(values, supports)
    ) / total_support
    invalid_count = sum(label is None for label in predicted)
    correct = sum(g == p for g, p in zip(gold, predicted))
    return {
        "examples": len(gold),
        "observed_gold_labels": len(labels),
        "accuracy": correct / len(gold),
        "balanced_accuracy": statistics.fmean(recalls),
        "macro_precision": statistics.fmean(precisions),
        "macro_recall": statistics.fmean(recalls),
        "macro_f1": statistics.fmean(f1_scores),
        "weighted_precision": weighted(precisions),
        "weighted_recall": weighted(recalls),
        "weighted_f1": weighted(f1_scores),
        "invalid_count": invalid_count,
        "invalid_rate": float(invalid_count / len(gold)),
        "parse_status_distribution": dict(sorted(Counter(parse_statuses).items())),
        "per_intent": per_intent,
        "macro_f1_std_across_intents": statistics.pstdev(f1_scores),
    }


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(probability * (len(ordered) - 1))))
    return ordered[index]


def _bootstrap_confidence_intervals(
    gold: list[str], predicted: list[str | None], seed: int, samples: int = 1000
) -> dict[str, Any]:
    rng = random.Random(seed)
    accuracy_values = []
    macro_f1_values = []
    size = len(gold)
    for _ in range(samples):
        indices = [rng.randrange(size) for _ in range(size)]
        sampled_gold = [gold[index] for index in indices]
        sampled_predicted = [predicted[index] for index in indices]
        labels = set(sampled_gold)
        gold_counts = Counter(sampled_gold)
        predicted_counts = Counter(sampled_predicted)
        true_positive_counts = Counter(
            actual for actual, output in zip(sampled_gold, sampled_predicted) if actual == output
        )
        accuracy_values.append(
            sum(actual == predicted_label for actual, predicted_label in zip(sampled_gold, sampled_predicted))
            / size
        )
        label_f1 = []
        for label in labels:
            true_positive = true_positive_counts[label]
            false_positive = predicted_counts[label] - true_positive
            false_negative = gold_counts[label] - true_positive
            denominator = 2 * true_positive + false_positive + false_negative
            label_f1.append(2 * true_positive / denominator if denominator else 0.0)
        macro_f1_values.append(statistics.fmean(label_f1))
    return {
        "method": "paired nonparametric bootstrap",
        "confidence_level": 0.95,
        "samples": samples,
        "seed": seed,
        "accuracy": {
            "lower": _percentile(accuracy_values, 0.025),
            "upper": _percentile(accuracy_values, 0.975),
        },
        "macro_f1": {
            "lower": _percentile(macro_f1_values, 0.025),
            "upper": _percentile(macro_f1_values, 0.975),
        },
    }


def _numeric_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def enrich_metrics(metrics: dict[str, Any], records: list[dict[str, Any]], seed: int) -> None:
    """Add analysis artifacts that can be consumed directly by paper tables and plots."""
    gold = [record["gold_label"] for record in records]
    predicted = [record.get("predicted_label") for record in records]
    confusion: dict[str, dict[str, int]] = {}
    pairs: Counter[tuple[str, str]] = Counter()
    for actual, predicted_label in zip(gold, predicted):
        output = predicted_label or INVALID_LABEL
        confusion.setdefault(actual, {})[output] = confusion.setdefault(actual, {}).get(output, 0) + 1
        if actual != output:
            pairs[(actual, output)] += 1
    metrics["confusion_matrix"] = {
        actual: dict(sorted(counts.items())) for actual, counts in sorted(confusion.items())
    }
    metrics["top_confusions"] = [
        {"gold_label": actual, "predicted_label": output, "count": count}
        for (actual, output), count in pairs.most_common(20)
    ]
    metrics["bootstrap_95_ci"] = _bootstrap_confidence_intervals(gold, predicted, seed)

    domains: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        domains.setdefault(record["domain"], []).append(record)
    metrics["per_domain"] = {}
    for domain, group in sorted(domains.items()):
        group_metrics = evaluate_predictions(
            [record["gold_label"] for record in group],
            [record.get("predicted_label") for record in group],
            [record["parse_status"] for record in group],
        )
        metrics["per_domain"][domain] = {
            key: group_metrics[key]
            for key in ("examples", "accuracy", "balanced_accuracy", "macro_f1", "invalid_rate")
        }

    supports = Counter(gold)
    median_support = statistics.median(supports.values())
    frequency_groups = {
        "minority": {label for label, support in supports.items() if support < median_support},
        "majority": {label for label, support in supports.items() if support >= median_support},
    }
    metrics["by_label_frequency"] = {}
    for name, labels in frequency_groups.items():
        indices = [index for index, label in enumerate(gold) if label in labels]
        if indices:
            metrics["by_label_frequency"][name] = {
                "labels": len(labels),
                "examples": len(indices),
                "accuracy": sum(gold[index] == predicted[index] for index in indices) / len(indices),
            }

    length_groups = {"short_1_3": [], "medium_4_6": [], "long_7_plus": []}
    for index, record in enumerate(records):
        length = int(record["input_features"]["whitespace_tokens"])
        key = "short_1_3" if length <= 3 else "medium_4_6" if length <= 6 else "long_7_plus"
        length_groups[key].append(index)
    metrics["by_input_length"] = {
        name: {
            "examples": len(indices),
            "accuracy": (
                sum(gold[index] == predicted[index] for index in indices) / len(indices)
                if indices
                else None
            ),
        }
        for name, indices in length_groups.items()
    }
    metrics["token_usage"] = {
        "prompt_tokens": _numeric_summary([float(record["prompt_tokens"]) for record in records]),
        "completion_tokens": _numeric_summary(
            [float(record["completion_tokens"]) for record in records]
        ),
        "generation_tokens_per_second": _numeric_summary(
            [float(record["generation_tokens_per_second"]) for record in records]
        ),
    }
    metrics["finish_reason_distribution"] = dict(
        sorted(Counter(record["finish_reason"] for record in records).items())
    )

