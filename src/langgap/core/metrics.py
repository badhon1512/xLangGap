from __future__ import annotations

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

