"""Validate the official MASSIVE splits before training an intent classifier."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .data import Example, get_split


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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
