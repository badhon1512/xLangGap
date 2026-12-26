from __future__ import annotations

import json
import math
import random
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .catalog import validate_catalog
from .languages import DEFAULT_LOCALE, massive_data_path

DEFAULT_DATA_PATH = massive_data_path(DEFAULT_LOCALE)


@dataclass(frozen=True)
class Example:
    id: str
    utterance: str
    intent: str
    domain: str
    split: str
    locale: str


def normalize_for_matching(text: str) -> str:
    """Normalize for duplicate/retrieval exclusion without changing model input."""
    text = unicodedata.normalize("NFKC", text).casefold()
    characters = []
    for character in text:
        category = unicodedata.category(character)
        characters.append(character if category[0] in {"L", "M", "N"} else " ")
    return " ".join("".join(characters).split())


def load_massive(
    path: str | Path = DEFAULT_DATA_PATH,
    expected_locale: str | None = None,
    validate_intents: bool = True,
) -> list[Example]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"MASSIVE locale file not found: {path.resolve()}")

    rows: list[Example] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            try:
                rows.append(
                    Example(
                        id=str(raw["id"]),
                        utterance=str(raw["utt"]),
                        intent=str(raw["intent"]),
                        domain=str(raw["scenario"]),
                        split=str(raw["partition"]),
                        locale=str(raw["locale"]),
                    )
                )
            except KeyError as error:
                raise ValueError(f"Missing field {error} on line {line_number}") from error

    if not rows:
        raise ValueError(f"No examples loaded from {path}")
    locales = {row.locale for row in rows}
    if len(locales) != 1:
        raise ValueError(f"Expected one MASSIVE locale per file, found: {sorted(locales)}")
    if expected_locale is not None and locales != {expected_locale}:
        raise ValueError(f"Expected locale {expected_locale!r}, found locales: {sorted(locales)}")
    if validate_intents:
        validate_catalog({row.intent for row in rows})
    return rows


def get_split(rows: Iterable[Example], split: str) -> list[Example]:
    aliases = {"validation": "dev", "val": "dev"}
    split = aliases.get(split, split)
    selected = [row for row in rows if row.split == split]
    if not selected:
        raise ValueError(f"No rows found for split {split!r}")
    return selected


def fixed_demonstrations(
    train_rows: Iterable[Example], examples_per_intent: int, seed: int
) -> list[Example]:
    """Select a reproducible, label-balanced demonstration set."""
    if examples_per_intent < 1:
        raise ValueError("examples_per_intent must be at least 1")
    groups: dict[str, list[Example]] = {}
    for row in train_rows:
        groups.setdefault(row.intent, []).append(row)

    rng = random.Random(seed)
    selected: list[Example] = []
    for intent in sorted(groups):
        candidates = sorted(groups[intent], key=lambda row: row.id)
        rng.shuffle(candidates)
        selected.extend(candidates[:examples_per_intent])
    return selected


def limit_rows(rows: list[Example], limit: int | None) -> list[Example]:
    if limit is None:
        return rows
    if limit < 1:
        raise ValueError("limit must be positive")
    return rows[:limit]


def stratified_subset(rows: list[Example], size: int, seed: int) -> list[Example]:
    """Select an exact-size, reproducible subset that preserves intent proportions."""
    groups: dict[str, list[Example]] = {}
    for row in rows:
        groups.setdefault(row.intent, []).append(row)
    if size < len(groups):
        raise ValueError(f"subset size must be at least the number of intents ({len(groups)})")
    if size > len(rows):
        raise ValueError(f"subset size {size} exceeds available rows {len(rows)}")

    ideal = {label: size * len(group) / len(rows) for label, group in groups.items()}
    allocation = {label: max(1, math.floor(ideal[label])) for label in groups}
    while sum(allocation.values()) > size:
        candidates = [label for label, count in allocation.items() if count > 1]
        label = min(candidates, key=lambda item: (ideal[item] - allocation[item], item))
        allocation[label] -= 1
    while sum(allocation.values()) < size:
        candidates = [label for label, group in groups.items() if allocation[label] < len(group)]
        label = max(candidates, key=lambda item: (ideal[item] - allocation[item], item))
        allocation[label] += 1

    rng = random.Random(seed)
    selected_ids = set()
    for label in sorted(groups):
        candidates = sorted(groups[label], key=lambda row: row.id)
        rng.shuffle(candidates)
        selected_ids.update(row.id for row in candidates[: allocation[label]])
    return [row for row in rows if row.id in selected_ids]
