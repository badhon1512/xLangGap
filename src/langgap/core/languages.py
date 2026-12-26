"""Locales of the experiments: English and the seven South Asian MASSIVE 1.1 locales."""

from __future__ import annotations

from pathlib import Path
from typing import Any

LOCALE_SPECS: dict[str, dict[str, Any]] = {
    "en-US": {"language": "English", "family": "Indo-European (Germanic)"},
    "bn-BD": {"language": "Bengali", "family": "Indo-Aryan"},
    "hi-IN": {"language": "Hindi", "family": "Indo-Aryan"},
    "ur-PK": {"language": "Urdu", "family": "Indo-Aryan"},
    "kn-IN": {"language": "Kannada", "family": "Dravidian"},
    "ml-IN": {"language": "Malayalam", "family": "Dravidian"},
    "ta-IN": {"language": "Tamil", "family": "Dravidian"},
    "te-IN": {"language": "Telugu", "family": "Dravidian"},
}

SUPPORTED_LOCALES = tuple(LOCALE_SPECS)
DEFAULT_LOCALE = "en-US"
MASSIVE_DATA_ROOT = Path("data/raw/massive_full/1.1/data")


def massive_data_path(locale: str) -> Path:
    if locale not in LOCALE_SPECS:
        raise ValueError(f"Unsupported MASSIVE locale: {locale!r}")
    return MASSIVE_DATA_ROOT / f"{locale}.jsonl"
