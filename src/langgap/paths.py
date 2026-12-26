"""Repository root used by every module to locate data/, configs/, results/ and paper/.

Resolution order: the LANGGAP_ROOT environment variable, then the nearest parent of this file that holds
pyproject.toml (an editable or source checkout), then the current working directory.
"""
from __future__ import annotations

import os
from pathlib import Path


def find_repo_root() -> Path:
    env = os.environ.get("LANGGAP_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "langgap").is_dir():
            return parent
    return Path.cwd().resolve()


REPO_ROOT = find_repo_root()
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results" / "cluster"
STATS_DIR = RESULTS_DIR / "stats"
