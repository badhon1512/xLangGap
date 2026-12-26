#!/usr/bin/env python
"""TF-IDF + LinearSVC on the full splits of all 52 MASSIVE 1.1 locales with exactly the settings of
run_tfidf_grid.py (same run function), so the 51-language analysis uses the same pipeline as the
South Asian results. Writes results/cluster/tfidf/all52/<feature>_<locale>.jsonl and
results/cluster/tfidf/all52_summary.json."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from langgap.classical import run_tfidf_grid as g  # noqa: E402

RAW = Path("data/raw/massive_full/1.1/data")


def main() -> None:
    locales = sorted(p.stem for p in (g.ROOT / RAW).glob("*.jsonl"))
    assert len(locales) == 52, len(locales)
    jobs = [("all52", feat, loc, (RAW / f"{loc}.jsonl").as_posix()) for loc in locales for feat in g.FEATURES]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        results = list(pool.map(g.run, jobs))
    (g.OUT / "all52_summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{len(results)} runs written")


if __name__ == "__main__":
    main()
