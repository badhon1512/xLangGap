#!/usr/bin/env python
"""TF-IDF + LinearSVC on the clean-development control (q_<loc>_controlcd: control training items,
clean development and test items), with the same run function as run_tfidf_grid.py, so the TF-IDF
clean-vs-control comparison uses the same development items as the neural one.
Writes results/cluster/tfidf/q_<loc>_controlcd/<feature>_<locale>.jsonl and controlcd_summary.json."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from langgap.classical import run_tfidf_grid as g  # noqa: E402

EN = "en-US"
SOUTH_ASIAN = ["ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]


def main() -> None:
    jobs = [(f"q_{loc}_controlcd", feat, l, f"data/processed/massive_quality/{loc}/controlcd/{l}.jsonl")
            for loc in SOUTH_ASIAN for l in (EN, loc) for feat in g.FEATURES]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        results = list(pool.map(g.run, jobs))
    (g.OUT / "controlcd_summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{len(results)} runs written")


if __name__ == "__main__":
    main()
