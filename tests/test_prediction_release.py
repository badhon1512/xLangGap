"""The released predictions and the run folders restored from them agree."""
import csv
import json
from pathlib import Path

import pytest

from langgap.data.unpack_predictions import unpack

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/predictions"
SETTING = "cgshlr/A_plus_cg"


@pytest.fixture(scope="module")
def runs():
    with (SOURCE / "runs.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_setting_has_predictions_and_a_config(runs):
    with (ROOT / "configs/runs.csv").open(encoding="utf-8", newline="") as handle:
        configs = {(r["setting"], r["family"]): r["config"] for r in csv.DictReader(handle)}
    for run in runs:
        assert (SOURCE / f"{run['setting']}.csv.gz").is_file()
        assert (ROOT / configs[run["setting"], run["family"]]).is_file()


def test_unpacked_runs_reproduce_the_stored_scores(runs, tmp_path):
    chosen = [r for r in runs if r["setting"] == SETTING]
    assert unpack(SOURCE, tmp_path, SETTING) == len(chosen) > 0
    for run in chosen:
        final = tmp_path / SETTING / run["locale"] / run["family"] / run["model_key"] / "final" / f"seed{run['seed']}"
        rows = [json.loads(x) for x in (final / "test_predictions.jsonl").open(encoding="utf-8")]
        assert len(rows) == int(run["test_items"])
        assert sum(r["correct"] for r in rows) / len(rows) == pytest.approx(float(run["test_accuracy"]))
        assert json.loads((final / "test_metrics.json").read_text())["macro_f1"] == float(run["test_macro_f1"])
    assert unpack(SOURCE, tmp_path, SETTING) == 0  # existing run folders are kept
