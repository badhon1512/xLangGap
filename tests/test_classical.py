import json
from pathlib import Path

import pytest

from langgap.classical import run_tfidf_grid as grid
from langgap.core.classical import validate_protocol_splits
from langgap.core.data import Example


def _example(identifier: str, split: str, intent: str = "alarm_set") -> Example:
    return Example(identifier, "সকাল সাতটায় অ্যালার্ম দাও", intent, "alarm", split, "bn-BD")


def test_protocol_uses_exact_disjoint_splits():
    rows = [_example("tr", "train"), _example("dv", "dev"), _example("te", "test")]
    protocol = {
        "train_split": "train",
        "train_examples": 1,
        "selection_split": "dev",
        "selection_examples": 1,
        "final_split": "test",
        "test_examples": 1,
    }
    train, dev, test, manifest = validate_protocol_splits(rows, protocol)
    assert [row.id for row in train] == ["tr"]
    assert [row.id for row in dev] == ["dv"]
    assert [row.id for row in test] == ["te"]
    assert manifest["split_names"] == {"train": "train", "selection": "dev", "final": "test"}


def test_protocol_rejects_cross_split_id_overlap():
    rows = [_example("same", "train"), _example("same", "dev"), _example("te", "test")]
    protocol = {
        "train_split": "train",
        "selection_split": "dev",
        "final_split": "test",
    }
    with pytest.raises(ValueError, match="overlapping IDs"):
        validate_protocol_splits(rows, protocol)


def test_baseline_config_declares_official_split_counts():
    config = json.loads(Path("configs/baselines.json").read_text(encoding="utf-8"))
    protocol = config["protocol"]
    assert protocol["train_examples"] == 11514
    assert protocol["selection_examples"] == 2033
    assert protocol["test_examples"] == 2974


@pytest.mark.parametrize("feature", ["word", "char"])
def test_tfidf_grid_predicts_intents_on_held_out_items(tmp_path, monkeypatch, feature):
    rows = []
    for split, count in (("train", 3), ("dev", 1), ("test", 1)):
        for intent, utterance in (("alarm_set", "set alarm"), ("weather_query", "rain today")):
            for i in range(count):
                rows.append({"id": f"{split}-{intent}-{i}", "partition": split, "utt": utterance, "intent": intent})
    data = tmp_path / "en-US.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(grid, "OUT", tmp_path / "tfidf")
    result = grid.run(("full", feature, "en-US", str(data)))
    assert result["test_macro_f1"] == 100
    predictions = (grid.OUT / "full" / f"{feature}_en-US.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["id"] for line in predictions.splitlines()] == [
        row["id"] for row in rows if row["partition"] == "test"
    ]
