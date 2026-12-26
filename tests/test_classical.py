import json
from pathlib import Path

import pytest

from langgap.core.classical import (
    _is_better_trial,
    _run_linear_model,
    normalize_nfkc,
    validate_protocol_splits,
    whitespace_tokenize,
)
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


def test_selection_prefers_macro_f1_then_loss_then_smaller_c():
    best = {"C": 4.0, "selection_loss": 0.5, "metrics": {"macro_f1": 0.7}}
    better_loss = {"C": 1.0, "selection_loss": 0.4, "metrics": {"macro_f1": 0.7}}
    worse_f1 = {"C": 0.25, "selection_loss": 0.1, "metrics": {"macro_f1": 0.69}}
    assert _is_better_trial(better_loss, best)
    assert not _is_better_trial(worse_f1, best)


def test_nfkc_normalization_is_applied_without_casefolding():
    assert normalize_nfkc("ＡBC") == "ABC"


def test_bengali_word_tokenization_uses_whitespace_not_latin_boundaries():
    assert whitespace_tokenize("সকাল সাতটায় অ্যালার্ম") == ["সকাল", "সাতটায়", "অ্যালার্ম"]


def test_baseline_config_declares_official_split_counts():
    config = json.loads(Path("configs/baselines.json").read_text(encoding="utf-8"))
    protocol = config["protocol"]
    assert protocol["train_examples"] == 11514
    assert protocol["selection_examples"] == 2033
    assert protocol["test_examples"] == 2974


@pytest.mark.parametrize(
    ("model_name", "model_config"),
    [
        (
            "char_tfidf_logreg",
            {
                "vectorizer": {
                    "analyzer": "char_wb",
                    "ngram_range": [2, 3],
                    "min_df": 1,
                    "max_features": 100,
                    "sublinear_tf": True,
                    "lowercase": False,
                    "unicode_normalization": "NFKC",
                },
                "classifier": {
                    "c_grid": [0.25, 1.0],
                    "max_iter": 100,
                    "solver": "lbfgs",
                    "class_weight": None,
                },
            },
        ),
        (
            "word_char_tfidf_svm",
            {
                "word_vectorizer": {
                    "analyzer": "word",
                    "ngram_range": [1, 2],
                    "min_df": 1,
                    "max_features": 100,
                    "sublinear_tf": True,
                    "lowercase": False,
                    "unicode_normalization": "NFKC",
                },
                "character_vectorizer": {
                    "analyzer": "char_wb",
                    "ngram_range": [2, 3],
                    "min_df": 1,
                    "max_features": 100,
                    "sublinear_tf": True,
                    "lowercase": False,
                    "unicode_normalization": "NFKC",
                },
                "classifier": {"c_grid": [0.25, 1.0], "class_weight": None},
            },
        ),
    ],
)
def test_linear_baseline_end_to_end_on_synthetic_splits(tmp_path, model_name, model_config):
    def rows(split, values):
        return [
            Example(f"{split}-{index}", text, label, "demo", split, "bn-BD")
            for index, (text, label) in enumerate(values)
        ]

    train = rows(
        "train",
        [
            ("সাতটায় অ্যালার্ম দাও", "alarm_set"),
            ("আটটায় আমাকে জাগাও", "alarm_set"),
            ("অ্যালার্ম চালু করো", "alarm_set"),
            ("আজকের আবহাওয়া বলো", "weather_query"),
            ("বৃষ্টি হবে কি", "weather_query"),
            ("তাপমাত্রা কেমন", "weather_query"),
        ],
    )
    dev = rows(
        "dev",
        [("নয়টায় অ্যালার্ম দাও", "alarm_set"), ("আজ বৃষ্টি হবে", "weather_query")],
    )
    test = rows(
        "test",
        [("আমাকে জাগিয়ে দাও", "alarm_set"), ("আবহাওয়া কেমন", "weather_query")],
    )
    result = _run_linear_model(model_name, model_config, train, dev, test, tmp_path)
    assert result["test"]["examples"] == 2
    assert (tmp_path / "selected_config.json").exists()
    assert (tmp_path / "model.joblib").exists()
    assert len((tmp_path / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "test_complete"
    assert status["test_accessed"] is True
