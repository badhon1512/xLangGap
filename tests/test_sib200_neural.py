import json

import numpy as np
import pytest

pytest.importorskip("lexicalrichness")  # tfidf_sib200 imports fig_complexity

from langgap.classical import tfidf_sib200 as t
from langgap.models import sib200_neural as sn


def _labels(n=1004, k=7, seed=0):
    # synthetic labels with the SIB-200 size; only exercises the split code
    return np.array([f"topic{i}" for i in np.random.default_rng(seed).integers(0, k, n)])


def test_cv_folds_partition_all_items_with_official_proportions():
    y = _labels()
    folds = list(t.cv_folds(y))
    assert [f[0] for f in folds] == list(range(t.CV_FOLDS))
    scored = np.concatenate([f[3] for f in folds])
    assert sorted(scored.tolist()) == list(range(len(y)))
    for _, fit, dev, test in folds:
        assert not (set(fit) & set(dev) or set(fit) & set(test) or set(dev) & set(test))
        assert len(fit) + len(dev) + len(test) == len(y)
        assert abs(len(dev) / len(y) - 0.10) < 0.01 and abs(len(test) / len(y) - 0.20) < 0.01


def test_cv_folds_are_deterministic():
    y = _labels()
    a, b = list(t.cv_folds(y)), list(t.cv_folds(y))
    assert all((x == z).all() for fa, fb in zip(a, b) for x, z in zip(fa[1:], fb[1:]))


@pytest.mark.parametrize("family", list(sn.FAMILIES))
@pytest.mark.parametrize("cond", sn.CONDITIONS)
def test_condition_configs_resolve_to_the_paper_settings(family, cond):
    key, spec, shared, source = sn.condition_config(family, cond, smoke=None)
    assert spec["load_in_mixed_precision"] is False
    assert spec["weight_initialization"] == ("pretrained" if cond == "A" else "native_random_from_config")
    assert "tokenizer_paths" not in spec  # released tokenizer
    assert shared["epochs"] == 5 and shared["learning_rate_grid"] == [2e-05] and shared["batch_size"] == 16
    assert source["model_key"] == key
    _, _, smoke_shared, _ = sn.condition_config(family, cond, smoke=32)
    assert smoke_shared["epochs"] == 1


def test_merge_writes_each_item_once(tmp_path):
    # synthetic fold outputs, only to exercise the merge
    for k in range(t.CV_FOLDS):
        d = tmp_path / f"fold{k}"
        d.mkdir()
        (d / "fold_result.json").write_text(json.dumps({"smoke_test": True, "test_macro_f1": 0.0,
                                                        "selected_learning_rate": 2e-5, "git": {"commit": "x"}}))
        (d / "test_predictions.jsonl").write_text(
            json.dumps({"id": str(10 - k), "gold_label": "a", "predicted_label": "a"}) + "\n")
    assert sn.merge(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "cv_predictions.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["6", "7", "8", "9", "10"]
    assert json.loads((tmp_path / "cv_summary.json").read_text())["cv_macro_f1"] == 100.0


def test_merge_waits_for_all_folds(tmp_path):
    (tmp_path / "fold0").mkdir()
    (tmp_path / "fold0" / "fold_result.json").write_text("{}")
    assert not sn.merge(tmp_path)


def test_encoder_dataset_takes_a_label_inventory():
    pytest.importorskip("torch")
    from langgap.core.data import Example
    from langgap.models import classifier as clf

    def tokenizer(texts, **_):
        return {"input_ids": [[1, 2] for _ in texts]}

    rows = [Example("1", "x", "travel", "sib200", "train", "eng_Latn"),
            Example("2", "y", "health", "sib200", "train", "eng_Latn")]
    data = clf.EncoderDataset(rows, tokenizer, 8, label_names=("health", "travel"))
    assert data.labels == [1, 0]
    massive = clf.EncoderDataset([Example("3", "z", clf.LABEL_NAMES[5], "d", "train", "bn-BD")], tokenizer, 8)
    assert massive.labels == [5]
