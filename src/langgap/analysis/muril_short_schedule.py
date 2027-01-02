"""Why MuRIL's checkpoint is undertrained on the short schedule (condition A).

Reports (1) the final training loss of the short runs from the checkpoint (A) and from random weights (B), averaged over
the last ten logged values and three seeds, and (2) the mean absolute value of the vector passed to the classifier before
any fine-tuning, from the checkpoint and from random weights, on 200 training utterances per language. No training.
Output: results/cluster/stats/muril_short_schedule.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from langgap.core.data import get_split, load_massive, massive_data_path

R = Path("results/cluster")
LOCS = ("en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN")
NAME, REV = "google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"
RUNS = {"A": "muril_base", "B": "muril_base_random_init_classifier"}


def final_loss(cond: str, loc: str) -> float:
    out = []
    for seed in (42, 43, 44):
        path = R / "full" / cond / loc / "muril" / RUNS[cond] / "final" / f"seed{seed}" / "training_metrics.jsonl"
        logs = [json.loads(line).get("metrics", {}) for line in path.open(encoding="utf-8")]
        out.append(np.mean([float(m["loss"]) for m in logs if "loss" in m][-10:]))
    return float(np.mean(out))


def main() -> None:
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
    models = {
        "checkpoint": AutoModelForSequenceClassification.from_pretrained(NAME, revision=REV, num_labels=60, dtype=torch.float32),
        "random": AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(NAME, revision=REV, num_labels=60)),
    }
    out = {"final_training_loss": {c: {l: final_loss(c, l) for l in LOCS} for c in RUNS}, "classifier_input_mean_abs": {}}
    for init, model in models.items():
        model.eval()
        size = {}
        for loc in LOCS:
            rows = get_split(load_massive(massive_data_path(loc), expected_locale=loc), "train")
            text = [r.utterance for r in rows[:: len(rows) // 200]][:200]
            with torch.no_grad():
                size[loc] = model.base_model(**tok(text, padding=True, return_tensors="pt")).pooler_output.abs().mean().item()
        out["classifier_input_mean_abs"][init] = size
    s = out["classifier_input_mean_abs"]
    out["random_over_checkpoint"] = {l: s["random"][l] / s["checkpoint"][l] for l in LOCS}
    path = R / "stats/muril_short_schedule.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
