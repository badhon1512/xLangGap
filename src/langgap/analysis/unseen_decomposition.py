"""Accuracy decomposition of the gap by unseen-word prevalence (Section 4.4, Appendix J). CPU only.

An item is "unseen" if its utterance (casefolded, whitespace tokens) contains a word absent from that language's
training split. Per model, condition (A+, B+; FP32, three seeds) and target language: prevalence p_T, English p_EN,
per-item accuracy cost c_T = acc(seen items) - acc(unseen items) of the target model. The part of the accuracy gap
due to prevalence is (p_T - p_EN) * c_T. Output: results/cluster/stats/unseen_decomposition.json
"""

from langgap.paths import REPO_ROOT
import glob
import json
from pathlib import Path

import numpy as np

ROOT = REPO_ROOT
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]


def main():
    vocab, test = {}, {}
    for loc in LOCS:
        rows = [json.loads(x) for x in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        vocab[loc] = {w for r in rows if r["partition"] == "train" for w in r["utt"].casefold().split()}
        test[loc] = {str(r["id"]): r["utt"] for r in rows if r["partition"] == "test"}
    ids = sorted(test["en-US"])
    unseen = {l: np.array([any(w not in vocab[l] for w in test[l][i].casefold().split()) for i in ids]) for l in LOCS}

    def correct(cond, loc, fam):
        runs = []
        for f in sorted(glob.glob(str(ROOT / f"results/cluster/fp32/{cond}/{loc}/{fam}/*/final/seed4*/test_predictions.jsonl"))):
            m = {str(r["id"]): bool(r["correct"]) for r in map(json.loads, open(f, encoding="utf-8"))}
            runs.append([m[i] for i in ids])
        return 100 * np.mean(runs, axis=0)

    out = {"prevalence": {l: float(unseen[l].mean()) for l in LOCS}, "rows": {}}
    for fam in ("gemma", "qwen"):
        for cond in ("A_plus", "B_plus"):
            for loc in LOCS:
                c = correct(cond, loc, fam)
                cost = float(c[~unseen[loc]].mean() - c[unseen[loc]].mean())
                part = (out["prevalence"][loc] - out["prevalence"]["en-US"]) * cost
                out["rows"][f"{fam}|{cond}|{loc}"] = {"cost": round(cost, 2), "prevalence_part": round(part, 2)}
                print(fam, cond, loc, out["rows"][f"{fam}|{cond}|{loc}"], flush=True)
    (ROOT / "results/cluster/stats/unseen_decomposition.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
