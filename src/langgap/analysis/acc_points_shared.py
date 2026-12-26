"""(a) checkpoint effect in accuracy points (seed-aware), to separate metric from scale;
(b) Gemma B+ with one shared learning rate: seed-aware gap, English and target Macro-F1.
CPU only. Output: results/cluster/stats/acc_points_shared.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.analysis.shared_lr32 import SHARED  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
bg.SEED_BOOT = True
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]


def main() -> None:
    rng = np.random.default_rng(bg.SEED + 981)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold

    def enc(fam, cond, scope_fn=None):
        if fam in ("gemma", "qwen"):
            bg.FIXED = False
            p = {l: bg.neural_preds(scope_fn(l) if scope_fn else "fp32", cond, l, fam) for l in LOCS}
        else:
            bg.FIXED = True
            p = {l: bg.neural_preds("full", cond, l, fam) for l in LOCS}
        bg.FIXED = False
        assert all(v is not None for v in p.values()), (fam, cond)
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def acc(e, r):
        correct = (e == gold).astype(float)
        rows = np.arange(len(gold))[None, :] if r is None else r
        per_seed = np.stack([c[rows].mean(1) * 100 for c in correct])
        if r is not None:
            return (bg._seed_weights(e, per_seed.shape[1]).T * per_seed).sum(0)
        return per_seed.mean(0)

    acc_gap = lambda E: (lambda r: np.mean([acc(E[EN], r) - acc(E[l], r) for l in SA], axis=0))
    f1_gap = lambda E: (lambda r: np.mean([bg.seed_mean_f1(sc, E[EN], r) - bg.seed_mean_f1(sc, E[l], r) for l in SA], axis=0))
    out: dict = {"acc_gap": {}, "acc_contrast": {}, "shared": {}}
    E = {}
    for fam, conds in (("gemma", ("A", "B", "A_plus", "B_plus")), ("qwen", ("A", "B", "A_plus", "B_plus")),
                       ("xlmr", ("A_plus", "B_plus")), ("muril", ("A_plus", "B_plus"))):
        for c in conds:
            E[fam, c] = enc(fam, c)
            out["acc_gap"][f"{fam}|{c}"] = sc.stat(acc_gap(E[fam, c]))
    for fam in ("gemma", "qwen", "xlmr", "muril"):
        a, b = acc_gap(E[fam, "A_plus"]), acc_gap(E[fam, "B_plus"])
        out["acc_contrast"][f"{fam}|A_plus-B_plus"] = sc.stat(lambda r, a=a, b=b: a(r) - b(r))
    for fam in ("gemma", "qwen"):
        a, b = acc_gap(E[fam, "A"]), acc_gap(E[fam, "B"])
        out["acc_contrast"][f"{fam}|A-B"] = sc.stat(lambda r, a=a, b=b: a(r) - b(r))
    # Gemma B+ with one shared rate
    Es = enc("gemma", "B_plus", lambda l: "fp32shlr" if l in SHARED["gemma", "B_plus"] else "fp32")
    out["shared"]["gemma|B_plus|gap"] = sc.stat(f1_gap(Es))
    out["shared"]["gemma|B_plus|en_f1"] = round(float(bg.seed_mean_f1(sc, Es[EN], None)[0]), 2)
    out["shared"]["gemma|B_plus|tgt_f1"] = round(float(np.mean([bg.seed_mean_f1(sc, Es[l], None)[0] for l in SA])), 2)
    print(json.dumps(out, indent=1), flush=True)
    path = bg.ROOT / "results/cluster/stats/acc_points_shared.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
