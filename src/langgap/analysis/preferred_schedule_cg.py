"""Preferred schedule, four models, common learning-rate grid (CPU only, reads results only).

For each model, language, and initialization (checkpoint or random weights), take the schedule (five epochs: A/B;
15 epochs: A+/B+) with the higher seed-42 development Macro-F1 (run_manifest.json "best"), then compute the checkpoint
contrast of the mean English-minus-target gap, preferred-checkpoint minus preferred-random, with seed-aware intervals.
Output: results/cluster/stats/preferred_schedule_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.paper import appendix_d_cg as ad  # noqa: E402
from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
OUT = R / "stats/preferred_schedule_cg.json"


def dev_f1(d: Path) -> float:
    hits = list(d.glob("*/final/seed42/run_manifest.json"))
    assert len(hits) == 1, d
    return float(json.loads(hits[0].read_text(encoding="utf-8"))["best"]["macro_f1"])


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1208)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    out: dict = {"choice": {}, "counts": {}, "contrast": {}}
    for fam in t3.FAMS:
        enc = {}
        for init, short, ext in (("ckpt", "A", "A_plus"), ("rand", "B", "B_plus")):
            n15 = 0
            for l in LOCS:
                d_s, d_e = (t3.model_dir(ad.run_dir(fam, c), l, fam) for c in (short, ext))
                pick = ext if dev_f1(d_e) >= dev_f1(d_s) else short
                n15 += pick == ext
                out["choice"][f"{fam}|{init}|{l}"] = pick
                enc[init, l] = bg.encode_seeds(sc, t3.preds(t3.model_dir(ad.run_dir(fam, pick), l, fam)))
            out["counts"][f"{fam}|{init}"] = {"15_epochs": n15, "of": len(LOCS)}
        gap = lambda init, r: np.mean([bg.seed_mean_f1(sc, enc[init, EN], r) - bg.seed_mean_f1(sc, enc[init, l], r)
                                       for l in SA], axis=0)
        out["contrast"][fam] = sc.stat(lambda r: gap("ckpt", r) - gap("rand", r))
        print(fam, out["counts"][f"{fam}|ckpt"], out["counts"][f"{fam}|rand"], out["contrast"][fam], flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
