"""Clean minus size-matched control training on the common learning-rate grid.

For A+, B+, C+ (common grid) and every model/language with finished runs: clean-trained minus control-trained models,
both scored on the clean test items of that language (same statistics as bootstrap_gaps.neural quality block:
paired intent-stratified bootstrap over test items, B = 5000, seeds averaged, item-only intervals).
Control variants: "control" (control development set, decoders and XLM-R) and "controlcd" (clean development set,
XLM-R and MuRIL). XLM-R has both, which shows whether the variant matters.
Output: results/cluster/stats/quality_cg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA = t3.R, t3.EN, t3.SA
CONDS = ("A_plus_cg", "B_plus_cg", "C_plus_cg")


def scope(fam: str, loc: str, kind: str) -> Path:
    return R / ("fp32" if fam in t3.DEC else "") / f"q_{loc}_{kind}"


def main() -> None:
    bg.SEED_BOOT = False
    rng = np.random.default_rng(bg.SEED + 1212)
    out, missing = {}, []
    for loc in SA:
        gold = bg.read(R / "tfidf" / f"q_{loc}_clean" / f"word_{EN}.jsonl")
        ids = sorted(gold)
        q = bg.Scorer(ids, [gold[i][0] for i in ids], rng)
        for fam in t3.FAMS:
            for cond in CONDS:
                clean = {l: t3.preds(scope(fam, loc, "clean") / cond / l / fam) for l in (EN, loc)}
                if any(v is None for v in clean.values()):
                    missing.append(f"{fam}|{cond}|{loc}|clean")
                    continue
                ec = {l: bg.encode_seeds(q, v) for l, v in clean.items()}
                for kind in ("control", "controlcd"):
                    ctrl = {l: t3.preds(scope(fam, loc, kind) / cond / l / fam) for l in (EN, loc)}
                    if any(v is None for v in ctrl.values()):
                        continue
                    ek = {l: bg.encode_seeds(q, v) for l, v in ctrl.items()}

                    def f1(e, l, r):
                        return bg.seed_mean_f1(q, e[l], r)

                    def gap(e, r):
                        return f1(e, EN, r) - f1(e, loc, r)

                    out[f"{fam}|{cond}|{loc}|{kind}"] = {
                        "gap_clean": q.stat(lambda r: gap(ec, r)),
                        "gap_control": q.stat(lambda r: gap(ek, r)),
                        "gap_change": q.stat(lambda r: gap(ec, r) - gap(ek, r)),
                        "target_change": q.stat(lambda r: f1(ec, loc, r) - f1(ek, loc, r)),
                        "english_change": q.stat(lambda r: f1(ec, EN, r) - f1(ek, EN, r)),
                        "test_items": len(ids)}
                    print(fam, cond, loc, kind, out[f"{fam}|{cond}|{loc}|{kind}"]["gap_change"], flush=True)
    path = R / "stats/quality_cg.json"
    path.write_text(json.dumps({"results": out, "missing_clean": missing}, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
