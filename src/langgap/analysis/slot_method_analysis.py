"""Gap by MASSIVE slot method: translated vs localized slot values. CPU only, existing predictions.

Each target test item is grouped by its slot_method annotation: "localized" if any slot value was localized,
"translated" if it has slots and none was localized, "no slots" otherwise. For A+ and B+ (FP32, both decoders) we
compute the English-minus-target gap on each group (same item IDs on both sides) and the difference localized minus
translated, mean over languages, with seed-aware paired bootstrap intervals. Groups differ in intent mix, so the
difference is descriptive. Output: results/cluster/stats/slot_method.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
bg.SEED_BOOT = True
SA, EN = bg.SOUTH_ASIAN, bg.EN


def main():
    bg.PAPER = "--cg" in sys.argv  # rerun on the paper's main-grid runs; writes <name>_cg.json
    rng = np.random.default_rng(bg.SEED + 1213)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    group, methods = {}, {}
    for loc in SA:
        rows = {str(r["id"]): r for r in map(json.loads, (bg.ROOT / "data/raw/massive_full/1.1/data" / f"{loc}.jsonl").open(encoding="utf-8"))
                if r["partition"] == "test"}
        g, c = [], Counter()
        for i in ids:
            ms = [m["method"] for m in rows[i].get("slot_method") or []]
            c.update(ms)
            g.append("localized" if "localization" in ms else "translated" if ms else "none")
        group[loc] = np.array(g)
        methods[loc] = dict(c)
    out = {"methods": methods, "shares": {l: {k: round(float((group[l] == k).mean()) * 100, 1) for k in ("localized", "translated", "none")} for l in SA}, "rows": {}}
    print(out["shares"], flush=True)
    for fam in ("gemma", "qwen"):
        for cond in ("A_plus", "B_plus"):
            e = {l: bg.encode_seeds(sc, bg.neural_preds("fp32", cond, l, fam)) for l in [EN, *SA]}

            def gap(l, k, r):
                m = group[l] == k
                return bg.seed_mean_f1(sc, e[EN], r, m) - bg.seed_mean_f1(sc, e[l], r, m)

            for k in ("localized", "translated"):
                out["rows"][f"{fam}|{cond}|{k}"] = sc.stat(lambda r, k=k: np.mean([gap(l, k, r) for l in SA], axis=0))
            out["rows"][f"{fam}|{cond}|diff"] = sc.stat(lambda r: np.mean([gap(l, "localized", r) - gap(l, "translated", r) for l in SA], axis=0))
            for l in SA:
                out["rows"][f"{fam}|{cond}|diff|{l}"] = sc.stat(lambda r, l=l: gap(l, "localized", r) - gap(l, "translated", r))
            for k in ("localized", "translated", "diff"):
                print(fam, cond, k, out["rows"][f"{fam}|{cond}|{k}"], flush=True)
    (bg.ROOT / f"results/cluster/stats/slot_method{'_cg' if bg.PAPER else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
