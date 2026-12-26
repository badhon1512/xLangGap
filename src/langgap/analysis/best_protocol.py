"""Checkpoint effect by protocol and target-to-English error ratio (CPU only, existing predictions).

1. Checkpoint effect with each initialization at its own protocol:
   - fixed: A - B+ (checkpoint short protocol vs random extended protocol);
   - dev-selected: for every language, the protocol (short vs extended) with the higher seed-42 development Macro-F1,
     separately for the checkpoint (A vs A+) and random weights (B vs B+); gap difference ckpt - random.
2. Target-to-English error ratio (100 - mean target F1) / (100 - English F1) for A+ and B+, with its change.
Seed-aware intervals (bootstrap_gaps.SEED_BOOT). Output: results/cluster/stats/best_protocol.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]


def dev_f1(cond, loc, fam):
    hits = list((bg.ROOT / "results/cluster/fp32" / cond / loc / fam).glob("*/final/seed42/run_manifest.json"))
    return json.loads(hits[0].read_text())["best"]["macro_f1"]


def main() -> None:
    bg.SEED_BOOT = len(sys.argv) < 2 or sys.argv[1] != "items"
    rng = np.random.default_rng(bg.SEED + 517)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    cache: dict = {}

    def f1(cond, loc, fam):
        k = (cond, loc, fam)
        if k not in cache:
            p = bg.neural_preds("fp32", cond, loc, fam)
            if p is None:
                raise LookupError(k)
            cache[k] = bg.encode_seeds(sc, p)
        e = cache[k]
        return lambda r: bg.seed_mean_f1(sc, e, r)

    out: dict = {"seed_aware": bg.SEED_BOOT, "choice": {}, "rows": {}}
    for fam in ("gemma", "qwen"):
        ch = {}
        for init, (short, ext) in {"ckpt": ("A", "A_plus"), "rand": ("B", "B_plus")}.items():
            for loc in LOCS:
                ch[init, loc] = short if dev_f1(short, loc, fam) > dev_f1(ext, loc, fam) else ext
        out["choice"][fam] = {f"{i}|{l}": c for (i, l), c in ch.items()}
        print(fam, out["choice"][fam], flush=True)

        def gap(init, loc, fam=fam, ch=ch):
            a, b = f1(ch[init, EN], EN, fam), f1(ch[init, loc], loc, fam)
            return lambda r: a(r) - b(r)

        def fixed_gap(cond, loc, fam=fam):
            a, b = f1(cond, EN, fam), f1(cond, loc, fam)
            return lambda r: a(r) - b(r)

        g_ck = {l: gap("ckpt", l) for l in SA}
        g_rd = {l: gap("rand", l) for l in SA}
        out["rows"][f"devsel_ckpt_minus_rand|{fam}"] = sc.stat(lambda r: np.mean([g_ck[l](r) - g_rd[l](r) for l in SA], axis=0))
        for l in SA:
            out["rows"][f"devsel_ckpt_minus_rand|{fam}|{l}"] = sc.stat(lambda r, l=l: g_ck[l](r) - g_rd[l](r))
        gA = {l: fixed_gap("A", l) for l in SA}
        gBp = {l: fixed_gap("B_plus", l) for l in SA}
        out["rows"][f"A_minus_Bplus|{fam}"] = sc.stat(lambda r: np.mean([gA[l](r) - gBp[l](r) for l in SA], axis=0))
        for l in SA:
            out["rows"][f"A_minus_Bplus|{fam}|{l}"] = sc.stat(lambda r, l=l: gA[l](r) - gBp[l](r))

        def ratio(cond, fam=fam):
            en = f1(cond, EN, fam)
            ts = [f1(cond, l, fam) for l in SA]
            return lambda r: (100 - np.mean([t(r) for t in ts], axis=0)) / (100 - en(r))

        rA, rB = ratio("A_plus"), ratio("B_plus")
        out["rows"][f"ratio_Aplus|{fam}"] = sc.stat(rA)
        out["rows"][f"ratio_Bplus|{fam}"] = sc.stat(rB)
        out["rows"][f"ratio_diff|{fam}"] = sc.stat(lambda r: rA(r) - rB(r))
        for k in [k for k in out["rows"] if k.endswith(fam) and k.count("|") == 1]:
            print(k, out["rows"][k], flush=True)
    path = bg.ROOT / "results/cluster/stats" / ("best_protocol.json" if bg.SEED_BOOT else "best_protocol_items.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
