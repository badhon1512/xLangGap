"""Seed-aware analysis of the late controls (CPU only, existing predictions).

Rows (mean over the seven target languages, per family; EN - target gaps, Macro-F1 points):
- rt: round-trip English (EN -> target -> EN with NLLB). gap_rt = EN - RT; bt_minus_rt = (EN - BT) - (EN - RT).
- ep30: B+ and C+NE trained for 30 epochs; absolute gap and change against the 15-epoch runs.
- vocab: C+NE with 1k / 2k / max-size per-language vocabularies; absolute gap and change against 4k.
- conf: normalization (Gemma B+ on NFKC text) and embedding size (C+NE padded to the checkpoint vocabulary).
- enc: XLM-R / MuRIL back-translation and delexicalization on the common grid; encoders' main runs live in "full".
Output: results/cluster/stats/controls.json. Usage: controls_analysis.py [items]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN


def main() -> None:
    bg.SEED_BOOT = len(sys.argv) < 2 or sys.argv[1] != "items"
    rng = np.random.default_rng(bg.SEED + 313)
    ref = bg.read(bg.ROOT / "results/cluster/tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    cache: dict = {}

    def enc(scope, cond, loc, fam):
        k = (scope, cond, loc, fam)
        if k not in cache:
            p = bg.neural_preds(scope, cond, loc, fam)
            if p is None:
                raise LookupError(f"missing {k}")
            cache[k] = bg.encode_seeds(sc, p)
        return cache[k]

    def f1(scope, cond, loc, fam):
        e = enc(scope, cond, loc, fam)
        return lambda r: bg.seed_mean_f1(sc, e, r)

    def gap(scope, cond, fam, loc, en_scope=None, en_cond=None):
        a, b = f1(en_scope or scope, en_cond or cond, EN, fam), f1(scope, cond, loc, fam)
        return lambda r: a(r) - b(r)

    def mean(fn_by_loc):
        return lambda r: np.mean([fn_by_loc[l](r) for l in SA], axis=0)

    out: dict = {"seed_aware": bg.SEED_BOOT, "rows": {}}

    def put(name, fn, per_lang=None):
        try:
            out["rows"][name] = sc.stat(fn())
            if per_lang:
                for l in SA:
                    out["rows"][f"{name}|{l}"] = sc.stat(per_lang(l))
        except LookupError as err:
            out["rows"][name] = {"error": str(err)}
        print(name, out["rows"][name], flush=True)

    for fam in ("gemma", "qwen"):
        # round trip
        g_rt = lambda l, fam=fam: gap("fp32/rt", "B_plus", fam, l, en_scope="fp32")
        g_bt = lambda l, fam=fam: gap("fp32/bt", "B_plus", fam, l, en_scope="fp32")
        g_t = lambda l, fam=fam: gap("fp32", "B_plus", fam, l)
        put(f"rt_gap|{fam}", lambda: mean({l: g_rt(l) for l in SA}), lambda l: g_rt(l))
        put(f"bt_minus_rt|{fam}", lambda: mean({l: (lambda r, l=l: g_bt(l)(r) - g_rt(l)(r)) for l in SA}),
            lambda l: (lambda r: g_bt(l)(r) - g_rt(l)(r)))
        put(f"t_minus_rt|{fam}", lambda: mean({l: (lambda r, l=l: g_t(l)(r) - g_rt(l)(r)) for l in SA}))
        # 30 epochs
        for cond in ("B_plus", "C_plus_ne"):
            g30 = {l: gap("fp32/ep30", cond, fam, l) for l in SA}
            g15 = {l: gap("fp32", cond, fam, l) for l in SA}
            put(f"ep30_gap|{cond}|{fam}", lambda: mean(g30))
            put(f"ep30_minus_ep15|{cond}|{fam}", lambda: mean({l: (lambda r, l=l: g30[l](r) - g15[l](r)) for l in SA}))
        # vocabulary size
        g4k = {l: gap("fp32", "C_plus_ne", fam, l) for l in SA}
        for v in ("v1000", "v2000", "vmax"):
            gv = {l: gap(f"fp32/vocab/{v}", "C_plus_ne", fam, l) for l in SA}
            put(f"vocab_gap|{v}|{fam}", lambda: mean(gv))
            put(f"vocab_minus_4k|{v}|{fam}", lambda: mean({l: (lambda r, l=l: gv[l](r) - g4k[l](r)) for l in SA}))
        # embedding size: C+NE padded vs C+NE; released-tokenizer B+ vs padded C+NE
        gpad = {l: gap("fp32/conf_pad", "C_plus_ne", fam, l) for l in SA}
        put(f"pad_minus_cne|{fam}", lambda: mean({l: (lambda r, l=l: gpad[l](r) - g4k[l](r)) for l in SA}))
        gb = {l: gap("fp32", "B_plus", fam, l) for l in SA}
        put(f"b_minus_pad|{fam}", lambda: mean({l: (lambda r, l=l: gb[l](r) - gpad[l](r)) for l in SA}),
            lambda l: (lambda r: gb[l](r) - gpad[l](r)))
    # normalization (Gemma only): B+ vs B+ on NFKC text; NFKC B+ vs padded C+NE (segmentation and vocabulary only)
    gb = {l: gap("fp32", "B_plus", "gemma", l) for l in SA}
    gn = {l: gap("fp32/conf_nfkc", "B_plus", "gemma", l) for l in SA}
    gpad = {l: gap("fp32/conf_pad", "C_plus_ne", "gemma", l) for l in SA}
    put("nfkc_b_minus_b|gemma", lambda: mean({l: (lambda r, l=l: gn[l](r) - gb[l](r)) for l in SA}))
    put("nfkc_b_minus_pad|gemma", lambda: mean({l: (lambda r, l=l: gn[l](r) - gpad[l](r)) for l in SA}),
        lambda l: (lambda r: gn[l](r) - gpad[l](r)))
    # encoders
    for fam in ("xlmr", "muril"):
        for cond in ("A_plus_cg", "B_plus_cg"):
            gm = {l: gap("full", cond, fam, l) for l in SA}
            gbt = {l: gap("fp32/bt", cond, fam, l, en_scope="full") for l in SA}
            gdx = {l: gap("fp32/delex", cond, fam, l) for l in SA}
            put(f"enc_bt_gap|{cond}|{fam}", lambda: mean(gbt))
            put(f"enc_beyond_bt|{cond}|{fam}", lambda: mean({l: (lambda r, l=l: gm[l](r) - gbt[l](r)) for l in SA}))
            put(f"enc_delex|{cond}|{fam}", lambda: mean({l: (lambda r, l=l: gm[l](r) - gdx[l](r)) for l in SA}))
        gc = {l: gap("full", "C_plus_cg", fam, l) for l in SA}
        gcp = {l: gap("fp32/conf_pad", "C_plus_cg", fam, l) for l in SA}
        put(f"enc_pad_minus_c|{fam}", lambda: mean({l: (lambda r, l=l: gcp[l](r) - gc[l](r)) for l in SA}))
    gm = {l: gap("full", "B_plus_cg", "muril", l) for l in SA}
    gn = {l: gap("fp32/conf_nfkc", "B_plus_cg", "muril", l) for l in SA}
    put("nfkc_b_minus_b|muril", lambda: mean({l: (lambda r, l=l: gn[l](r) - gm[l](r)) for l in SA}))

    path = bg.ROOT / "results/cluster/stats" / ("controls.json" if bg.SEED_BOOT else "controls_items.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
