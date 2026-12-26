"""Test-side judge filter on the final runs, four models, all seven languages.

Full-data models (A, A+, B+, C+ as in Table 3; MuRIL under A excluded) scored on test subsets of the same resample:
  strict  items all three judges approve (intent ok, grammar >= 3, spelling == 2)
  random  the same number of items per intent removed at random (R_MASKS masks in the bootstrap, R_POINT for points)
  intent  only items failing the intent judgment removed
drop = gap(all) - gap(subset); excess = drop(strict) - drop(random). Item-only intervals (B = 5000), seeds averaged.
Same procedure as bootstrap_gaps.testside / table4_cg.py, but every language uses every setting.
Outputs: results/cluster/stats/testside_cg.json, paper/submission_v2/tables_sa/quality_testside_cg.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
CONDS = ("A", "A_plus", "B_plus", "C_plus")
ORDER = ("hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN")
NAME = {"hi-IN": "Hindi", "bn-BD": "Bengali", "ur-PK": "Urdu", "ta-IN": "Tamil", "te-IN": "Telugu",
        "kn-IN": "Kannada", "ml-IN": "Malayalam"}


_STATE: dict = {}


def _setup() -> None:
    """Identical in every worker: fixed seeds give the same bootstrap samples and removal masks."""
    bg.SEED_BOOT = False
    rng = np.random.default_rng(bg.SEED + 1213)
    mask_rng = np.random.default_rng(bg.SEED + 1214)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    subsets = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    masks = {}
    for loc in SA:
        strict = np.array([i in set(subsets[loc]["strict"]) for i in ids])
        intent = np.array([i in set(subsets[loc]["intent_ok"]) for i in ids])

        def rand_mask(strict=strict):
            m = np.zeros(len(ids), bool)
            for c in range(sc.k):
                rows = np.flatnonzero(sc.gold == c)
                m[mask_rng.choice(rows, int(strict[rows].sum()), replace=False)] = True
            return m
        masks[loc] = (strict, intent, [rand_mask() for _ in range(bg.R_MASKS)], [rand_mask() for _ in range(bg.R_POINT)])
    _STATE.update(sc=sc, masks=masks)


def _one(setting: tuple[str, str]) -> dict:
    fam, cond = setting
    sc, masks = _STATE["sc"], _STATE["masks"]
    p = {l: t3.preds(t3.model_dir(t3.main_dir(fam, cond), l, fam)) for l in LOCS}
    assert all(v is not None for v in p.values()), (fam, cond)
    e = {l: bg.encode_seeds(sc, v) for l, v in p.items()}
    res = {}
    for loc in SA:
        strict, intent, rm, rp = masks[loc]

        def gap(rows, keep=None, loc=loc):
            return bg.seed_mean_f1(sc, e[EN], rows, keep) - bg.seed_mean_f1(sc, e[loc], rows, keep)
        ga_p = gap(None)[0]
        gs_p, gs_b = gap(None, strict)[0], gap(sc.samples, strict)
        gi_p = gap(None, intent)[0]
        gr_p = float(np.mean([gap(None, m)[0] for m in rp]))
        gr_b = np.mean([gap(sc.samples, m) for m in rm], axis=0)
        res[f"{fam}|{cond}|{loc}"] = {
            "drop_strict": round(float(ga_p - gs_p), 3), "drop_random": round(float(ga_p - gr_p), 3),
            "drop_intent": round(float(ga_p - gi_p), 3), "excess": bg._stat(gr_p - gs_p, gr_b - gs_b)}
    print("done", fam, cond, flush=True)
    return res


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(f, c) for f in t3.FAMS for c in CONDS if not (f == "muril" and c == "A")]
    settings = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_setup) as pool:
        for r in pool.map(_one, jobs):
            settings.update(r)
    _setup()
    masks = _STATE["masks"]
    out = {"settings": settings, "languages": {}}
    for loc in SA:
        v = [s for k, s in settings.items() if k.endswith("|" + loc)]
        out["languages"][loc] = {
            "n": len(v), "flagged_pct": round(100 * (1 - masks[loc][0].mean())),
            "strict": float(np.mean([s["drop_strict"] for s in v])), "random": float(np.mean([s["drop_random"] for s in v])),
            "excess": float(np.mean([s["excess"]["point"] for s in v])),
            "sig": sum(s["excess"]["lo"] > 0 for s in v), "intent": float(np.mean([s["drop_intent"] for s in v]))}
    allv = list(settings.values())
    out["overall"] = {"settings": len(allv), "shrinks": sum(s["drop_strict"] > 0 for s in allv),
                      "mean_drop_strict": round(float(np.mean([s["drop_strict"] for s in allv])), 2),
                      "excess_sig": sum(s["excess"]["lo"] > 0 for s in allv)}
    (R / "stats/testside_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out["overall"])

    def f(x):
        return f"{x:.1f}".replace("-", "$-$") if round(x, 1) != 0 else "0.0"
    rows = [f"{NAME[l]} & {out['languages'][l]['flagged_pct']} & {out['languages'][l]['n']} & "
            f"{f(out['languages'][l]['strict'])} & {f(out['languages'][l]['random'])} & {f(out['languages'][l]['excess'])} & "
            f"{out['languages'][l]['sig']} & {f(out['languages'][l]['intent'])} \\\\" for l in ORDER]
    t = "\n".join([
        "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2.3pt}", "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule", "Language & Flag.\\,\\% & $n$ & Strict & Random & Excess & Sig. & Intent \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}",
        "\\caption{Scoring the full-data models only on judge-approved test items lowers the gap more than removing "
        "random items. Gap reduction in points, mean over $n$ settings (four models under A, A\\textsuperscript{+}, "
        "B\\textsuperscript{+}, and C\\textsuperscript{+}; MuRIL under A excluded). \\emph{Strict}: approved items only; "
        "\\emph{Random}: the same number of items per intent removed at random (200 draws); \\emph{Excess}: strict minus "
        "random, with the number of settings whose interval is above zero (\\emph{Sig.}); \\emph{Intent}: only items "
        "failing the intent judgment removed. Training-side results are in Appendix~\\ref{app:quality-detail}.}",
        "\\label{tab:quality}"])
    dst = bg.ROOT / "paper/submission_v2/tables_sa/quality_testside_cg.tex"
    dst.write_text(t + "\n", encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
