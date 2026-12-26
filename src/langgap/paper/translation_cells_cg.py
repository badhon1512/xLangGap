"""Translation cells of Tables 3 and 15 (CPU only, reads results only).

Computes only the missing statistics on the common learning-rate grid, with the same definitions and the same
bootstrap item samples (same Scorer seed) as langgap.stats.table3_cg and table4_cg.py, and merges them into new
files, so every value already reported stays unchanged:
  Table 3, row "Target vs. BT English (B+)": mean over the seven targets of F1(back-translated English) - F1(target).
  Table 15, round-trip rows (B+): F1(English) - F1(round-trip English), and original gap minus round-trip gap.
Outputs: results/cluster/stats/table3_cg_final.json, results/cluster/stats/table4_cg_final.json,
and regenerates paper/submission_v2/tables_sa/summary_cg.tex and localization_cg.tex from them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
TEX = bg.ROOT / "paper/submission_v2/tables_sa"


def scorer(seed_offset: int):
    rng = np.random.default_rng(bg.SEED + seed_offset)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    return bg.Scorer(ids, [ref[i][0] for i in ids], rng)


def encode(sc, dirs):
    p = {l: t3.preds(d) for l, d in dirs.items()}
    missing = [l for l, v in p.items() if v is None]
    assert not missing, (list(dirs.values())[0], missing)
    return {l: bg.encode_seeds(sc, v) for l, v in p.items()}


def main() -> None:
    bg.SEED_BOOT = True
    # ---- Table 3: back-translation row, missing cells only ----
    t3_old = json.loads((R / "stats/table3_cg.json").read_text(encoding="utf-8"))
    sc = scorer(1203)  # same item samples as table3_cg.py
    rows = dict(t3_old["rows"])
    for fam in t3.FAMS:
        if rows.get(f"bt|{fam}") is not None:
            continue
        bp = encode(sc, {l: t3.model_dir(t3.main_dir(fam, "B_plus"), l, fam) for l in SA})
        bt = encode(sc, {l: R / "fp32/bt/B_plus_cg" / l / fam for l in SA})
        rows[f"bt|{fam}"] = sc.stat(lambda r: np.mean(
            [bg.seed_mean_f1(sc, bt[l], r) - bg.seed_mean_f1(sc, bp[l], r) for l in SA], axis=0))
        print("bt", fam, rows[f"bt|{fam}"], flush=True)
    t3_new = dict(t3_old, rows=rows, note="bt cells for the decoders added by translation_cells_cg.py")
    (R / "stats/table3_cg_final.json").write_text(json.dumps(t3_new, indent=1), encoding="utf-8")
    t3.write_tex(t3_new)
    # ---- Table 15: round-trip rows ----
    t4_old = json.loads((R / "stats/table4_cg.json").read_text(encoding="utf-8"))
    sc4 = scorer(1204)  # same item samples as table4_cg.py
    t4 = dict(t4_old)
    for fam in t3.FAMS:
        if t4.get(f"{fam}|rt_gap") is not None:
            continue
        e = encode(sc4, {l: t3.model_dir(t3.main_dir(fam, "B_plus"), l, fam) for l in LOCS})
        rt = encode(sc4, {l: R / "fp32/rt/B_plus_cg" / l / fam for l in SA})
        f1 = lambda enc, r: bg.seed_mean_f1(sc4, enc, r)
        t4[f"{fam}|rt_gap"] = sc4.stat(lambda r: np.mean([f1(e[EN], r) - f1(rt[l], r) for l in SA], axis=0))
        t4[f"{fam}|t_minus_rt"] = sc4.stat(lambda r: np.mean(
            [(f1(e[EN], r) - f1(e[l], r)) - (f1(e[EN], r) - f1(rt[l], r)) for l in SA], axis=0))
        print("rt", fam, t4[f"{fam}|rt_gap"], t4[f"{fam}|t_minus_rt"], flush=True)
    (R / "stats/table4_cg_final.json").write_text(json.dumps(t4, indent=1), encoding="utf-8")
    write_localization(t4)
    print("wrote table3_cg_final.json, table4_cg_final.json and both tables")


def write_localization(d: dict) -> None:
    F, P = ["gemma", "qwen", "xlmr", "muril"], "\\textsuperscript{+}"

    def cell(s):
        if s is None:
            return "--"
        f = lambda x: f"{x:.2f}".replace("-", "$-$")
        t = f"{f(s['point'])} {{\\scriptsize[{f(s['lo'])}, {f(s['hi'])}]}}"
        return f"\\textbf{{{t}}}" if s["lo"] > 0 or s["hi"] < 0 else t
    rows = [(f"Gap on judge-approved items (B{P})", lambda f: d[f"{f}|approved_gap|B_plus"]),
            (f"Excess over random removal (A{P})", lambda f: d[f"{f}|excess|A_plus"]),
            (f"Excess over random removal (B{P})", lambda f: d[f"{f}|excess|B_plus"]),
            (f"English minus round-trip English (B{P})", lambda f: d[f"{f}|rt_gap"]),
            (f"Original gap minus round-trip cost (B{P})", lambda f: d[f"{f}|t_minus_rt"])]
    L = ["\\begin{table*}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}lllll@{}}", "\\toprule", "Comparison & Gemma & Qwen3 & XLM-R & MuRIL \\\\", "\\midrule"]
    L += [" & ".join([lab] + [cell(fn(f)) for f in F]) + " \\\\" for lab, fn in rows]
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Localization contrasts, mean over the seven targets (points). \\emph{Excess}: gap reduction on "
          "judge-approved test items minus the reduction from intent-matched random removal. Approved-item rows have "
          "item-only intervals, round-trip rows seed-aware intervals; bold intervals exclude zero. Round trip: English "
          "translated into each target language and back with NLLB-200.}",
          "\\label{tab:localization-bpw}", "\\end{table*}"]
    (TEX / "localization_cg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
