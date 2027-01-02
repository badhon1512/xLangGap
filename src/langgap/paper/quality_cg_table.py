"""Clean-minus-control table on the common grid.

Reads results/cluster/stats/quality_cg.json (quality_cg.py). Control variant: "control" (control development set)
for Gemma, Qwen3 and XLM-R; "controlcd" (clean development set) for MuRIL, the only variant run for it.
Writes paper/submission_v2/tables_sa/app_quality_cg.tex and prints summary counts (raw and Holm-corrected).
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

ROOT = REPO_ROOT
SRC = ROOT / "results/cluster/stats/quality_cg.json"
DST = ROOT / "paper/submission_v2/tables_sa/app_quality_cg.tex"
LANGS = ("hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN")
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL$^\\ddagger$"}
CONDS = {"A_plus_cg": "A\\textsuperscript{+}", "B_plus_cg": "B\\textsuperscript{+}", "C_plus_cg": "C\\textsuperscript{+}"}
DIVERGED = {"xlmr|A_plus_cg|hi-IN"}  # one control seed with test Macro-F1 < 1


def kind(fam: str) -> str:
    return "controlcd" if fam == "muril" else "control"


def num(s: dict) -> str:
    t = f"{s['point']:.1f}".replace("-", "$-$")
    return f"\\textbf{{{t}}}" if s["lo"] > 0 or s["hi"] < 0 else t


def p2(s: dict) -> float:
    return min(1.0, 2 * min(s["p_le_0"], 1 - s["p_le_0"]))


def holm(items: dict, stat: str) -> list:
    ps = sorted((p2(v[stat]), k) for k, v in items.items())
    out, run, m = [], 0.0, len(ps)
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (m - i) * p))
        if run < 0.05:
            out.append(k)
    return out


def main() -> None:
    R = json.loads(SRC.read_text(encoding="utf-8"))["results"]
    sel = {k: v for k, v in R.items() if k.endswith("|" + kind(k.split("|")[0]))}
    rows = []
    for fam in NAMES:
        for j, (cond, lab) in enumerate(CONDS.items()):
            cells = []
            for l in LANGS:
                v = sel.get(f"{fam}|{cond}|{l}|{kind(fam)}")
                if v is None:
                    cells.append("--")
                    continue
                c = f"{num(v['target_change'])} / {num(v['gap_change'])}"
                cells.append(c + ("$^\\dagger$" if f"{fam}|{cond}|{l}" in DIVERGED else ""))
            rows.append(f"{NAMES[fam] if j == 0 else ''} & {lab} & " + " & ".join(cells) + " \\\\")
        rows.append("\\addlinespace[2pt]")
    rows.pop()
    gap = [v["gap_change"] for v in sel.values()]
    raw = sum(s["lo"] > 0 or s["hi"] < 0 for s in gap)
    raw_neg = sum(s["hi"] < 0 for s in gap)
    hg = holm(sel, "gap_change")
    alt = R["xlmr|A_plus_cg|hi-IN|controlcd"]  # same cell with the control selected on the clean development set: no diverged seed
    alt_cell = f"{num(alt['target_change'])} / {num(alt['gap_change'])}"
    t = "\n".join([
        "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}llccccccc@{}}", "\\toprule",
        "Model & Cond. & Hindi & Bengali & Urdu & Tamil & Telugu & Kannada & Malayalam \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}",
        "\\caption{Clean minus size-matched control training on the common learning-rate grid, scored on the clean "
        "test items: change in the target language's Macro-F1 / change in the English-minus-target gap (percentage "
        "points; three seeds; item-only intervals). Bold: the 95\\% paired bootstrap interval excludes zero. --: not run "
        "(Urdu and Kannada clean and control sets differ in only 4.5\\% and 6.3\\% of training items, so only "
        "C\\textsuperscript{+} was trained). $^\\dagger$One control seed diverged (test Macro-F1 below 1); with the "
        f"control selected on the clean development set, where no seed diverged for this cell, the changes are {alt_cell}. "
        "$^\\ddagger$Control selected on the clean development set, the only control variant trained for MuRIL; for "
        "XLM-R, which has both variants, they give similar changes except where a seed diverged.}",
        "\\label{tab:quality-detail}"])
    DST.write_text(t + "\n", encoding="utf-8")
    print(f"comparisons {len(sel)}; gap changes with interval excluding zero {raw} ({raw_neg} narrowing); "
          f"Holm-significant {len(hg)}: " + ", ".join(f"{k} {sel[k]['gap_change']['point']}" for k in hg))
    print("wrote", DST)


if __name__ == "__main__":
    main()
