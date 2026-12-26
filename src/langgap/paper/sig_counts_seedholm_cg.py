"""Table 6 with a seed-aware Holm column (CPU only, no new scoring).
Reads results/cluster/stats/contrasts_cg.json; Holm within each contrast over the same language-level tests as
contrasts_cg.py, but with two-sided p-values from the seed-aware replicates.
Outputs: results/cluster/stats/sig_counts_seedholm_cg.json, paper/submission_v2/tables_sa/sig_counts_cg_v2.tex"""

from langgap.paths import REPO_ROOT
import json
import sys
from pathlib import Path

from langgap.paper.contrasts_cg import CONTRASTS, LAB, ORDER, holm  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

ROOT = REPO_ROOT
c = json.loads((ROOT / "results/cluster/stats/contrasts_cg.json").read_text(encoding="utf-8"))
res, rows = {}, []
for x, y in CONTRASTS:
    keys = [f"{fam}|{x}-{y}|{l}" for fam in t3.FAMS for l in ORDER if not (fam == "muril" and "A" in (x, y))]
    pv = [2 * min(c["seed"][k]["p_le_0"], 1 - c["seed"][k]["p_le_0"]) for k in keys]
    rej = holm(pv)
    n = c["counts"][f"{x}-{y}"]
    res[f"{x}-{y}"] = {**n, "seed_holm": int(sum(rej)), "seed_holm_survivors": [k for k, r in zip(keys, rej) if r]}
    rows.append(f"{LAB[x]} $-$ {LAB[y]} (of {n['tests']}) & {n['item']} & {n['holm']} & {n['seed']} & {sum(rej)} \\\\")
(ROOT / "results/cluster/stats/sig_counts_seedholm_cg.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
T = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lrrrr@{}}",
     "\\toprule", " & \\multicolumn{2}{c}{Item-only} & \\multicolumn{2}{c}{Seed-aware} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}", "Contrast (language level) & Signif. & Holm & Signif. & Holm \\\\", "\\midrule",
     *rows, "\\bottomrule", "\\end{tabular}",
     "\\caption{Number of significant language-level differences (four models, seven languages; MuRIL's A contrasts "
     "excluded), with item-only and with seed-aware bootstrap intervals, before and after Holm's correction within "
     "each contrast. The primary per-language analysis is the seed-aware Holm count for A\\textsuperscript{+} $-$ "
     "B\\textsuperscript{+}.}", "\\label{tab:sigcounts}", "\\end{table}"]
(ROOT / "paper/submission_v2/tables_sa/sig_counts_cg_v2.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
for k, v in res.items():
    print(k, {a: v[a] for a in ("tests", "item", "holm", "seed", "seed_holm")})
