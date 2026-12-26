"""Appendix D tables on the common learning-rate grid, all four models (CPU only, reads results only).

1. Per-language English-minus-target Macro-F1 gaps with 95% item-only paired, intent-stratified bootstrap
   intervals (5,000 replicates), mean over seeds 42-44.
2. Test Macro-F1 per language, mean over seeds with the standard deviation over seeds.
3. Intent accuracy (English and target mean) under A+ and B+, for the text.
Conditions A, B, C (five epochs) and A+, B+, C+ (extended, common grid). The decoders' C and C+ use the
per-language tokenizer without the appended end token (C_ne, C_plus_ne), as in Figure 2 and Table 3.
Outputs: results/cluster/stats/appendix_d_cg.json, paper/submission_v2/tables_sa/all_gaps_cg.tex,
paper/submission_v2/tables_sa/scores_cg.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
ORDER = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]  # table column order
CONDS = [("A", "A"), ("A_plus", "A\\textsuperscript{+}"), ("B", "B"), ("B_plus", "B\\textsuperscript{+}"),
         ("C", "C"), ("C_plus", "C\\textsuperscript{+}")]
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}
TEX = bg.ROOT / "paper/submission_v2/tables_sa"
OUT = R / "stats/appendix_d_cg.json"


def run_dir(fam: str, cond: str) -> str:
    if cond == "C":  # five-epoch C (fixed rate): decoders without the end token, encoders in full/
        return "fp32/C_ne" if fam in t3.DEC else "full/C"
    return t3.main_dir(fam, cond)


def main() -> None:
    bg.SEED_BOOT = False  # per-language intervals resample test items only
    rng = np.random.default_rng(bg.SEED + 1206)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold
    out: dict = {"gap": {}, "f1": {}, "acc": {}}
    for fam in t3.FAMS:
        for cond, _ in CONDS:
            rel = run_dir(fam, cond)
            p = {l: t3.preds(t3.model_dir(rel, l, fam)) for l in LOCS}
            if any(v is None for v in p.values()):
                print("missing", fam, cond, [l for l, v in p.items() if v is None], flush=True)
                continue
            e = {l: bg.encode_seeds(sc, v) for l, v in p.items()}
            for l in LOCS:
                per_seed = [float(sc.macro_f1(s, None)[0]) for s in e[l]]
                out["f1"][f"{fam}|{cond}|{l}"] = {"mean": round(float(np.mean(per_seed)), 2),
                                                  "sd": round(float(np.std(per_seed, ddof=1)), 2)}
            for l in SA:
                out["gap"][f"{fam}|{cond}|{l}"] = sc.stat(
                    lambda r, l=l: bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r))
            acc = {l: float(np.mean([(s == gold).mean() * 100 for s in e[l]])) for l in LOCS}
            out["acc"][f"{fam}|{cond}"] = {"en": round(acc[EN], 2), "tgt": round(float(np.mean([acc[l] for l in SA])), 2)}
            print(fam, cond, "EN", out["f1"][f"{fam}|{cond}|{EN}"]["mean"],
                  "mean gap", round(float(np.mean([out["gap"][f"{fam}|{cond}|{l}"]["point"] for l in SA])), 2), flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)
    print("wrote", OUT)


def write_tex(out: dict) -> None:
    f1 = lambda x: f"{x:.1f}"
    head = "Model & Cond. & EN F1 & Hindi & Bengali & Urdu & Tamil & Telugu & Kannada & Malayalam \\\\"
    L = ["\\begin{table*}[!htbp]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.2pt}",
         "\\begin{tabular}{@{}llrlllllll@{}}", "\\toprule", head, "\\midrule"]
    for fam in t3.FAMS:
        first = True
        for cond, lab in CONDS:
            if f"{fam}|{cond}|{EN}" not in out["f1"]:
                continue
            cells = [NAMES[fam] if first else "", lab + ("$^\\dagger$" if fam == "muril" and cond == "A" else ""),
                     f1(out["f1"][f"{fam}|{cond}|{EN}"]["mean"])]
            for l in ORDER:
                g = out["gap"][f"{fam}|{cond}|{l}"]
                cells.append(f"{f1(g['point'])} {{\\scriptsize[{f1(g['lo'])}, {f1(g['hi'])}]}}".replace("-", "$-$"))
            L.append(" & ".join(cells) + " \\\\")
            first = False
        L.append("\\addlinespace[2pt]")
    L[-1:] = ["\\bottomrule", "\\end{tabular}",
              "\\caption{All full-data English-minus-target Macro-F1 gaps with 95\\% paired, intent-stratified bootstrap "
              "intervals over test items (5,000 resamples), mean over seeds 42 to 44. Extended conditions select the "
              "learning rate from $\\{2\\times10^{-5}, 10^{-4}, 3\\times10^{-4}\\}$; the decoders' C and C\\textsuperscript{+} "
              "use the per-language tokenizer without the end token. $^\\dagger$MuRIL does not train under A.}",
              "\\label{tab:all-gaps}", "\\end{table*}"]
    (TEX / "all_gaps_cg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    S = ["\\begin{table*}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4.5pt}",
         "\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
         "Model & Cond. & EN & HI & BN & UR & TA & TE & KN & ML \\\\", "\\midrule"]
    for fam in t3.FAMS:
        first = True
        for cond, lab in CONDS:
            if f"{fam}|{cond}|{EN}" not in out["f1"]:
                continue
            cells = [NAMES[fam] if first else "", lab + ("$^\\dagger$" if fam == "muril" and cond == "A" else "")]
            for l in [EN, *ORDER]:
                v = out["f1"][f"{fam}|{cond}|{l}"]
                cells.append(f"{v['mean']:.1f}\\,{{\\tiny$\\pm${v['sd']:.1f}}}")
            S.append(" & ".join(cells) + " \\\\")
            first = False
        S.append("\\addlinespace[2pt]")
    S[-1:] = ["\\bottomrule", "\\end{tabular}",
              "\\caption{Test Macro-F1 on the full MASSIVE splits, mean over seeds 42 to 44 with the standard deviation "
              "over seeds. Conditions as in Table~\\ref{tab:all-gaps}. $^\\dagger$MuRIL does not train under A.}",
              "\\label{tab:scores}", "\\end{table*}"]
    (TEX / "scores_cg.tex").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("wrote", TEX / "all_gaps_cg.tex", TEX / "scores_cg.tex")


if __name__ == "__main__":
    main()
