"""Per-language contrasts between conditions, four models, common learning-rate grid (CPU only).

For each model and contrast X - Y (A+ - B+, B+ - C+, A+ - C+, A - A+, B - B+, C - C+) and each target language:
the difference between the two English-minus-target Macro-F1 gaps on the same test items, with
  - item-only paired, intent-stratified bootstrap intervals (5,000 replicates; seeds averaged), and
  - seed-aware intervals (seeds also resampled).
Holm's correction is applied within each contrast over the 28 language-level tests (four models, seven languages),
with two-sided bootstrap p-values from the item-only replicates. MuRIL under A does not train, so contrasts
involving its A runs are reported but excluded from the counts. Decoders' C and C+ use the per-language tokenizer
without the end token. Outputs: results/cluster/stats/contrasts_cg.json,
paper/submission_v2/tables_sa/contrasts_cg.tex, paper/submission_v2/tables_sa/sig_counts_cg.tex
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
ORDER = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
CONTRASTS = [("A_plus", "B_plus"), ("B_plus", "C_plus"), ("A_plus", "C_plus"), ("A", "A_plus"), ("B", "B_plus"),
             ("C", "C_plus")]
LAB = {"A": "A", "A_plus": "A\\textsuperscript{+}", "B": "B", "B_plus": "B\\textsuperscript{+}", "C": "C",
       "C_plus": "C\\textsuperscript{+}"}
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}
OUT = R / "stats/contrasts_cg.json"
TEX = bg.ROOT / "paper/submission_v2/tables_sa"


def holm(pvals: list[float]) -> list[bool]:
    order = np.argsort(pvals)
    m, reject, ok = len(pvals), [False] * len(pvals), True
    for rank, i in enumerate(order):
        ok = ok and pvals[i] <= 0.05 / (m - rank)
        reject[i] = ok
    return reject


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    rng = np.random.default_rng(bg.SEED + 1207)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    enc = {}
    for fam in t3.FAMS:
        for cond in LAB:
            p = {l: t3.preds(t3.model_dir(ad.run_dir(fam, cond), l, fam)) for l in LOCS}
            assert all(v is not None for v in p.values()), (fam, cond)
            enc[fam, cond] = {l: bg.encode_seeds(sc, v) for l, v in p.items()}
    gap = lambda fam, cond, l, r: bg.seed_mean_f1(sc, enc[fam, cond][EN], r) - bg.seed_mean_f1(sc, enc[fam, cond][l], r)
    out: dict = {"item": {}, "seed": {}, "holm": {}, "counts": {}}
    for x, y in CONTRASTS:
        for mode in ("item", "seed"):
            bg.SEED_BOOT = mode == "seed"
            for fam in t3.FAMS:
                for l in ORDER:
                    out[mode][f"{fam}|{x}-{y}|{l}"] = sc.stat(lambda r, l=l: gap(fam, x, l, r) - gap(fam, y, l, r))
                if mode == "item":
                    out[mode][f"{fam}|{x}-{y}|mean"] = sc.stat(
                        lambda r: np.mean([gap(fam, x, l, r) - gap(fam, y, l, r) for l in ORDER], axis=0))
        bg.SEED_BOOT = False
        keys = [f"{fam}|{x}-{y}|{l}" for fam in t3.FAMS for l in ORDER
                if not (fam == "muril" and "A" in (x, y))]
        sig = lambda s: s["lo"] > 0 or s["hi"] < 0
        pv = [2 * min(out["item"][k]["p_le_0"], 1 - out["item"][k]["p_le_0"]) for k in keys]
        rej = holm(pv)
        out["holm"].update({k: r for k, r in zip(keys, rej)})
        out["counts"][f"{x}-{y}"] = {"tests": len(keys), "item": sum(sig(out["item"][k]) for k in keys),
                                     "holm": sum(rej), "seed": sum(sig(out["seed"][k]) for k in keys)}
        print(x, y, out["counts"][f"{x}-{y}"], flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)
    print("wrote", OUT)


def write_tex(out: dict) -> None:
    f = lambda v: f"{v:.1f}".replace("-", "$-$")
    L = ["\\begin{table*}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4.2pt}",
         "\\begin{tabular}{@{}llrrrrrrrl@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{Indo-Aryan} & \\multicolumn{4}{c}{Dravidian} & \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}",
         "Model & Difference & HI & BN & UR & TA & TE & KN & ML & Mean [95\\% CI] \\\\", "\\midrule"]
    for fam in t3.FAMS:
        for i, (x, y) in enumerate(CONTRASTS):
            dag = "$^\\dagger$" if fam == "muril" and "A" in (x, y) else ""
            cells = [NAMES[fam] if i == 0 else "", f"{LAB[x]} $-$ {LAB[y]}{dag}"]
            for l in ORDER:
                s = out["item"][f"{fam}|{x}-{y}|{l}"]
                txt = f(s["point"])
                cells.append(f"\\textbf{{{txt}}}" if s["lo"] > 0 or s["hi"] < 0 else txt)
            m = out["item"][f"{fam}|{x}-{y}|mean"]
            mt = f"{f(m['point'])} {{\\tiny[{f(m['lo'])}, {f(m['hi'])}]}}"
            cells.append(f"\\textbf{{{mt}}}" if m["lo"] > 0 or m["hi"] < 0 else mt)
            L.append(" & ".join(cells) + " \\\\")
        L.append("\\addlinespace[2pt]")
    L[-1:] = ["\\bottomrule", "\\end{tabular}",
              "\\caption{Per-language differences between the gaps of two conditions on the same test items (points). "
              "Positive values mean the first condition has the larger gap. \\emph{Mean}: average over the seven "
              "languages with its 95\\% paired test-item interval; Table~\\ref{tab:summary} adds seed variation, so a mean can be bold here but not there. Bold: "
              "interval excludes zero. $^\\dagger$MuRIL does not train under A.}",
              "\\label{tab:contrasts}", "\\end{table*}"]
    (TEX / "contrasts_cg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    S = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
         "Contrast (language level) & Signif. & Holm & Seed-aware \\\\", "\\midrule"]
    for x, y in CONTRASTS:
        c = out["counts"][f"{x}-{y}"]
        S.append(f"{LAB[x]} $-$ {LAB[y]} (of {c['tests']}) & {c['item']} & {c['holm']} & {c['seed']} \\\\")
    S += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Number of significant language-level differences (four models, seven languages; MuRIL's A "
          "contrasts excluded) with item-only intervals (\\emph{Signif.}), after Holm's correction within each "
          "contrast, and with the seed-aware bootstrap.}",
          "\\label{tab:sigcounts}", "\\end{table}"]
    (TEX / "sig_counts_cg.tex").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("wrote", TEX / "contrasts_cg.tex", TEX / "sig_counts_cg.tex")


if __name__ == "__main__":
    main()
