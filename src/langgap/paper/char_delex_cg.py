"""Character-tokenizer and delexicalization tables on the common learning-rate grid, four models.

Character tokenizer (random weights, start and end tokens): per-language character tokenizers vs the 4k per-language
tokenizers (C+). Decoders: fp32/C_char_plus_cg vs fp32/C_plus_cg; encoders: full/C_char_plus vs full/C_plus_cg
(the encoder grids are the common grid).
Delexicalization: A+ and B+ on the original data vs on data with every annotated slot value replaced by a typed
placeholder (fp32/delex/<cond>_cg).
Mean English-minus-target gaps over the seven languages, differences with seed-aware 95% intervals (B = 5000).
Outputs: results/cluster/stats/char_delex_cg.json, paper/submission_v2/tables_sa/char_cg.tex,
paper/submission_v2/tables_sa/delex_cg.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS, DEC = t3.R, t3.EN, t3.SA, t3.LOCS, t3.DEC
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}
TEX = bg.ROOT / "paper/submission_v2/tables_sa"


def fmt(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def ci(s: dict) -> str:
    txt = f"{fmt(s['point'])} [{fmt(s['lo'])}, {fmt(s['hi'])}]"
    return f"\\textbf{{{txt}}}" if s["lo"] > 0 or s["hi"] < 0 else txt


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1206)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def enc(rel, fam):
        p = {l: t3.preds(R / rel / l / fam) for l in LOCS}
        assert all(v is not None for v in p.values()), (rel, fam)
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def f1(e, l, r=None):
        return bg.seed_mean_f1(sc, e[l], r)

    def gap(e, r=None):
        return np.mean([f1(e, EN, r) - f1(e, l, r) for l in SA], axis=0)

    out = {"char": {}, "delex": {}}
    for fam in t3.FAMS:
        k4 = enc("fp32/C_plus_cg" if fam in DEC else t3.main_dir(fam, "C_plus"), fam)
        ch = enc("fp32/C_char_plus_cg" if fam in DEC else "full/C_char_plus", fam)
        out["char"][fam] = {"gap_4k": round(float(gap(k4)[0]), 2), "gap_char": round(float(gap(ch)[0]), 2),
                            "diff": sc.stat(lambda r: gap(ch, r) - gap(k4, r)),
                            "d_en": round(float(f1(ch, EN)[0] - f1(k4, EN)[0]), 2),
                            "d_tgt": round(float(np.mean([f1(ch, l)[0] - f1(k4, l)[0] for l in SA])), 2)}
        print("char", fam, out["char"][fam], flush=True)
        for cond in ("A_plus", "B_plus"):
            o = enc(t3.main_dir(fam, cond), fam)
            d = enc(f"fp32/delex/{cond}_cg", fam)
            out["delex"][f"{fam}|{cond}"] = {"gap_orig": round(float(gap(o)[0]), 2),
                                             "gap_delex": round(float(gap(d)[0]), 2),
                                             "diff": sc.stat(lambda r: gap(o, r) - gap(d, r))}
            print("delex", fam, cond, out["delex"][f"{fam}|{cond}"], flush=True)
    (R / "stats/char_delex_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)


def write_tex(out: dict) -> None:
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2.0pt}",
         "\\begin{tabular}{@{}lrrlrr@{}}", "\\toprule",
         " & \\multicolumn{2}{c}{Mean gap} & & \\multicolumn{2}{c}{$\\Delta$ F1} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}",
         "Model & 4k & Char & Char $-$ 4k & EN & Targets \\\\", "\\midrule"]
    for fam in t3.FAMS:
        c = out["char"][fam]
        L.append(f"{NAMES[fam]} & {c['gap_4k']:.2f} & {c['gap_char']:.2f} & {ci(c['diff'])} & {fmt(c['d_en'])} & "
                 f"{fmt(c['d_tgt'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Character-level tokenizers. Random-weight models with per-language character tokenizers "
          "(293 to 365 entries) against the 4k per-language tokenizers (C\\textsuperscript{+}$_{\\mathrm{EOS}}$), both with start and "
          "end tokens, common learning-rate grid. Mean gap over the seven languages; difference with seed-aware 95\\% "
          "interval (bold: excludes zero); change in English and mean target Macro-F1.}",
          "\\label{tab:char}", "\\end{table}"]
    (TEX / "char_cg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    D = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}llrrl@{}}", "\\toprule",
         "Model & Cond. & Original & Delex. & Original $-$ Delex. \\\\", "\\midrule"]
    for fam in t3.FAMS:
        for i, cond in enumerate(("A_plus", "B_plus")):
            d = out["delex"][f"{fam}|{cond}"]
            lab = cond[0] + "\\textsuperscript{+}"
            D.append(f"{NAMES[fam] if i == 0 else ''} & {lab} & {d['gap_orig']:.2f} & {d['gap_delex']:.2f} & "
                     f"{ci(d['diff'])} \\\\")
    D += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Mean English-minus-target gaps on the original data and with every annotated slot value replaced "
          "by a typed placeholder in all languages (common learning-rate grid, three seeds). Seed-aware 95\\% "
          "intervals; bold: excludes zero.}",
          "\\label{tab:delex}", "\\end{table}"]
    (TEX / "delex_cg.tex").write_text("\n".join(D) + "\n", encoding="utf-8")
    print("wrote char_cg.tex, delex_cg.tex, char_delex_cg.json")


if __name__ == "__main__":
    main()
