"""Table 2 on the common learning-rate grid, all four models.

Rows: for each model, B+ (per-language selection), B+ with one shared rate, B+ trained for 30 epochs; word and
character TF-IDF; A+ for each model. Columns: English test Macro-F1, mean target Macro-F1, mean English-minus-target
gap with seed-aware 95% interval (item-only for the single TF-IDF fit). Runs that are not finished give "...".
Output: results/cluster/stats/table2_cg.json, paper/submission_v2/tables_sa/learners_cg.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}


# 30-epoch B+ cells scored in this pass; the other models' cells are added by table2_ep30_merge. The seed-aware
# bootstrap shares one random stream, so this order fixes the published intervals.
EP30_FIRST_PASS = ("gemma",)

def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1202)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)

    def encode(dirs):
        if dirs is None:
            return None
        p = {l: t3.preds(d) for l, d in dirs.items()}
        return None if any(v is None for v in p.values()) else {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def summary(e):
        if e is None:
            return None
        en = float(bg.seed_mean_f1(sc, e[EN], None)[0])
        tgt = float(np.mean([bg.seed_mean_f1(sc, e[l], None)[0] for l in SA]))
        gap = sc.stat(lambda r: np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in SA], axis=0))
        return {"en": round(en, 2), "tgt": round(tgt, 2), "gap": gap}

    out = {}
    for fam in t3.FAMS:
        out[f"{fam}|B_plus"] = summary(encode({l: t3.model_dir(t3.main_dir(fam, "B_plus"), l, fam) for l in LOCS}))
        out[f"{fam}|B_plus_shared"] = summary(encode(t3.shared_dirs(fam, "B_plus")))
        out[f"{fam}|B_plus_ep30"] = (summary(encode({l: R / "fp32/ep30/B_plus_cg" / l / fam for l in LOCS}))
                                     if fam in EP30_FIRST_PASS else None)
        out[f"{fam}|A_plus"] = summary(encode({l: t3.model_dir(t3.main_dir(fam, "A_plus"), l, fam) for l in LOCS}))
        print(fam, {k: (v["gap"]["point"] if v else None) for k, v in out.items() if k.startswith(fam)}, flush=True)
    for feat in ("word", "char"):
        e = {l: bg.encode_seeds(sc, [bg.read(R / "tfidf/full" / f"{feat}_{l}.jsonl")]) for l in LOCS}
        out[f"tfidf_{feat}"] = summary(e)
    path = R / "stats/table2_cg.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)
    print("wrote", path)


def fmt(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def row(label: str, s, extra: list | None = None) -> str:
    """Learner row: EN, Tgt., gap [CI]; for B+ rows also the shared-rate and 30-epoch gaps (point estimates)."""
    cells = ["--"] * 3 if s is None else [f"{s['en']:.1f}", f"{s['tgt']:.1f}",
                                               f"{fmt(s['gap']['point'])} [{fmt(s['gap']['lo'])}, {fmt(s['gap']['hi'])}]"]
    if extra is not None:
        cells += [fmt(e["gap"]["point"]) if e else "--" for e in extra]
    else:
        cells += ["", ""]
    return " & ".join([label, *cells]) + " \\\\"


def write_tex(out: dict) -> None:
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{@{}lrrlrr@{}}", "\\toprule",
         "Learner & EN & Tgt. & Gap [95\\% CI] & Shared & 30 ep. \\\\", "\\midrule",
         "\\multicolumn{6}{@{}l}{\\emph{Without pretrained weights}} \\\\"]
    for fam in t3.FAMS:
        L.append(row(f"{NAMES[fam]} B\\textsuperscript{{+}}", out[f"{fam}|B_plus"],
                     [out[f"{fam}|B_plus_shared"], out[f"{fam}|B_plus_ep30"]]))
    L.append(row("Word TF-IDF", out["tfidf_word"]))
    L.append(row("Char.\\ TF-IDF", out["tfidf_char"]))
    L += ["\\addlinespace[2pt]", "\\multicolumn{6}{@{}l}{\\emph{From released checkpoints}} \\\\"]
    for fam in t3.FAMS:
        L.append(row(f"{NAMES[fam]} A\\textsuperscript{{+}}", out[f"{fam}|A_plus"]))
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{English leads for every learner shown; with character 1--2-grams its lead is not detectable (Appendix Table~\\ref{tab:tfidf-sweep}). Test Macro-F1 for English and the mean of the seven targets, and the "
          "mean gap with its 95\\% interval (seed-aware; item-only for TF-IDF). Neural learners: extended schedule, "
          "learning rate selected from $\\{2\\times10^{-5}, 10^{-4}, 3\\times10^{-4}\\}$, three seeds. \\emph{Shared}: "
          "gap with one learning rate for all languages; \\emph{30 ep.}: gap after 30 epochs "
          "(blank: not run; Appendices~\\ref{app:repro} and~\\ref{app:robust}).}",
          "\\label{tab:core}", "\\end{table}"]
    target = bg.ROOT / "paper/submission_v2/tables_sa/learners_cg.tex"
    target.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    if "--tex-only" in sys.argv:  # rebuild the LaTeX table from the saved JSON, no recomputation
        write_tex(json.loads((R / "stats/table2_cg.json").read_text(encoding="utf-8")))
    else:
        main()
