"""Table 3 on the common learning-rate grid, all four models.

Contrasts of the mean English-minus-target Macro-F1 gap over the seven targets, seed-aware paired bootstrap
(B = 5000, intent-stratified test items, seeds resampled per run). Every extended condition selects its learning
rate from {2e-5, 1e-4, 3e-4}.
  ckpt       A+ - B+                      (checkpoint vs random weights, extended schedule)
  short      A - B                        (5 epochs, LR 2e-5)
  logodds    A+ - B+ on logit(accuracy)   (scale check)
  shared     A+ - B+ with one shared rate per condition and model (majority rate; tie -> 1e-4)
  tokenizer  B+ - C+  (decoders: C+ without end token; encoders: C+)
  bt         B+: F1(back-translated English) - F1(target), mean over the seven targets (encoders; decoders
             come from translation_cells_cg and bt_analysis_cg)
Missing runs give null (cell shown as "..."). Output: results/cluster/stats/table3_cg.json and LaTeX tables
paper/submission_v2/tables_sa/summary_cg.tex (main, point estimates and intervals).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402

bg.RUN_SEEDS = (42, 43, 44)
SA, EN = bg.SOUTH_ASIAN, bg.EN
LOCS = [EN, *SA]
FAMS = ("gemma", "qwen", "xlmr", "muril")
DEC = ("gemma", "qwen")
R = bg.ROOT / "results/cluster"


def main_dir(fam: str, cond: str) -> str:
    if cond in ("A", "B"):
        return f"fp32/{cond}" if fam in DEC else f"full/{cond}"
    if cond == "C_plus":
        return "fp32/C_plus_ne" if fam in DEC else "full/C_plus_cg"
    return f"fp32/{cond}_cg" if fam in DEC else f"full/{cond}_cg"


def model_dir(rel: str, loc: str, fam: str) -> Path:
    return R / rel / loc / fam


def selected(d: Path) -> float | None:
    hits = list(d.glob("*/selected_config.json"))
    return float(json.loads(hits[0].read_text(encoding="utf-8"))["learning_rate"]) if hits else None


def preds(d: Path):
    out = []
    for seed in bg.RUN_SEEDS:
        hits = list(d.glob(f"*/final/seed{seed}/test_metrics.json"))
        if not hits:
            return None
        out.append(bg.read(hits[0].parent / "test_predictions.jsonl"))
    return out


def shared_dirs(fam: str, cond: str) -> dict[str, Path] | None:
    """Per-language run directory with one shared rate (majority of common-grid selections; tie -> 1e-4)."""
    rel = main_dir(fam, cond)
    sel = {l: selected(model_dir(rel, l, fam)) for l in LOCS}
    if None in sel.values():
        return None
    top = Counter(sel.values()).most_common()
    shared = 1e-4 if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]
    base = rel.split("/")[1].replace("_cg", "")
    dirs = {}
    for l in LOCS:
        if abs(sel[l] - shared) < 1e-12:
            dirs[l] = model_dir(rel, l, fam)
            continue
        for cand in (R / "fp32shlr" / base / l / fam, R / "fp32" / base / l / fam,
                     R / "cgshlr" / rel.split("/")[1] / l / fam):
            if fam not in DEC and "fp32" in cand.parts[-4]:
                continue  # encoder originals live under full/, never fp32/
            if preds(cand) is not None and selected(cand) is not None and abs(selected(cand) - shared) < 1e-12:
                dirs[l] = cand
                break
        else:
            return None
    return dirs


def main() -> None:
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1203)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    gold = sc.gold
    cache: dict = {}

    def enc_dirs(dirs: dict[str, Path] | None):
        if dirs is None:
            return None
        key = tuple(sorted((l, str(d)) for l, d in dirs.items()))
        if key not in cache:
            p = {l: preds(d) for l, d in dirs.items()}
            cache[key] = None if any(v is None for v in p.values()) else {l: bg.encode_seeds(sc, v) for l, v in p.items()}
        return cache[key]

    def enc(fam, cond):
        return enc_dirs({l: model_dir(main_dir(fam, cond), l, fam) for l in LOCS})

    def f1_gap(e, langs=SA):
        return lambda r: np.mean([bg.seed_mean_f1(sc, e[EN], r) - bg.seed_mean_f1(sc, e[l], r) for l in langs], axis=0)

    def acc(e, r):
        correct = (e == gold).astype(float)
        rows = np.arange(len(gold))[None, :] if r is None else r
        per_seed = np.stack([c[rows].mean(1) * 100 for c in correct])
        if r is not None:
            return (bg._seed_weights(e, per_seed.shape[1]).T * per_seed).sum(0)
        return per_seed.mean(0)

    logit = lambda a: np.log(a / (100.0 - a))

    def lo_gap(e):
        return lambda r: np.mean([logit(acc(e[EN], r)) - logit(acc(e[l], r)) for l in SA], axis=0)

    def diff(a, b):
        if a is None or b is None:
            return None
        return sc.stat(lambda r: a(r) - b(r))

    out: dict = {"rows": {}, "gaps": {}}
    for fam in FAMS:
        A, B, Ap, Bp, Cp = (enc(fam, c) for c in ("A", "B", "A_plus", "B_plus", "C_plus"))
        g = {k: (f1_gap(v) if v is not None else None) for k, v in (("A", A), ("B", B), ("A+", Ap), ("B+", Bp), ("C+", Cp))}
        for k, fn in g.items():
            out["gaps"][f"{fam}|{k}"] = sc.stat(fn) if fn else None
        row = out["rows"]
        row[f"ckpt|{fam}"] = diff(g["A+"], g["B+"])
        row[f"short|{fam}"] = diff(g["A"], g["B"])
        row[f"logodds|{fam}"] = diff(lo_gap(Ap) if Ap else None, lo_gap(Bp) if Bp else None)
        sa, sb = enc_dirs(shared_dirs(fam, "A_plus")), enc_dirs(shared_dirs(fam, "B_plus"))
        row[f"shared|{fam}"] = diff(f1_gap(sa) if sa else None, f1_gap(sb) if sb else None)
        row[f"tokenizer|{fam}"] = diff(g["B+"], g["C+"])
        bt_rel = "fp32/bt/B_plus_cg"
        # decoders: filled in by translation_cells_cg and bt_analysis_cg; computing them here would shift the
        # seed draws of the later models
        bt = None if fam in DEC else enc_dirs({l: model_dir(bt_rel, l, fam) for l in SA})
        if bt is not None and Bp is not None:
            row[f"bt|{fam}"] = sc.stat(lambda r: np.mean(
                [bg.seed_mean_f1(sc, bt[l], r) - bg.seed_mean_f1(sc, Bp[l], r) for l in SA], axis=0))
        else:
            row[f"bt|{fam}"] = None
        print(fam, {k.split("|")[0]: (v["point"] if v else None) for k, v in row.items() if k.endswith(fam)}, flush=True)
    path = R / "stats/table3_cg.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)
    print("wrote", path)


def cell(s) -> str:
    if s is None:
        return "--"
    fmt = lambda x: f"{x:.2f}".replace("-", "$-$")
    txt = f"{fmt(s['point'])} {{\\scriptsize[{fmt(s['lo'])}, {fmt(s['hi'])}]}}"
    return f"\\textbf{{{txt}}}" if s["lo"] > 0 or s["hi"] < 0 else txt


def write_tex(out: dict) -> None:
    labels = [("ckpt", "Checkpoint (A\\textsuperscript{+}$-$B\\textsuperscript{+})"),
              ("short", "\\quad short schedule (A$-$B)"),
              ("logodds", "\\quad log-odds of accuracy"),
              ("shared", "\\quad one shared rate"),
              ("tokenizer", "Tokenizer (B\\textsuperscript{+}$-$C\\textsuperscript{+})"),
              ("bt", "Target vs.\\ BT English (B\\textsuperscript{+})")]
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}lllll@{}}", "\\toprule",
             "Factor (contrast) & Gemma & Qwen3 & XLM-R & MuRIL \\\\", "\\midrule"]
    for key, lab in labels:
        cells = [cell(out["rows"].get(f"{key}|{f}")) for f in FAMS]
        if key == "short":
            cells[3] = "--$^\\dagger$"
        lines.append(" & ".join([lab, *cells]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{Effect of each factor on the mean English-minus-target gap (Macro-F1 points; log-odds for the "
              "accuracy row), with seed-aware 95\\% intervals; bold intervals exclude zero. Positive values mean the first "
              "condition has the larger gap. Extended conditions select the learning rate from "
              "$\\{2\\times10^{-5}, 10^{-4}, 3\\times10^{-4}\\}$. C\\textsuperscript{+}: per-language tokenizer "
              "(decoders without the end token). BT: back-translated English. $^\\dagger$MuRIL does not train under A.}",
              "\\label{tab:summary}", "\\end{table*}"]
    target = bg.ROOT / "paper/submission_v2/tables_sa/summary_cg.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    main()
