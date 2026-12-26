"""Back-translation analysis on the common learning-rate grid, four models (CPU only, reads results only).

Same definitions as langgap.analysis.bt_analysis, with seed-aware intervals (B = 5000, intent-stratified items):
for model in {Gemma, Qwen3, XLM-R, MuRIL}, condition in {A+, B+}, and test items in {all, judge-approved}:
  EN-target  = F1(English) - F1(target)                     (the usual gap)
  EN-BT      = F1(English) - F1(back-translated English)    (target data translated back with NLLB-200)
  BT-target  = F1(BT English) - F1(target)                  (= EN-target - EN-BT)
For B+ and all items, also the round trip (English -> target -> English): EN-RT, and BT-RT = EN-BT - EN-RT,
and the share EN-RT / EN-BT. Means over the seven targets.
This one computation is the source of both the back-translation appendix table and Table 3's back-translation row
(B+, all items, BT-target), so the two always agree.
Outputs: results/cluster/stats/bt_analysis_cg.json, paper/submission_v2/tables_sa/bt_cg.tex;
also updates the bt cells of results/cluster/stats/table3_cg_final.json and regenerates summary_cg.tex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

SA, EN, LOCS, R = t3.SA, t3.EN, t3.LOCS, t3.R
OUT = R / "stats/bt_analysis_cg.json"
TEX = bg.ROOT / "paper/submission_v2/tables_sa"
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    bg.SEED_BOOT = True
    rng = np.random.default_rng(bg.SEED + 1210)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    subsets = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    idx = {i: k for k, i in enumerate(ids)}
    keep = {}
    for l in SA:
        m = np.zeros(len(ids), bool)
        m[[idx[i] for i in subsets[l]["strict"] if i in idx]] = True
        keep[l] = m

    def enc(dirs):
        p = {l: t3.preds(d) for l, d in dirs.items()}
        assert all(v is not None for v in p.values()), list(dirs.values())[0]
        return {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    out: dict = {}
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            M = enc({l: t3.model_dir(t3.main_dir(fam, cond), l, fam) for l in LOCS})
            Bt = enc({l: R / f"fp32/bt/{cond}_cg" / l / fam for l in SA})
            for subset in ("all", "approved"):
                k = (lambda l: None) if subset == "all" else (lambda l: keep[l])
                f1 = lambda e, l, r: bg.seed_mean_f1(sc, e, r, k(l))
                orig = lambda l, r: f1(M[EN], l, r) - f1(M[l], l, r)
                back = lambda l, r: f1(M[EN], l, r) - f1(Bt[l], l, r)
                mean = lambda fn: (lambda r: np.mean([fn(l, r) for l in SA], axis=0))
                res = {"en_target": sc.stat(mean(orig)), "en_bt": sc.stat(mean(back)),
                       "bt_target": sc.stat(mean(lambda l, r: orig(l, r) - back(l, r)))}
                if cond == "B_plus" and subset == "all":
                    Rt = enc({l: R / "fp32/rt/B_plus_cg" / l / fam for l in SA})
                    rt = lambda l, r: f1(M[EN], l, r) - f1(Rt[l], l, r)
                    res["en_rt"] = sc.stat(mean(rt))
                    res["bt_rt"] = sc.stat(mean(lambda l, r: back(l, r) - rt(l, r)))
                    res["share_rt_of_bt"] = round(res["en_rt"]["point"] / res["en_bt"]["point"], 3)
                out[f"{fam}|{cond}|{subset}"] = res
                print(fam, cond, subset, {kk: (v["point"] if isinstance(v, dict) else v) for kk, v in res.items()},
                      flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_tex(out)
    # Table 3's back-translation row comes from this computation (B+, all items, BT - target)
    p3 = R / "stats/table3_cg_final.json"
    t3d = json.loads(p3.read_text(encoding="utf-8"))
    for fam in t3.FAMS:
        t3d["rows"][f"bt|{fam}"] = out[f"{fam}|B_plus|all"]["bt_target"]
    t3d["note"] = "bt row taken from bt_analysis_cg.json (B+, all items, BT - target)"
    p3.write_text(json.dumps(t3d, indent=1), encoding="utf-8")
    t3.write_tex(t3d)
    print("wrote", OUT)


def write_tex(out: dict) -> None:
    f = lambda x: f"{x:.2f}".replace("-", "$-$")

    def ci(s):
        t = f"{f(s['point'])} [{f(s['lo'])}, {f(s['hi'])}]"
        return f"\\textbf{{{t}}}" if s["lo"] > 0 or s["hi"] < 0 else t
    L = ["\\begin{table*}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}llrrlrrl@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{All test items} & \\multicolumn{3}{c}{Judge-approved items} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Model & Cond. & EN$-$target & EN$-$BT & BT$-$target & EN$-$target & EN$-$BT & BT$-$target \\\\", "\\midrule"]
    for fam in t3.FAMS:
        for i, (cond, lab) in enumerate((("A_plus", "A\\textsuperscript{+}"), ("B_plus", "B\\textsuperscript{+}"))):
            a, b = out[f"{fam}|{cond}|all"], out[f"{fam}|{cond}|approved"]
            L.append(" & ".join([NAMES[fam] if i == 0 else "", lab, f(a["en_target"]["point"]), f(a["en_bt"]["point"]),
                                 ci(a["bt_target"]), f(b["en_target"]["point"]), f(b["en_bt"]["point"]),
                                 ci(b["bt_target"])]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Back-translated English still trails original English. EN$-$target: the usual gap; EN$-$BT: original "
          "English minus English back-translated from the target language (same items, labels, and protocol); "
          "BT$-$target: back-translated English minus the target language, which mixes language and translation "
          "effects. Means over the seven languages, three seeds, seed-aware 95\\% intervals; bold intervals exclude zero.}",
          "\\label{tab:bt}", "\\end{table*}"]
    (TEX / "bt_cg.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", TEX / "bt_cg.tex")


if __name__ == "__main__":
    main()
