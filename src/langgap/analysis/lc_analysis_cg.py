"""Learning curve on the common learning-rate grid, four models.

Gaps at 25%, 50%, and 100% of the training split for A+ and B+ (Gemma, Qwen3, XLM-R, MuRIL; three seeds), learning
rate selected from the common grid at every size. Same statistics as lc_analysis.py (paired intent-stratified
bootstrap over test items, B = 5000, seeds averaged):
  gap[fam|cond|frac|mean], English and mean target Macro-F1, change[fam|cond|frac-100|mean] (gap at frac minus gap
  at 100%), ckpt[fam|frac|mean] (A+ gap minus B+ gap).
Outputs: results/cluster/stats/learning_curve_cg.json, paper/submission_v2/figures/fig_lc_cg.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.stats import table3_cg as t3  # noqa: E402

R, EN, SA, LOCS = t3.R, t3.EN, t3.SA, t3.LOCS
NAMES = {"gemma": "Gemma", "qwen": "Qwen3", "xlmr": "XLM-R", "muril": "MuRIL"}
FRACS = (25, 50, 100)
OUT = R / "stats/learning_curve_cg.json"


def rel(fam: str, cond: str, frac: int) -> str:
    return t3.main_dir(fam, cond) if frac == 100 else f"fp32/lc{frac}/{cond}_cg"


def main() -> None:
    bg.SEED_BOOT = False
    rng = np.random.default_rng(bg.SEED + 1207)
    ref = bg.read(R / "tfidf/full" / f"word_{EN}.jsonl")
    ids = sorted(ref)
    sc = bg.Scorer(ids, [ref[i][0] for i in ids], rng)
    E = {}
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            for frac in FRACS:
                p = {l: t3.preds(R / rel(fam, cond, frac) / l / fam) for l in LOCS}
                assert all(v is not None for v in p.values()), (fam, cond, frac)
                E[fam, cond, frac] = {l: bg.encode_seeds(sc, v) for l, v in p.items()}

    def f1(k, l, r=None):
        return bg.seed_mean_f1(sc, E[k][l], r)

    def mgap(k, r=None):
        return np.mean([f1(k, EN, r) - f1(k, l, r) for l in SA], axis=0)

    out = {"gap": {}, "f1": {}, "change": {}, "ckpt": {}}
    for fam in t3.FAMS:
        for cond in ("A_plus", "B_plus"):
            for frac in FRACS:
                k = (fam, cond, frac)
                out["gap"][f"{fam}|{cond}|{frac}|mean"] = sc.stat(lambda r, k=k: mgap(k, r))
                out["f1"][f"{fam}|{cond}|{frac}|en"] = round(float(f1(k, EN)[0]), 2)
                out["f1"][f"{fam}|{cond}|{frac}|target_mean"] = round(float(np.mean([f1(k, l)[0] for l in SA])), 2)
                if frac != 100:
                    out["change"][f"{fam}|{cond}|{frac}-100|mean"] = sc.stat(
                        lambda r, k=k: mgap(k, r) - mgap((fam, cond, 100), r))
        for frac in FRACS:
            out["ckpt"][f"{fam}|{frac}|mean"] = sc.stat(
                lambda r, fr=frac: mgap((fam, "A_plus", fr), r) - mgap((fam, "B_plus", fr), r))
        print(fam, {k: v["point"] for k, v in out["gap"].items() if k.startswith(fam)},
              {k: (v["point"], v["lo"], v["hi"]) for k, v in out["change"].items() if k.startswith(fam)},
              {k: (v["point"], v["lo"], v["hi"]) for k, v in out["ckpt"].items() if k.startswith(fam)}, flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)
    figure(out)


def figure(LC: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "serif"})
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.7), sharey=True)
    x = np.array(FRACS)
    for ax, fam in zip(axes, t3.FAMS):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        for cond, label, col, mk, dx in (("A_plus", "A$^{+}$ (checkpoint)", "#257de0", "o", -1.5),
                                         ("B_plus", "B$^{+}$ (random)", "#f47230", "s", 1.5)):
            g = [LC["gap"][f"{fam}|{cond}|{f}|mean"] for f in x]
            pts = np.array([v["point"] for v in g])
            err = np.array([[v["point"] - v["lo"] for v in g], [v["hi"] - v["point"] for v in g]])
            ax.errorbar(x + dx * x / 50, pts, yerr=err, color=col, marker=mk, ms=4, lw=1.4, capsize=0,
                        elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(x, ["25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_title(NAMES[fam], fontsize=8, pad=3)
        ax.set_xlabel("Training data", fontsize=7.5)
    axes[0].set_ylabel("Mean EN $-$ target gap", fontsize=7.5)
    axes[0].set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, handletextpad=0.3,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.6)
    target = bg.ROOT / "paper/submission_v2/figures/fig_lc_cg.pdf"
    fig.savefig(target, bbox_inches="tight", pad_inches=0.02)
    print("wrote", target)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        figure(json.loads(OUT.read_text(encoding="utf-8")))
    else:
        main()
