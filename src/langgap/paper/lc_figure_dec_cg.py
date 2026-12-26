"""Learning-curve figure for the two decoders, from learning_curve_cg.json.

The encoder checkpoint curves are not plotted: 7 of 96 encoder A+ runs at 25%/50% diverge (test Macro-F1 < 1) when
seeds 43/44 reuse the rate selected on seed 42, and MuRIL underfits Kannada at every seed.
Output: paper/submission_v2/figures/fig_lc_dec_cg.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.stats import bootstrap_gaps as bg  # noqa: E402
from langgap.analysis import lc_analysis_cg as lc  # noqa: E402


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    LC = json.loads(lc.OUT.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.75), sharey=True)
    x = np.array(lc.FRACS)
    for ax, fam in zip(axes, ("gemma", "qwen")):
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
        ax.set_title(lc.NAMES[fam], fontsize=8, pad=3)
        ax.set_xlabel("Training data", fontsize=7.5)
    axes[0].set_ylabel("Mean EN $-$ target gap", fontsize=7.5)
    axes[0].set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, handletextpad=0.3,
               bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=0.6)
    target = bg.ROOT / "paper/submission_v2/figures/fig_lc_dec_cg.pdf"
    fig.savefig(target, bbox_inches="tight", pad_inches=0.02)
    print("wrote", target)


if __name__ == "__main__":
    main()
