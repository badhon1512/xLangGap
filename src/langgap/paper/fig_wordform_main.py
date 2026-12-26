"""Main-text figure: word-form diversity and the English gap (CPU only, reads results only).

(a) TF-IDF feature sweep on the seven targets: mean gap on test items whose target utterance contains a word form
    unseen in training vs. the other items (analysis/southasian_fp32/word_char_mechanism.json).
(b) Word and character TF-IDF, 40 MASSIVE languages: gap vs. training type-token ratio (as fig_complexity (a)).
(c) Seven South Asian targets: gap vs. type-token ratio, mean over the four random-weight models, with per-language
    tokenizers (C+, 4k) and with the released tokenizers (B+).
(d) Test Macro-F1 of English, the Indo-Aryan and the Dravidian targets, mean over the four random-weight models, for
    the released tokenizer and per-language vocabularies of 1k, 2k, 4k, and the maximum size.
Inputs: analysis/southasian_fp32/complexity_correlations_cg.json, analysis/southasian_fp32/tokenizer_sweep_cg.json.
Output: paper/submission_v2/figures/fig_wordform_main.pdf (+ .png preview).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.paper import fig_complexity as fc  # noqa: E402
from langgap.paper.fig_complexity import plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = fc.ROOT
OUT = ROOT / "paper/submission_v2/figures/fig_wordform_main"
FAMS = ["gemma", "qwen", "xlmr", "muril"]
IA = ["hi-IN", "bn-BD", "ur-PK"]
DR = ["ta-IN", "te-IN", "kn-IN", "ml-IN"]
TOKS = [("released", "Released"), ("v1000", "1k"), ("v2000", "2k"), ("v4000", "4k"), ("vmax", "Max")]


def main() -> None:
    ttr = fc.type_token_ratios()
    gaps = json.loads((ROOT / "analysis/southasian_fp32/complexity_correlations_cg.json").read_text(encoding="utf-8"))["gaps"]
    sweep = json.loads((ROOT / "analysis/southasian_fp32/tokenizer_sweep_cg.json").read_text(encoding="utf-8"))
    sweep_tf = json.loads((ROOT / "analysis/southasian_fp32/word_char_mechanism.json").read_text(encoding="utf-8"))["sweep"]
    fig, grid = plt.subplots(2, 2, figsize=(6.3, 3.6), constrained_layout=True)
    axes4 = grid.ravel()
    sx = axes4[0]
    feats = [("word_1", "W1"), ("word_1_2", "W1-2"), ("char_1_2", "C1-2"), ("char_2_4", "C2-4"), ("char_3_5", "C3-5"),
             ("char_5_8", "C5-8"), ("word_plus_char", "W+C")]
    xs_f = np.arange(len(feats))
    for key, label, face in (("unseen", "Items with unseen words", fc.INK), ("seen", "Other items", "white")):
        ys = [sweep_tf[k][key]["point"] for k, _ in feats]
        sx.plot(xs_f, ys, color=fc.INK if key == "unseen" else "#8c8c8c", lw=0.8, zorder=2)
        sx.scatter(xs_f, ys, s=14, facecolor=face, edgecolor=fc.INK, linewidth=0.8, zorder=3, label=label)
    sx.axvspan(1.5, 5.5, color="#f2f2f2", zorder=0)  # character features
    sx.axhline(0, color=fc.MUTED, lw=0.5, ls=":")
    sx.set_xticks(xs_f, ["Word 1", "Word 1-2", "Char 1-2", "Char 2-4", "Char 3-5", "Char 5-8", "Word+char"], fontsize=6)
    sx.set_xlim(-0.5, len(feats) - 0.5)
    sx.set_title("a  TF-IDF features", loc="left", fontsize=8)
    sx.set_ylabel("Gap: English $-$ target\nMacro-F1 (points)")
    sx.legend(loc="upper right", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
    sx.set_xlabel("TF-IDF features (character features shaded)")
    axes = axes4[1:]

    # (b) TF-IDF across languages
    fc.panel_tfidf(axes[0], ttr, offsets={"ur-PK": (-4, 5), "hi-IN": (-2, 6), "bn-BD": (5, -6), "te-IN": (-13, 3),
                                          "kn-IN": (5, -7), "ta-IN": (-4, 5), "ml-IN": (4, 3)})
    axes[0].set_title("b  TF-IDF, 45 languages", loc="left", fontsize=8)
    axes[0].set_xlabel("Type-token ratio (training)")
    axes[0].set_ylabel("")

    # (b) per-language vs released tokenizer, mean over the four models
    ax = axes[1]
    for cond, label, face in (("C+", "Per-language tokenizer", fc.INK), ("B+", "Released tokenizer", "white")):
        x = [ttr[l] for l in fc.SOUTH_ASIAN]
        y = [float(np.mean([gaps[f"{f}|{cond}"][l] for f in FAMS])) for l in fc.SOUTH_ASIAN]
        ax.scatter(x, y, s=16, facecolor=face, edgecolor=fc.INK, linewidth=0.8, zorder=3,
                   label=f"{label} ($\\rho$={spearmanr(x, y)[0]:.2f})")
        fc.trend(ax, x, y, fc.INK if cond == "C+" else "#8c8c8c")
        if cond == "C+":
            for l, xi, yi in zip(fc.SOUTH_ASIAN, x, y):
                off = {"ur-PK": (5, -2), "hi-IN": (5, -4), "bn-BD": (5, -4), "te-IN": (-14, 2), "kn-IN": (5, -4),
                       "ta-IN": (-6, 7), "ml-IN": (-4, 7)}[l]
                ax.annotate(fc.SOUTH_ASIAN[l], (xi, yi), xytext=off, textcoords="offset points", fontsize=6,
                            color=fc.MUTED)
    ax.set_title("c  Random weights, 7 targets", loc="left", fontsize=8)
    ax.set_xlabel("Type-token ratio (training)")
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.1)
    ax.set_ylim(3.5, 8)
    ax.set_ylabel("Gap: English $-$ target\nMacro-F1 (points)")

    # (c) vocabulary size: Macro-F1, mean over the four models
    cx = axes[2]
    xs = np.arange(len(TOKS))
    en = [float(np.mean([sweep[f"{f}|{t}"]["en_f1"] for f in FAMS])) for t, _ in TOKS]
    lines = [("English", fc.C_EN, "--", en)]
    for group, name, color in ((IA, "Indo-Aryan", fc.C_IA), (DR, "Dravidian", fc.C_DR)):
        key = "ia" if group is IA else "dr"
        lines.append((name, color, "-", [float(np.mean([sweep[f"{f}|{t}"]["en_f1"] - sweep[f"{f}|{t}"][key]
                                                        for f in FAMS])) for t, _ in TOKS]))
    for name, color, ls, ys in lines:
        cx.plot(xs[1:], ys[1:], color=color, ls=ls, marker="o", ms=3.5, lw=1.4, zorder=3, label=name)
        cx.plot(xs[:1], ys[:1], color=color, marker="o", ms=3.5, lw=0, zorder=3)
    cx.axvspan(-0.5, 0.5, color="#f2f2f2", zorder=0)
    cx.set_xticks(xs, [t for _, t in TOKS], fontsize=7)
    cx.set_xlim(-0.5, len(TOKS) - 0.5)
    cx.set_title("d  Vocabulary size", loc="left", fontsize=8)
    cx.set_xlabel("Tokenizer (released shaded)")
    cx.set_ylabel("Test Macro-F1")
    cx.legend(loc="center", bbox_to_anchor=(0.55, 0.62), frameon=False, fontsize=6.5, ncol=3, handletextpad=0.2,
              columnspacing=0.8)
    cx.yaxis.set_major_locator(MultipleLocator(2))

    for a in axes[:2]:  # English's own ratio
        a.axvline(ttr[fc.EN], color=fc.C_EN, lw=0.8, ls="--", zorder=1)
        a.text(ttr[fc.EN], 1.0, " EN", transform=blended_transform_factory(a.transData, a.transAxes),
               ha="left", va="top", fontsize=6.5, color=fc.C_EN)
    axes[0].yaxis.set_major_locator(MultipleLocator(2))
    axes[1].yaxis.set_major_locator(MultipleLocator(1))
    for a in axes4:
        a.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        a.set_axisbelow(True)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.29, 0.92), frameon=False, fontsize=6, handletextpad=0.2,
                   borderaxespad=0.1)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=220)
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
