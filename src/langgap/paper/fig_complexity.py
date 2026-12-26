"""Figure: word-form diversity of a language vs. its English-minus-target gap (CPU only, reads results only).

x: type-token ratio (TTR) of the language's MASSIVE training split (distinct word forms / word tokens), on
   whitespace tokens of normalized text (NFKC, zero-width joiners and Unicode punctuation removed, lowercased).
   MASSIVE gives every language the same 11,514 training items, so the ratios are comparable.
y: Macro-F1(English) - Macro-F1(target) on the test split.

(a) Word and character TF-IDF classifiers, every MASSIVE language written with spaces that has both TF-IDF runs
    (results/cluster/tfidf/all52; Urdu and Telugu from the identical main run results/cluster/tfidf/full).
(b) Per-language tokenizers (C+; decoders without the end token), four models, seven South Asian languages.
(c) Released tokenizers with random weights (B+), same models and languages.
Neural gaps (mean over seeds 42-44, common learning-rate grid) come from
analysis/southasian_fp32/complexity_correlations_cg.json. Trend lines are least-squares fits shown as visual
guides; rho is Spearman's rank correlation (per feature type in (a), per model in (b) and (c)).
Output: paper/submission_v2/figures/fig_complexity.pdf (+ .png preview).
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import re
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from lexicalrichness import LexicalRichness  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

ROOT = REPO_ROOT
DATA = ROOT / "data/raw/massive_full/1.1/data"
TFIDF = ROOT / "results/cluster/tfidf"
GAPS = ROOT / "analysis/southasian_fp32/complexity_correlations_cg.json"
OUT = ROOT / "paper/submission_v2/figures/fig_complexity"

EN = "en-US"
NO_SPACES = {"ja-JP", "zh-CN", "zh-TW", "th-TH", "km-KH", "my-MM"}  # whitespace words are not meaningful
SOUTH_ASIAN = {"ur-PK": "UR", "hi-IN": "HI", "bn-BD": "BN", "te-IN": "TE", "kn-IN": "KN", "ta-IN": "TA", "ml-IN": "ML"}
C_EN, C_IA, C_DR, GOLD, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#1a1a1a", "#5c5c5c"
MODELS = [("gemma", "Gemma", C_EN, "o"), ("qwen", "Qwen3", C_IA, "s"),
          ("xlmr", "XLM-R", C_DR, "^"), ("muril", "MuRIL", GOLD, "D")]
TFIDF_STYLE = [("word", "Word TF-IDF", "#4d4d4d", "#4d4d4d"), ("char", "Character TF-IDF", "#8c8c8c", "white")]

for f in ("times.ttf", "timesbd.ttf", "timesi.ttf"):
    if Path("C:/Windows/Fonts", f).exists():
        font_manager.fontManager.addfont(str(Path("C:/Windows/Fonts", f)))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False})


def normalize(text: str) -> str:
    """NFKC, zero-width (non-)joiners removed, Unicode punctuation (category P) removed, lowercased."""
    text = re.sub("[\u200c\u200d]", "", unicodedata.normalize("NFKC", text))
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("P")).lower()


def type_token_ratios() -> dict[str, float]:
    """TTR of each locale's training split. The lexicalrichness package computes the ratio (Chotlos 1944;
    Templin 1957) on our whitespace tokens; its own tokenizer is not used because it drops Indic vowel signs."""
    out = {}
    for path in sorted(DATA.glob("*.jsonl")):
        loc = path.stem
        if loc in NO_SPACES:
            continue
        train = [normalize(r["utt"]) for r in map(json.loads, path.open(encoding="utf-8")) if r["partition"] == "train"]
        out[loc] = LexicalRichness(" ".join(train), preprocessor=None, tokenizer=str.split).ttr
    return out


def macro_f1(path: Path) -> float:
    """Macro-F1 (percent) over the intents present in the gold labels (scikit-learn)."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    gold = [r["gold_label"] for r in rows]
    pred = [r["predicted_label"] for r in rows]
    return 100 * float(f1_score(gold, pred, labels=sorted(set(gold)), average="macro", zero_division=0))


def tfidf_predictions(feat: str, loc: str) -> Path | None:
    """The 51-locale run, else the main run (identical pipeline; scores agree wherever both exist)."""
    for run in ("all52", "full"):
        path = TFIDF / run / f"{feat}_{loc}.jsonl"
        if path.exists():
            return path
    return None


def trend(ax, x, y, color) -> None:
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(min(x), max(x), 50)
    ax.plot(xs, intercept + slope * xs, color=color, lw=0.9, alpha=0.8, zorder=1)


def panel_tfidf(ax, ttr: dict[str, float], offsets: dict | None = None) -> None:
    locs = [l for l in ttr if l != EN and all(tfidf_predictions(f, l) for f, *_ in TFIDF_STYLE)]
    rhos = []
    for feat, label, edge, face in TFIDF_STYLE:
        en = macro_f1(tfidf_predictions(feat, EN))
        x = [ttr[l] for l in locs]
        y = [en - macro_f1(tfidf_predictions(feat, l)) for l in locs]
        ax.scatter(x, y, s=12, facecolor=face, edgecolor=edge, linewidth=0.7, zorder=3, label=label)
        trend(ax, x, y, edge)
        rhos.append(spearmanr(x, y)[0])
        if feat == "word":
            for l, xi, yi in zip(locs, x, y):
                if l in SOUTH_ASIAN:
                    ax.annotate(SOUTH_ASIAN[l], (xi, yi), xytext=(offsets or {}).get(l, (2, 2)),
                                textcoords="offset points", fontsize=5.5, color=MUTED)
    ax.set_title(f"a  TF-IDF, {len(locs)} languages vs. English", loc="left", fontsize=8)
    ax.text(0.40, 0.98, f"$\\rho$: word {rhos[0]:.2f}, character {rhos[1]:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.5, color=MUTED)
    ax.set_ylabel("Gap: English $-$ target\nMacro-F1 (points)")
    print(f"(a) n={len(locs)}  rho word {rhos[0]:.3f}  char {rhos[1]:.3f}")


def panel_neural(ax, ttr: dict[str, float], gaps: dict, cond: str, title: str) -> None:
    all_x, all_y, rhos = [], [], []
    for fam, name, color, marker in MODELS:
        g = gaps[f"{fam}|{cond}"]
        locs = [l for l in SOUTH_ASIAN if l in g]
        assert len(locs) == len(SOUTH_ASIAN), (fam, cond, locs)
        x, y = [ttr[l] for l in locs], [g[l] for l in locs]
        ax.scatter(x, y, s=13, color=color, marker=marker, edgecolor="white", linewidth=0.3, zorder=3, label=name)
        all_x += x
        all_y += y
        rhos.append(spearmanr(x, y)[0])
    trend(ax, all_x, all_y, INK)
    ax.set_ylim(-2.4, 11)  # room below zero for the language codes and the rho note
    ax.set_title(title, loc="left", fontsize=8)
    ax.text(0.99, 0.21, f"$\\rho$ per model: {min(rhos):.2f} to {max(rhos):.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color=MUTED)
    to_axes = blended_transform_factory(ax.transData, ax.transAxes)
    prev, raised = -1.0, False
    for l in sorted(SOUTH_ASIAN, key=ttr.get):  # stagger codes of languages with nearly equal ratios
        raised = (ttr[l] - prev < 0.012) and not raised
        ax.text(ttr[l], 0.075 if raised else 0.03, SOUTH_ASIAN[l], transform=to_axes, ha="center", va="bottom",
                fontsize=5.5, color=MUTED)
        prev = ttr[l]
    print(f"({cond}) rho per model {[round(r, 3) for r in rhos]}")


def main() -> None:
    ttr = type_token_ratios()
    gaps = json.loads(GAPS.read_text(encoding="utf-8"))["gaps"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.15), constrained_layout=True)
    panel_tfidf(axes[0], ttr)
    panel_neural(axes[1], ttr, gaps, "C+", "b  Tokenizer learned from task data (C$^+$)")
    panel_neural(axes[2], ttr, gaps, "B+", "c  Pretrained released tokenizer (B$^+$)")
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.5, ls=":")
        ax.axvline(ttr[EN], color=C_EN, lw=0.8, ls="--", zorder=1)  # English's own ratio
        ax.text(ttr[EN], 1.0, " EN", transform=blended_transform_factory(ax.transData, ax.transAxes),
                ha="left", va="top", fontsize=6.5, color=C_EN)
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    handles, labels = [], []
    for ax in axes[:2]:
        h, lab = ax.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False, handletextpad=0.2,
               columnspacing=1.2, fontsize=7)
    fig.supxlabel("Type-token ratio of the training split (distinct word forms per word; normalized text)", fontsize=8)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=220)
    print("wrote", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
