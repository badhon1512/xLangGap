"""Figure: Indo-Aryan vs. Dravidian gaps across tokenizers, four models, random weights (CPU only, reads results only).

Tokenizers: the model's released tokenizer (B+) and per-language SentencePiece tokenizers learned from the task data
with 1k, 2k, 4k, and the largest vocabulary the training data allow (C+; decoders without the end token). All
extended conditions on the common learning-rate grid, seeds 42-44. Gap = Macro-F1(English) - Macro-F1(target),
mean over seeds; lines show the mean over the Indo-Aryan (Hindi, Bengali, Urdu) and Dravidian (Tamil, Telugu,
Kannada, Malayalam) targets, dots the single languages. Spearman rho with the training type-token ratio is also stored.
Outputs: analysis/southasian_fp32/tokenizer_sweep_cg.json, paper/submission_v2/figures/fig_tokenizer_sweep.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from langgap.paper import fig_complexity as fc  # noqa: E402  (style, Macro-F1, type-token ratios)
from langgap.paper.fig_complexity import plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = fc.ROOT
R = ROOT / "results/cluster"
OUT_JSON = ROOT / "analysis/southasian_fp32/tokenizer_sweep_cg.json"
OUT_FIG = ROOT / "paper/submission_v2/figures/fig_tokenizer_sweep"
EN = "en-US"
IA = ["hi-IN", "bn-BD", "ur-PK"]
DR = ["ta-IN", "te-IN", "kn-IN", "ml-IN"]
MODELS = [("gemma", "Gemma"), ("qwen", "Qwen3"), ("xlmr", "XLM-R"), ("muril", "MuRIL")]
TOKS = [("released", "Released"), ("v1000", "1k"), ("v2000", "2k"), ("v4000", "4k"), ("vmax", "Max")]


def run_dir(fam: str, tok: str) -> Path:
    dec = fam in ("gemma", "qwen")
    if tok == "released":
        return R / ("fp32/B_plus_cg" if dec else "full/B_plus_cg")
    if tok == "v4000":
        return R / ("fp32/C_plus_ne" if dec else "full/C_plus_cg")
    return R / "fp32/vocab" / tok / ("C_plus_ne" if dec else "C_plus_cg")


def seed_f1(d: Path) -> float:
    hits = sorted(d.glob("*/final/seed4[234]/test_predictions.jsonl"))
    assert len(hits) == 3, d
    return float(np.mean([fc.macro_f1(h) for h in hits]))


def main() -> None:
    if OUT_JSON.exists() and "--plot-only" in sys.argv:  # redraw from the saved numbers
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        return plot(data)
    if OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} exists; use --plot-only to redraw")
    ttr = fc.type_token_ratios()
    data: dict = {}
    for fam, _ in MODELS:
        for tok, _ in TOKS:
            base = run_dir(fam, tok)
            en = seed_f1(base / EN / fam)
            gaps = {l: round(en - seed_f1(base / l / fam), 3) for l in IA + DR}
            data[f"{fam}|{tok}"] = {"en_f1": round(en, 2), "gaps": gaps,
                                    "ia": round(float(np.mean([gaps[l] for l in IA])), 3),
                                    "dr": round(float(np.mean([gaps[l] for l in DR])), 3),
                                    "rho_ttr": round(float(spearmanr([ttr[l] for l in IA + DR],
                                                                     [gaps[l] for l in IA + DR])[0]), 3)}
            print(fam, tok, data[f"{fam}|{tok}"]["ia"], data[f"{fam}|{tok}"]["dr"], data[f"{fam}|{tok}"]["rho_ttr"], flush=True)
    OUT_JSON.write_text(json.dumps(data, indent=1), encoding="utf-8")
    plot(data)


def tokens_per_word() -> dict:
    """Tokens per whitespace word: released tokenizers from analysis/southasian/tokens_words.json (test items),
    per-language tokenizers of each size from artifacts/vocab_sweep_fertility.json."""
    rel = json.loads((ROOT / "analysis/southasian/tokens_words.json").read_text(encoding="utf-8"))["fertility"]
    sweep = json.loads((ROOT / "artifacts/vocab_sweep_fertility.json").read_text(encoding="utf-8"))
    size = {"v1000": "1k", "v2000": "2k", "v4000": "4k", "vmax": "max"}
    out = {}
    for fam, _ in MODELS:
        for tok, _ in TOKS:
            for loc in [EN, *IA, *DR]:
                out[fam, tok, loc] = (rel[f"{fam}|{loc}"]["tokens_per_word"] if tok == "released"
                                      else sweep[f"{size[tok]}|{loc}"])
    return out


def plot(data: dict) -> None:
    from matplotlib.ticker import FixedLocator, NullLocator
    tpw = tokens_per_word()
    fig, grid = plt.subplots(2, 4, figsize=(6.3, 3.0), sharex="col", sharey="row", constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.6, 1]})
    xs = np.arange(len(TOKS))
    for col, (fam, name) in enumerate(MODELS):
        ax, bx = grid[0, col], grid[1, col]
        en_f1 = [data[f"{fam}|{tok}"]["en_f1"] for tok, _ in TOKS]
        ax.plot(xs[1:], en_f1[1:], color=fc.C_EN, marker="o", ms=3.5, lw=1.4, ls="--", zorder=3, label="English")
        ax.plot(xs[:1], en_f1[:1], color=fc.C_EN, marker="o", ms=3.5, lw=0, zorder=3)
        for group, color, label in ((IA, fc.C_IA, "Indo-Aryan"), (DR, fc.C_DR, "Dravidian")):
            for i, (tok, _) in enumerate(TOKS):  # target Macro-F1 = English Macro-F1 - gap
                d = data[f"{fam}|{tok}"]
                ys = [d["en_f1"] - d["gaps"][l] for l in group]
                ax.scatter([i + (-0.08 if group is IA else 0.08)] * len(ys), ys, s=6, color=color, alpha=0.35,
                           linewidth=0, zorder=2)
            means = [data[f"{fam}|{tok}"]["en_f1"] - data[f"{fam}|{tok}"]["ia" if group is IA else "dr"] for tok, _ in TOKS]
            ax.plot(xs[1:], means[1:], color=color, marker="o", ms=3.5, lw=1.4, zorder=3, label=label)
            ax.plot(xs[:1], means[:1], color=color, marker="o", ms=3.5, lw=0, zorder=3)  # released: not on the size scale
            fert = [float(np.mean([tpw[fam, tok, l] for l in group])) for tok, _ in TOKS]
            bx.plot(xs[1:], fert[1:], color=color, marker="o", ms=3, lw=1.2, zorder=3)
            bx.plot(xs[:1], fert[:1], color=color, marker="o", ms=3, lw=0, zorder=3)
        en = [tpw[fam, tok, EN] for tok, _ in TOKS]
        bx.plot(xs[1:], en[1:], color=fc.C_EN, marker="o", ms=3, lw=1.2, ls="--", zorder=3)
        bx.plot(xs[:1], en[:1], color=fc.C_EN, marker="o", ms=3, lw=0, zorder=3)
        for a in (ax, bx):
            a.axvspan(-0.5, 0.5, color="#f2f2f2", zorder=0)  # released tokenizer
            a.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
            a.set_axisbelow(True)
            a.set_xlim(-0.5, len(TOKS) - 0.5)
        ax.set_title(name, loc="left", fontsize=8)
        bx.set_yscale("log")
        bx.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
        bx.yaxis.set_minor_locator(NullLocator())
        bx.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        bx.set_xticks(xs, [t for _, t in TOKS], fontsize=6.5)
    grid[0, 0].set_ylabel("Test Macro-F1")
    grid[1, 0].set_ylabel("Tokens per word\n(log scale)")
    h, lab = grid[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
    fig.supxlabel("Tokenizer: released (shaded) or per-language with vocabulary size", fontsize=8)
    fig.savefig(OUT_FIG.with_suffix(".pdf"))
    fig.savefig(OUT_FIG.with_suffix(".png"), dpi=220)
    print("wrote", OUT_FIG.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
