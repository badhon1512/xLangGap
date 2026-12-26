"""Main checkpoint-shift figure.
(a) Mean English-minus-target Macro-F1 gap from random weights (B+) and from the checkpoint (A+), four models,
    seed-aware 95% intervals (table3_cg_final.json).
(b) Per-language checkpoint shift (A+ gap - B+ gap), seed-aware 95% intervals; filled markers survive Holm's
    correction over the 28 language-level tests with seed-aware p-values (decomposition_cg.json review_checks).
Output: paper/submission_v2/figures/fig_ckpt_shift_cg.pdf"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

import numpy as np

from langgap.paper import sa_style as m  # noqa: E402
plt = m.plt
ROOT = REPO_ROOT
S = ROOT / "results/cluster/stats"
T3 = json.loads((S / "table3_cg_final.json").read_text(encoding="utf-8"))["gaps"]
C = json.loads((S / "contrasts_cg.json").read_text(encoding="utf-8"))
SURV = set(json.loads((S / "decomposition_cg.json").read_text(encoding="utf-8"))["review_checks"]["seed_aware_holm"]["survivors"])
MOD = [("gemma", "Gemma-3-270M", "#257de0", "o"), ("qwen", "Qwen3-0.6B", "#f47230", "s"),
       ("xlmr", "XLM-R", "#00b894", "^"), ("muril", "MuRIL", "#f2a600", "D")]

fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.1), gridspec_kw={"width_ratios": [1, 2.6]})
m.style(a)
for i, (fam, name, col, mk) in enumerate(MOD):
    for dx, cond, fill in ((-0.15, "B+", False), (0.15, "A+", True)):
        s = T3[f"{fam}|{cond}"]
        a.errorbar(i + dx, s["point"], yerr=[[s["point"] - s["lo"]], [s["hi"] - s["point"]]], fmt=mk, ms=4.2,
                   color=col, ecolor=col, elinewidth=1, capsize=0, mfc=col if fill else "white", mew=1, zorder=3)
a.set_xticks(range(4), ["Gemma", "Qwen3", "XLM-R", "MuRIL"])
a.set_ylim(0, 10.5)
a.set_ylabel("EN $-$ target Macro-F1 (pts)")
a.set_title("a  Mean gap", loc="left", fontsize=7.6, pad=3)

m.style(b)
x = np.arange(len(m.LANGS))
off = np.linspace(-0.27, 0.27, 4)
for (fam, name, col, mk), dx in zip(MOD, off):
    keys = [f"{fam}|A_plus-B_plus|{l}" for l in m.LANGS]
    pt = np.array([C["seed"][k]["point"] for k in keys])
    err = np.array([[C["seed"][k]["point"] - C["seed"][k]["lo"] for k in keys],
                    [C["seed"][k]["hi"] - C["seed"][k]["point"] for k in keys]])
    holm = [k in SURV for k in keys]
    b.errorbar(x + dx, pt, yerr=err, fmt="none", ecolor=col, elinewidth=1, capsize=0, zorder=2)
    for xi, yi, h in zip(x + dx, pt, holm):
        b.plot(xi, yi, mk, ms=4.2, color=col, mfc=col if h else "white", mew=1, zorder=3)
    b.plot([], [], mk, ms=4.2, color=col, mfc=col, label=name)
b.axhline(0, color=m.INK2, linewidth=0.7, zorder=1)
b.axvline(2.5, color=m.GRID, linewidth=0.8, zorder=0)
b.set_xticks(x, [m.LNAME[l] for l in m.LANGS])
b.set_ylim(-8, 8)
b.set_ylabel("Checkpoint shift (pts)")
b.text(1, 7.7, "Indo-Aryan", ha="center", va="top", fontsize=6.8, color=m.INK2)
b.text(4.5, 7.7, "Dravidian", ha="center", va="top", fontsize=6.8, color=m.INK2)
b.set_title("b  Checkpoint shift by language", loc="left", fontsize=7.6, pad=3)
b.legend(loc="lower left", ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.9, fontsize=6.8)
fig.tight_layout(w_pad=1.0)
out = ROOT / "paper/submission_v2/figures/fig_ckpt_shift_cg"
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
print("wrote", out.with_suffix(".pdf"))
