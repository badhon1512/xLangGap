"""Language order across settings without MuRIL under A, four models, common learning-rate grid (CPU only, reads results only).

Settings: four models x six conditions (A, A+, B, B+, C, C+) = 24; gaps are the seed-mean point estimates from
results/cluster/stats/appendix_d_cg.json. For each setting the seven targets are ranked by gap (1 = smallest).
Reports mean ranks (all, checkpoint A/A+, random weights B/B+/C/C+), the mean gap, Kendall's W over several setting
groups, how often each language is smallest/largest, and how often the Dravidian mean exceeds the Indo-Aryan mean.
Language properties: share of test word tokens unseen in training (analysis/southasian/tokens_words.json) and share
of flagged test items (1 - strict/all, results/cluster/stats/test_subsets.json).
Outputs: results/cluster/stats/ranking_cg_nomurilA.json, paper/submission_v2/tables_sa/ranking_cg_nomurilA.tex
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = REPO_ROOT
R = ROOT / "results/cluster"
OUT = R / "stats/ranking_cg_nomurilA.json"
TEX = ROOT / "paper/submission_v2/tables_sa/ranking_cg_nomurilA.tex"
LANGS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
NAMES = {"hi-IN": "Hindi", "bn-BD": "Bengali", "ur-PK": "Urdu", "ta-IN": "Tamil", "te-IN": "Telugu",
         "kn-IN": "Kannada", "ml-IN": "Malayalam"}
IA, DR = LANGS[:3], LANGS[3:]
FAMS = ["gemma", "qwen", "xlmr", "muril"]
CONDS = ["A", "A_plus", "B", "B_plus", "C", "C_plus"]


def kendall_w(ranks: np.ndarray) -> float:
    m, n = ranks.shape
    s = float(((ranks.sum(0) - m * (n + 1) / 2) ** 2).sum())
    return 12 * s / (m ** 2 * (n ** 3 - n))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    gaps = json.loads((R / "stats/appendix_d_cg.json").read_text(encoding="utf-8"))["gap"]
    settings = [(f, c) for f in FAMS for c in CONDS if (f, c) != ("muril", "A")]  # MuRIL under A does not train
    G = {s: np.array([gaps[f"{s[0]}|{s[1]}|{l}"]["point"] for l in LANGS]) for s in settings}
    rank = {s: rankdata(G[s]) for s in settings}
    groups = {"all": settings, "ckpt": [s for s in settings if s[1] in ("A", "A_plus")],
              "rand": [s for s in settings if s[1] not in ("A", "A_plus")],
              "all_but_muril_A": [s for s in settings if s != ("muril", "A")],
              "per_language_tokenizer": [s for s in settings if s[1] in ("C", "C_plus")]}
    out: dict = {"W": {k: round(kendall_w(np.stack([rank[s] for s in v])), 3) for k, v in groups.items()},
                 "n_settings": {k: len(v) for k, v in groups.items()}}
    out["mean_rank"] = {g: {l: round(float(np.mean([rank[s][i] for s in groups[g]])), 2) for i, l in enumerate(LANGS)}
                        for g in ("all", "ckpt", "rand")}
    out["mean_gap"] = {l: round(float(np.mean([G[s][i] for s in settings])), 2) for i, l in enumerate(LANGS)}
    out["smallest"] = {l: int(sum(np.argmin(G[s]) == i for s in settings)) for i, l in enumerate(LANGS)}
    out["largest"] = {l: int(sum(np.argmax(G[s]) == i for s in settings)) for i, l in enumerate(LANGS)}
    dr_gt_ia = {f"{s[0]}|{s[1]}": bool(G[s][3:].mean() > G[s][:3].mean()) for s in settings}
    out["dr_gt_ia"] = {"count": sum(dr_gt_ia.values()), "of": len(settings),
                       "exceptions": [k for k, v in dr_gt_ia.items() if not v]}
    out["ia_dr_means"] = {f"{s[0]}|{s[1]}": [round(float(G[s][:3].mean()), 2), round(float(G[s][3:].mean()), 2)]
                          for s in settings}
    ws = json.loads((ROOT / "analysis/southasian/tokens_words.json").read_text(encoding="utf-8"))["word_stats"]
    sub = json.loads((R / "stats/test_subsets.json").read_text(encoding="utf-8"))
    n_test = 2974
    out["unseen_pct"] = {l: ws[l]["test_oov_token_rate"] for l in LANGS}
    out["flagged_pct"] = {l: round(100 * (1 - len(sub[l]["strict"]) / n_test), 1) for l in LANGS}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("W", "smallest", "largest", "dr_gt_ia")}, indent=1))
    order = sorted(LANGS, key=lambda l: out["mean_rank"]["all"][l])
    L = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Mean rank} & Mean & Unseen & Flagged \\\\", "\\cmidrule(lr){2-4}",
         "Language & All & Ckpt. & Rand. & gap & tok.\\ \\% & test \\% \\\\", "\\midrule"]
    for l in order:
        L.append(f"{NAMES[l]} & {out['mean_rank']['all'][l]:.2f} & {out['mean_rank']['ckpt'][l]:.2f} & "
                 f"{out['mean_rank']['rand'][l]:.2f} & {out['mean_gap'][l]:.2f} & {out['unseen_pct'][l]:.2f} & "
                 f"{out['flagged_pct'][l]:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Languages keep a partly consistent order across settings. Mean rank of each language's gap "
          "(1 = smallest) over the 23 informative model and condition settings (MuRIL under A, which does not train, excluded), the 7 checkpoint settings (A, A\\textsuperscript{+}), "
          "and the 16 random-weight settings; mean gap over all settings; share of test word tokens unseen in the "
          "training split; share of flagged test items.}",
          "\\label{tab:ranking}", "\\end{table}"]
    TEX.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, TEX)


if __name__ == "__main__":
    main()
