"""TF-IDF gap vs. word-form diversity across all MASSIVE languages written with spaces.

All 45 non-English MASSIVE languages with whitespace words (TF-IDF runs from run_tfidf_grid). Same definitions as
fig_complexity.py:
  rho        Spearman between the training type-token ratio and the English-minus-target Macro-F1 gap
  ci         95% percentile interval over 10,000 bootstrap resamples of languages
  equal      rho with the ratio computed on the first N training tokens of every language (N = smallest total)
  families   rho within the Indo-European languages and within the rest
  char_beat  languages whose character-feature gap is below zero (rounded to 0.1), and ties (0.0)
Output: analysis/southasian_fp32/tfidf45_robustness.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from lexicalrichness import LexicalRichness
from scipy.stats import spearmanr

from langgap.paper import fig_complexity as fc  # noqa: E402

IE = {"af-ZA", "bn-BD", "ca-ES", "cy-GB", "da-DK", "de-DE", "el-GR", "es-ES", "fa-IR", "fr-FR", "hi-IN", "hy-AM",
      "is-IS", "it-IT", "lv-LV", "nb-NO", "nl-NL", "pl-PL", "pt-PT", "ro-RO", "ru-RU", "sl-SL", "sq-AL", "sv-SE",
      "ur-PK"}
OUT = fc.ROOT / "analysis/southasian_fp32/tfidf45_robustness.json"


def train_tokens(loc: str) -> list[str]:
    rows = map(json.loads, (fc.DATA / f"{loc}.jsonl").open(encoding="utf-8"))
    return " ".join(fc.normalize(r["utt"]) for r in rows if r["partition"] == "train").split()


def main() -> None:
    ttr = fc.type_token_ratios()
    locs = [l for l in ttr if l != fc.EN and all(fc.tfidf_predictions(f, l) for f in ("word", "char"))]
    toks = {l: train_tokens(l) for l in [*locs, fc.EN]}
    n_eq = min(len(t) for t in toks.values())
    ttr_eq = {l: LexicalRichness(" ".join(t[:n_eq]), preprocessor=None, tokenizer=str.split).ttr for l, t in toks.items()}
    rng = np.random.default_rng(20261225)
    out = {"n": len(locs), "N_equal": n_eq, "languages": locs}
    for feat in ("word", "char"):
        en = fc.macro_f1(fc.tfidf_predictions(feat, fc.EN))
        gap = {l: en - fc.macro_f1(fc.tfidf_predictions(feat, l)) for l in locs}
        x, y = np.array([ttr[l] for l in locs]), np.array([gap[l] for l in locs])
        boots = []
        for _ in range(10000):
            i = rng.integers(0, len(locs), len(locs))
            if len(set(i)) > 2:
                boots.append(spearmanr(x[i], y[i])[0])
        ie = [l for l in locs if l in IE]
        oth = [l for l in locs if l not in IE]
        res = {"rho": round(float(spearmanr(x, y)[0]), 3),
               "ci": [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
               "rho_equal_length": round(float(spearmanr([ttr_eq[l] for l in locs], y)[0]), 3),
               "rho_indo_european": [round(float(spearmanr([ttr[l] for l in ie], [gap[l] for l in ie])[0]), 3), len(ie)],
               "rho_other_families": [round(float(spearmanr([ttr[l] for l in oth], [gap[l] for l in oth])[0]), 3), len(oth)],
               "gaps": {l: round(gap[l], 2) for l in locs}}
        if feat == "char":
            res["beat_english"] = sorted(l for l in locs if round(gap[l], 1) < 0)
            res["tie_english"] = sorted(l for l in locs if round(gap[l], 1) == 0)
        out[feat] = res
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "languages" else len(v)) for k, v in out.items()
                      if k not in ("word", "char")}, indent=1))
    for feat in ("word", "char"):
        print(feat, {k: v for k, v in out[feat].items() if k != "gaps"})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
