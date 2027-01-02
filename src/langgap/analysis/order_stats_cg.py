"""Tokenization and language-order correlations on the common grid (CPU only).

Gaps are the per-language point estimates in analysis/southasian_fp32/complexity_correlations_cg.json
(common learning-rate grid, C+ without the end token). Token statistics come from
analysis/southasian/tokens_words.json and flagged shares from analysis/southasian/strict_failure_rates.json.

  tokens_fig             gap vs target/English tokens-per-word ratio, pooled over the four models under B+
                         (released tokenizer) and C+ (per-language tokenizer), raw and centered within language
  rho_meangap_fertility  mean gap over all 23 settings (MuRIL A excluded) vs each tokenizer's tokens per word
  rho_extgap_*           mean extended-schedule gap (A+, B+, C+) vs word statistics and flagged share
  rho_meangap_*          the same with the mean gap over all 23 settings
  rho_owngap_fertility   mean gap over the settings that use a tokenizer vs that tokenizer's tokens per word
  rho_model_mean_ttr     gap averaged over the four models vs type-token ratio, B+ and C+

Writes analysis/southasian_fp32/order_stats_cg.json.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from langgap.paths import REPO_ROOT

L = ["hi-IN", "bn-BD", "ur-PK", "ml-IN", "kn-IN", "te-IN", "ta-IN"]
MODELS = ["gemma", "qwen", "xlmr", "muril"]


def main() -> None:
    f = REPO_ROOT / "analysis/southasian_fp32"
    gaps = json.loads((f / "complexity_correlations_cg.json").read_text())["gaps"]
    tw = json.loads((REPO_ROOT / "analysis/southasian/tokens_words.json").read_text())
    fail = json.loads((REPO_ROOT / "analysis/southasian/strict_failure_rates.json").read_text())["strict_test_failure_rate"]

    def g(m: str, c: str) -> np.ndarray:
        return np.array([gaps[f"{m}|{c}"][l] for l in L])

    out: dict = {}
    fert = tw["fertility"]

    xs, ys, langs = [], [], []
    for m in MODELS:
        for c, t in (("B+", m), ("C+", "controlled")):
            en = fert[f"{t}|en-US"]["tokens_per_word"]
            gm = g(m, c)
            for i, l in enumerate(L):
                xs.append(fert[f"{t}|{l}"]["tokens_per_word"] / en)
                ys.append(gm[i])
                langs.append(l)
    xs, ys = np.array(xs), np.array(ys)
    r, p = spearmanr(xs, ys)
    xc, yc = xs.copy(), ys.copy()
    for l in L:
        idx = [i for i, ll in enumerate(langs) if ll == l]
        xc[idx] -= xs[idx].mean()
        yc[idx] -= ys[idx].mean()
    rc, pc = spearmanr(xc, yc)
    out["tokens_fig"] = {"rho": round(float(r), 2), "p": round(float(p), 3),
                         "rho_centered": round(float(rc), 2), "p_centered": round(float(pc), 2), "n": len(xs)}

    settings = [(m, c) for m in MODELS for c in ("A", "A+", "B", "B+", "C", "C+") if (m, c) != ("muril", "A")]
    meangap = np.mean([g(*k) for k in settings], axis=0)
    out["n_settings"] = len(settings)
    out["rho_meangap_fertility"] = {
        t: round(float(spearmanr(meangap, [fert[f"{t}|{l}"]["tokens_per_word"] for l in L])[0]), 2)
        for t in ("gemma", "qwen", "xlmr", "muril", "controlled")}

    ext = np.mean([g(m, c) for m in MODELS for c in ("A+", "B+", "C+")], axis=0)
    ws = tw["word_stats"]
    for name, vals in (("unseen_token_rate", [ws[l]["test_oov_token_rate"] for l in L]),
                       ("type_token_ratio", [ws[l]["train_type_token_ratio"] for l in L]),
                       ("words_per_utterance", [ws[l]["words_per_test_utterance"] for l in L]),
                       ("flagged_share", [fail[l] for l in L])):
        r, p = spearmanr(ext, vals)
        out[f"rho_extgap_{name}"] = (round(float(r), 2), round(float(p), 3))
        r, p = spearmanr(meangap, vals)
        out[f"rho_meangap_{name}"] = (round(float(r), 2), round(float(p), 3))

    own = {}
    for t in (*MODELS, "controlled"):
        use = [(m, c) for m, c in settings if (c[0] == "C" if t == "controlled" else m == t and c[0] != "C")]
        gap = np.mean([g(*k) for k in use], axis=0)
        own[t] = round(float(spearmanr(gap, [fert[f"{t}|{l}"]["tokens_per_word"] for l in L])[0]), 2)
    out["rho_owngap_fertility"] = own
    ttr = [ws[l]["train_type_token_ratio"] for l in L]
    out["rho_model_mean_ttr"] = {c: round(float(spearmanr(np.mean([g(m, c) for m in MODELS], axis=0), ttr)[0]), 2)
                                 for c in ("B+", "C+")}

    (f / "order_stats_cg.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
