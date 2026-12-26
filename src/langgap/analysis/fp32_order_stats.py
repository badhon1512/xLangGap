"""Language-order, tokenization, and approved-item statistics for the appendices, recomputed from the FP32 results.

Inputs (analysis/southasian_fp32/): neural3_gaps.json (decoders, original design; XLM-R), neural3f_gaps.json (fixed
design incl. MuRIL), testside3_gaps.json / testside3f_gaps.json (gaps on all vs judge-approved test items),
char_effect.json; analysis/southasian/tokens_words.json; analysis/southasian/strict_failure_rates.json.
Output: analysis/southasian_fp32/order_stats.json (printed as well).
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = REPO_ROOT
F = ROOT / "analysis/southasian_fp32"
L = ["hi-IN", "bn-BD", "ur-PK", "ml-IN", "kn-IN", "te-IN", "ta-IN"]
IA, DR = ["hi-IN", "bn-BD", "ur-PK"], ["ml-IN", "kn-IN", "te-IN", "ta-IN"]
C = ["A", "A_plus", "B", "B_plus", "C", "C_plus"]
o = json.loads((F / "neural3_gaps.json").read_text())["full"]
fx = json.loads((F / "neural3f_gaps.json").read_text())["full"]
SRC = {"gemma": o, "qwen": o, "xlmr": fx, "muril": fx}
G = {(m, c): np.array([SRC[m][f"{m}|{c}|{l}"]["point"] for l in L]) for m in SRC for c in C}
tw = json.loads((ROOT / "analysis/southasian/tokens_words.json").read_text())
fail = json.loads((ROOT / "analysis/southasian/strict_failure_rates.json").read_text())["strict_test_failure_rate"]


def W(mat: np.ndarray) -> float:
    R = np.array([np.argsort(np.argsort(r)) + 1 for r in mat], float)
    m, n = R.shape
    return round(float(12 * ((R.sum(0) - m * (n + 1) / 2) ** 2).sum() / (m ** 2 * (n ** 3 - n))), 2)


def ranks(keys):
    return np.mean([np.argsort(np.argsort(G[k])) + 1 for k in keys], axis=0)


out: dict = {}
allk = list(G)
ck = [k for k in allk if k[1] in ("A", "A_plus")]
rk = [k for k in allk if k[1] not in ("A", "A_plus")]
out["W_all"] = W(np.array([G[k] for k in allk]))
out["W_ckpt"] = W(np.array([G[k] for k in ck]))
out["W_random"] = W(np.array([G[k] for k in rk]))
out["W_without_BC"] = W(np.array([G[k] for k in allk if k[1] not in ("B", "C")]))
out["W_random_without_BC"] = W(np.array([G[k] for k in rk if k[1] not in ("B", "C")]))
out["W_C_Cplus"] = W(np.array([G[k] for k in allk if k[1] in ("C", "C_plus")]))
out["smallest"] = {l: sum(L[int(np.argmin(G[k]))] == l for k in allk) for l in L}
out["largest"] = {l: sum(L[int(np.argmax(G[k]))] == l for k in allk) for l in L}
out["dravidian_gt_indoaryan"] = int(sum(np.mean([G[k][L.index(l)] for l in DR]) > np.mean([G[k][L.index(l)] for l in IA]) for k in allk))
out["mean_rank_ckpt"] = dict(zip(L, ranks(ck).round(2).tolist()))
out["mean_rank_random"] = dict(zip(L, ranks(rk).round(2).tolist()))
ext = np.mean([G[k] for k in allk if k[1] in ("A_plus", "B_plus", "C_plus")], axis=0)
ws = tw["word_stats"]
for name, vals in (("unseen_token_rate", [ws[l]["test_oov_token_rate"] for l in L]),
                   ("type_token_ratio", [ws[l]["train_type_token_ratio"] for l in L]),
                   ("words_per_utterance", [ws[l]["words_per_test_utterance"] for l in L]),
                   ("flagged_share", [fail[l] for l in L])):
    r, p = spearmanr(ext, vals)
    out[f"rho_extgap_{name}"] = (round(float(r), 2), round(float(p), 3))
meangap = np.mean([G[k] for k in allk], axis=0)
fert = tw["fertility"]
out["rho_meangap_fertility"] = {t: round(float(spearmanr(meangap, [fert[f"{t}|{l}"]["tokens_per_word"] for l in L])[0]), 2)
                                for t in ("gemma", "qwen", "xlmr", "muril", "controlled")}
# tokens figure: gap vs target/EN tokens-per-word ratio, B+ (released) and C+ (per-language), four models
tok_of = {"gemma": "gemma", "qwen": "qwen", "xlmr": "xlmr", "muril": "muril"}
xs, ys, langs = [], [], []
for m in SRC:
    for c, t in (("B_plus", tok_of[m]), ("C_plus", "controlled")):
        en = fert[f"{t}|en-US"]["tokens_per_word"]
        for i, l in enumerate(L):
            xs.append(fert[f"{t}|{l}"]["tokens_per_word"] / en); ys.append(G[m, c][i]); langs.append(l)
xs, ys = np.array(xs), np.array(ys)
r, p = spearmanr(xs, ys)
xc, yc = xs.copy(), ys.copy()
for l in L:
    idx = [i for i, ll in enumerate(langs) if ll == l]
    xc[idx] -= xs[idx].mean(); yc[idx] -= ys[idx].mean()
rc, pc = spearmanr(xc, yc)
out["tokens_fig"] = {"rho": round(float(r), 2), "p": round(float(p), 3), "rho_centered": round(float(rc), 2), "p_centered": round(float(pc), 2), "n": len(xs)}
out["muril_bplus_range"] = (round(float(G["muril", "B_plus"].min()), 2), round(float(G["muril", "B_plus"].max()), 2))
# approved test items: four models under A and C+ (all seven languages)
ts = json.loads((F / "testside3_gaps.json").read_text())["settings"]
tsf = json.loads((F / "testside3f_gaps.json").read_text())["settings"]
P = lambda v: v["point"] if isinstance(v, dict) else v
settings = [("gemma", "A", ts), ("gemma", "C_plus", ts), ("qwen", "A", ts), ("qwen", "C_plus", ts),
            ("xlmr", "A", tsf), ("xlmr", "C_plus", tsf), ("muril", "A", tsf), ("muril", "C_plus", tsf)]
full, appr = [], []
for m, c, src in settings:
    full.append([P(src[f"{m}|{c}|{l}"]["gap_all"]) for l in L]); appr.append([P(src[f"{m}|{c}|{l}"]["gap_strict"]) for l in L])
full, appr = np.array(full), np.array(appr)
shrink = full - appr
out["approved"] = {"shrinks": int((shrink > 0).sum()), "cases": int(shrink.size),
                   "mean_full": round(float(full.mean()), 2), "mean_approved": round(float(appr.mean()), 2),
                   "shrink_by_language": dict(zip(L, shrink.mean(0).round(2).tolist())),
                   "rho_shrink_flagged": round(float(spearmanr(shrink.mean(0), [fail[l] for l in L])[0]), 2),
                   "median_within_setting_rho": round(float(np.median([spearmanr(f, a)[0] for f, a in zip(full, appr)])), 2),
                   "dravidian_gt_full": int(sum(f[[L.index(l) for l in DR]].mean() > f[[L.index(l) for l in IA]].mean() for f in full)),
                   "dravidian_gt_approved": int(sum(a[[L.index(l) for l in DR]].mean() > a[[L.index(l) for l in IA]].mean() for a in appr)),
                   "W_full": W(full), "W_approved": W(appr)}
q = json.loads((F / "neural3_gaps.json").read_text())["quality"]
clean = np.array([[P(q[f"{m}|{c}|{l}"]["gap_clean"]) for l in L] for m in ("gemma", "qwen") for c in ("A", "C_plus")])
out["W_clean_trained"] = W(clean)
ce = json.loads((F / "char_effect.json").read_text())["gap"]
charmat = np.array([[ce[f"{m}|char|{l}"]["point"] for l in L] for m in ("gemma", "qwen", "xlmr", "muril")])
out["W_char"] = W(charmat)
out["char_dravidian_gt"] = int(sum(r[[L.index(l) for l in DR]].mean() > r[[L.index(l) for l in IA]].mean() for r in charmat))
(F / "order_stats.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
