"""Descriptive split of each per-language gap into a no-pretraining part and a checkpoint part.

baseline part   = random-weight gap (B+, extended schedule, common grid)
checkpoint part = checkpoint gap (A+) minus baseline part
Point estimates from appendix_d_cg.json (seed means); no new scoring. Output: results/cluster/stats/decomposition_cg.json
"""

from langgap.paths import REPO_ROOT
import json
from pathlib import Path

import numpy as np

R = REPO_ROOT / "results/cluster/stats"
g = json.loads((R / "appendix_d_cg.json").read_text(encoding="utf-8"))["gap"]
SA = ("hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN")
out = {}
for fam in ("gemma", "qwen", "xlmr", "muril"):
    a = np.array([g[f"{fam}|A_plus|{l}"]["point"] for l in SA])
    b = np.array([g[f"{fam}|B_plus|{l}"]["point"] for l in SA])
    c = a - b
    out[fam] = {
        "per_lang": {l: {"ckpt_gap": float(x), "random_gap": float(y), "ckpt_part": round(float(z), 2)}
                     for l, x, y, z in zip(SA, a, b, c)},
        "mean_ckpt_gap": round(float(a.mean()), 2), "mean_random_gap": round(float(b.mean()), 2),
        "mean_ckpt_part": round(float(c.mean()), 2),
        "ckpt_part_min": round(float(c.min()), 2), "ckpt_part_max": round(float(c.max()), 2),
        "argmin": SA[int(c.argmin())], "argmax": SA[int(c.argmax())],
        "n_pos": int((c > 0).sum()), "n_neg": int((c < 0).sum()),
        "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 2),
        "rank_random_smallest": SA[int(b.argmin())], "rank_ckpt_largest": SA[int(a.argmax())],
        "baseline_share_of_mean": round(float(b.mean() / a.mean()), 2)}
(R / "decomposition_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for f, v in out.items():
    print(f, {k: v[k] for k in v if k != "per_lang"})
    print("  ", {l: v["per_lang"][l]["ckpt_part"] for l in SA})

# Robustness of the descriptive claims (same source, point estimates)
ext = {}
for fam in ("gemma", "qwen", "xlmr"):
    a = np.array([g[f"{fam}|A|{l}"]["point"] for l in SA]); b = np.array([g[f"{fam}|B|{l}"]["point"] for l in SA])
    ext[f"{fam}|r_short"] = round(float(np.corrcoef(a, b)[0, 1]), 2)
    ext[f"{fam}|short_ckpt_part"] = {l: round(float(x - y), 2) for l, x, y in zip(SA, a, b)}
P = lambda f, c: np.array([g[f"{f}|{c}|{l}"]["point"] for l in SA])  # noqa: E731
ext["dec_random_mean_by_lang"] = dict(zip(SA, np.round(np.mean([P(f, c) for f in ("gemma", "qwen") for c in ("B", "B_plus", "C_plus")], 0), 2).tolist()))
ext["dec_ckpt_mean_by_lang"] = dict(zip(SA, np.round(np.mean([P(f, c) for f in ("gemma", "qwen") for c in ("A", "A_plus")], 0), 2).tolist()))
out["robustness"] = ext
(R / "decomposition_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(ext)

# Share of the checkpoint mean gap already present from random weights, per schedule/grid (point estimates)
t3 = json.loads((R / "table3_cg_final.json").read_text(encoding="utf-8"))["gaps"]
bl = json.loads((R / "blow_contrast_cg.json").read_text(encoding="utf-8"))
share = {}
for fam in ("gemma", "qwen", "xlmr", "muril"):
    share[f"{fam}|extended"] = round(t3[f"{fam}|B+"]["point"] / t3[f"{fam}|A+"]["point"], 2)
    if fam != "muril":
        share[f"{fam}|short"] = round(t3[f"{fam}|B"]["point"] / t3[f"{fam}|A"]["point"], 2)
    b = bl[fam]["gap_B_plus_extended"]["point"]
    share[f"{fam}|grids_1e-5"] = round(b / (b + bl[fam]["contrast_extended_both"]["point"]), 2)
out["baseline_share"] = share
(R / "decomposition_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(share)

# Also: include condition C; correlations against the per-language-tokenizer baseline
chk = {}
chk["dec_random_mean_by_lang_BBplusCCplus"] = dict(zip(SA, np.round(np.mean([P(f, c) for f in ("gemma", "qwen") for c in ("B", "B_plus", "C", "C_plus")], 0), 2).tolist()))
for fam in ("gemma", "qwen"):
    chk[f"{fam}|r_Aplus_Cplus"] = round(float(np.corrcoef(P(fam, "A_plus"), P(fam, "C_plus"))[0, 1]), 2)
    chk[f"{fam}|r_A_C"] = round(float(np.corrcoef(P(fam, "A"), P(fam, "C"))[0, 1]), 2)
    chk[f"{fam}|sd_Bplus_gaps"] = round(float(P(fam, "B_plus").std(ddof=1)), 2)
    chk[f"{fam}|approx_se_Bplus"] = round(float(np.mean([(g[f"{fam}|B_plus|{l}"]["hi"] - g[f"{fam}|B_plus|{l}"]["lo"]) / (2 * 1.96) for l in SA])), 2)
    chk[f"{fam}|mean_halfwidth_Bplus"] = round(float(np.mean([(g[f"{fam}|B_plus|{l}"]["hi"] - g[f"{fam}|B_plus|{l}"]["lo"]) / 2 for l in SA])), 2)
c = json.loads((R / "contrasts_cg.json").read_text(encoding="utf-8"))
keys = [k for k in c["seed"] if "|A_plus-B_plus|" in k and not k.endswith("mean")]
pv = {k: min(1.0, 2 * min(c["seed"][k]["p_le_0"], 1 - c["seed"][k]["p_le_0"])) for k in keys}
surv = []
for i, k in enumerate(sorted(pv, key=pv.get)):
    if pv[k] <= 0.05 / (len(pv) - i):
        surv.append(k)
    else:
        break
chk["seed_aware_holm"] = {"tests": len(pv), "survivors": surv, "p": {k: round(v, 4) for k, v in sorted(pv.items(), key=lambda x: x[1])}}
out["review_checks"] = chk
(R / "decomposition_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(chk["seed_aware_holm"]["survivors"], chk["dec_random_mean_by_lang_BBplusCCplus"])
