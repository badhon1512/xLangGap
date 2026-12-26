"""Is English unusual among the 46 MASSIVE spaced-script languages once word-form diversity is accounted for?
Uses existing TF-IDF results only (analysis/southasian_fp32/tfidf45_robustness.json gaps; type-token
ratios from fig_complexity). Each language's Macro-F1 relative to English is -gap (English = 0). For each language,
fit OLS of relative F1 on training type-token ratio over the OTHER 45 languages and take its leave-one-out residual;
report English's residual and its rank among the 46, for word and character features, all languages and
Indo-European only. Point estimates. Output: results/cluster/stats/source_residual_cg.json"""
import json
import sys
from pathlib import Path

import numpy as np

from langgap.paper import fig_complexity as fc  # noqa: E402
from langgap.analysis.tfidf45_robustness import IE  # noqa: E402

t = json.loads((fc.ROOT / "analysis/southasian_fp32/tfidf45_robustness.json").read_text(encoding="utf-8"))
ttr = fc.type_token_ratios()
out = {}
for feat in ("word", "char"):
    for scope in ("all", "indo_european"):
        langs = [l for l in t["languages"] if scope == "all" or l in IE] + [fc.EN]
        y = {l: (0.0 if l == fc.EN else -t[feat]["gaps"][l]) for l in langs}
        res = {}
        for r in langs:
            o = [l for l in langs if l != r]
            b1, b0 = np.polyfit([ttr[l] for l in o], [y[l] for l in o], 1)
            res[r] = y[r] - (b0 + b1 * ttr[r])
        order = sorted(res, key=res.get, reverse=True)
        out[f"{feat}|{scope}"] = {"n": len(langs), "en_residual": round(float(res[fc.EN]), 2),
                                  "en_rank_from_top": order.index(fc.EN) + 1,
                                  "top5": [(l, round(float(res[l]), 2)) for l in order[:5]],
                                  "residual_sd": round(float(np.std(list(res.values()), ddof=1)), 2)}
        print(feat, scope, out[f"{feat}|{scope}"])
(fc.ROOT / "results/cluster/stats/source_residual_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
