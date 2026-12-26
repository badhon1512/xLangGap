"""Holm sensitivity for the three-seed decoder comparisons. Two-sided bootstrap p = 2 * min(P(rep<=0), P(rep>0)),
floored at 1/5000 resolution. Families: each contrast type over 3 models x 7 languages (21), the 126 full gaps,
and the 102 clean-minus-control gap changes. Output: analysis/southasian/holm.json"""

from langgap.paths import REPO_ROOT
import json
from pathlib import Path

ROOT = REPO_ROOT
import os
N = json.loads(Path(os.environ.get("SA_NEURAL", ROOT / "results/cluster/stats/neural3_gaps.json")).read_text(encoding="utf-8"))  # three-seed results
FAMS = ("gemma", "qwen")  # the two decoders
for part in ("full", "full_contrasts", "quality"):
    N[part] = {k: v for k, v in N[part].items() if k.split("|")[0] in FAMS}


def p2(s):
    q = s["p_le_0"]
    return max(2 * min(q, 1 - q), 2 / 5000)


def holm(items):
    items = sorted(items, key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for i, (k, p) in enumerate(items):
        stop = stop or p > 0.05 / (m - i)
        out[k] = not stop
    return out


def sig(s):
    return s["lo"] > 0 or s["hi"] < 0


res = {}
fam = {"full_gaps": [(k, (round(v["p_le_0"] * 5000) + 1) / 5001) for k, v in N["full"].items()]}  # one-sided: gap > 0
for pair in ["A_plus-B_plus", "B_plus-C_plus", "A_plus-C_plus", "A-A_plus", "B-B_plus", "C-C_plus"]:
    fam[pair] = [(k, p2(v)) for k, v in N["full_contrasts"].items() if f"|{pair}|" in k]
fam["quality_gap_change"] = [(k, p2(v["gap_change"])) for k, v in N["quality"].items()]
fam["quality_target_change"] = [(k, p2(v["target_change"])) for k, v in N["quality"].items()]
lookup = {**{k: v for k, v in N["full"].items()}, **N["full_contrasts"]}
for name, items in fam.items():
    h = holm(items)
    if name.startswith("quality"):
        raw = [k for k, _ in items if sig(N["quality"][k][name.replace("quality_", "")])]
    else:
        raw = [k for k, _ in items if sig(lookup[k])]
    res[name] = {"n": len(items), "raw_sig": len(raw), "holm_sig": sum(h.values()),
                 "lost": sorted(k for k in raw if not h[k])}
    print(name, res[name]["n"], res[name]["raw_sig"], res[name]["holm_sig"], res[name]["lost"][:12])
Path(os.environ.get("SA_HOLM_OUT", ROOT / "analysis/southasian/holm.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
