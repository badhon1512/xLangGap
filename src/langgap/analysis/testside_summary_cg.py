"""Summary numbers for the paper text from results/cluster/stats/testside_cg.json (read-only).
Output: results/cluster/stats/testside_summary_cg.json"""

from langgap.paths import REPO_ROOT
import json
from pathlib import Path

import numpy as np

S = REPO_ROOT / "results/cluster/stats"
d = json.loads((S / "testside_cg.json").read_text(encoding="utf-8"))["settings"]
v = list(d.values())
out = {"n": len(v), "shrinks": sum(x["drop_strict"] > 0 for x in v),
       "mean_strict": round(float(np.mean([x["drop_strict"] for x in v])), 2),
       "mean_random": round(float(np.mean([x["drop_random"] for x in v])), 2),
       "mean_intent": round(float(np.mean([x["drop_intent"] for x in v])), 2),
       "mean_excess": round(float(np.mean([x["excess"]["point"] for x in v])), 2),
       "excess_sig": sum(x["excess"]["lo"] > 0 for x in v), "by_setting": {}}
for fam in ("gemma", "qwen", "xlmr", "muril"):
    for cond in ("A", "A_plus", "B_plus", "C_plus"):
        w = [d[k] for k in d if k.startswith(f"{fam}|{cond}|")]
        if w:
            out["by_setting"][f"{fam}|{cond}"] = {"mean_excess": round(float(np.mean([x["excess"]["point"] for x in w])), 2),
                                                  "sig": sum(x["excess"]["lo"] > 0 for x in w)}
(S / "testside_summary_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: out[k] for k in out if k != "by_setting"})
print({k: v["mean_excess"] for k, v in out["by_setting"].items()})
