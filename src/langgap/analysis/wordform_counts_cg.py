"""Distinct word forms and mean occurrences per form in each training split (read-only).
Same normalization as fig_complexity (NFKC, punctuation removed). Output:
results/cluster/stats/wordform_counts_cg.json"""
import json
import sys
from collections import Counter
from pathlib import Path

from langgap.paper import fig_complexity as fc  # noqa: E402

out = {}
for loc in ("en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"):
    rows = [json.loads(l) for l in (fc.DATA / f"{loc}.jsonl").open(encoding="utf-8")]
    toks = [t for r in rows if r.get("partition") == "train" for t in fc.normalize(r["utt"]).split()]
    c = Counter(toks)
    out[loc] = {"tokens": len(toks), "types": len(c), "tokens_per_type": round(len(toks) / len(c), 2)}
    print(loc, out[loc])
(fc.ROOT / "results/cluster/stats/wordform_counts_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
