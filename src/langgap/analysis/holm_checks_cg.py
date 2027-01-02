"""Holm's correction for two sets of stored two-sided bootstrap tests (alpha = 0.05).

  tfidf45   English-minus-target TF-IDF gaps of the 45 languages, per feature type (same_content_checks_cg.json)
  delex     change of the checkpoint effect when slot values are replaced, four models (delex_checkpoint_cg.json)
Output: results/cluster/stats/holm_checks_cg.json
"""
from __future__ import annotations

import json

from langgap.stats import table3_cg as t3

STATS = t3.R / "stats"


def holm(p: dict) -> list[str]:
    keep, n = [], len(p)
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        if v * (n - i) > 0.05:
            break
        keep.append(k)
    return keep


def main() -> None:
    load = lambda n: json.loads((STATS / f"{n}.json").read_text(encoding="utf-8"))
    out: dict = {"tfidf45": {}}
    for feat, d in load("same_content_checks_cg")["tfidf45"].items():
        if not isinstance(d, dict) or "gaps" not in d:
            continue
        gaps = d["gaps"]
        keep = holm({k: s["p_two_sided"] for k, s in gaps.items()})
        out["tfidf45"][feat] = {"n": len(gaps), "english_leads": sum(s["lo"] > 0 for s in gaps.values()),
                                "target_leads": d["detectably_above"],  # from unrounded bounds
                                "english_leads_holm": sum(gaps[k]["point"] > 0 for k in keep),
                                "target_leads_holm": sum(gaps[k]["point"] < 0 for k in keep)}
    diff = {f: d["delex_minus_original"] for f, d in load("delex_checkpoint_cg").items()}
    p = {f: round(2 * min(s["p_le_0"], 1 - s["p_le_0"]), 4) for f, s in diff.items()}
    out["delex"] = {"p_two_sided": p, "holm_survivors": holm(p)}
    (STATS / "holm_checks_cg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
