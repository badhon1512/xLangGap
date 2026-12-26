"""Agreement of the three MASSIVE judges on the per-judge strict criterion (intent ok, grammar >= 3,
spelling == 2) and on intent alone, for test items of the South Asian and reference locales.
Output: analysis/southasian/judge_agreement.json"""

from langgap.paths import REPO_ROOT
import json
from pathlib import Path

ROOT = REPO_ROOT
RAW = ROOT / "data/raw/massive_full/1.1/data"
LOCS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]


def fleiss_binary(votes):  # votes: list of (number of judges saying yes, n judges)
    n = votes[0][1]
    p_yes = sum(v for v, _ in votes) / (n * len(votes))
    pe = p_yes ** 2 + (1 - p_yes) ** 2
    pi = [(v * (v - 1) + (n - v) * (n - v - 1)) / (n * (n - 1)) for v, _ in votes]
    po = sum(pi) / len(pi)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


out = {}
for loc in LOCS:
    rows = [json.loads(l) for l in (RAW / f"{loc}.jsonl").open(encoding="utf-8")]
    test = [r for r in rows if r["partition"] == "test" and len(r.get("judgments") or []) == 3]
    res = {"items": len(test)}
    for name, ok in (("strict", lambda j: int(j["intent_score"]) in (1, 2) and int(j["grammar_score"]) >= 3 and int(j["spelling_score"]) == 2),
                     ("intent", lambda j: int(j["intent_score"]) in (1, 2))):
        votes = [(sum(ok(j) for j in r["judgments"]), 3) for r in test]
        res[name] = {"unanimous_pct": round(100 * sum(v in (0, 3) for v, _ in votes) / len(votes), 1),
                     "fleiss_kappa": round(fleiss_binary(votes), 3),
                     "fail_by_one_judge_only_pct": round(100 * sum(v == 2 for v, _ in votes) / len(votes), 1)}
    out[loc] = res
    print(loc, res)
(ROOT / "analysis/southasian/judge_agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
