"""chrF of back-translated English (test split) against the original English, per language."""
import json
import sys
from pathlib import Path

import sacrebleu

d = Path(sys.argv[1])
load = lambda f: {r["id"]: r["utt"] for r in map(json.loads, (d / f).open(encoding="utf-8"))}
en = load("bt_test_en-US.jsonl")
out = {}
for loc in ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]:
    bt = load(f"bt_test_{loc}.jsonl")
    ids = sorted(set(bt) & set(en))
    hyp, ref = [bt[i] for i in ids], [en[i] for i in ids]
    chrf = sacrebleu.corpus_chrf(hyp, [ref]).score
    bleu = sacrebleu.corpus_bleu(hyp, [ref]).score
    exact = 100 * sum(h == r for h, r in zip(hyp, ref)) / len(ids)
    out[loc] = {"n": len(ids), "chrf": round(chrf, 1), "bleu": round(bleu, 1), "exact_pct": round(exact, 1)}
    print(loc, out[loc])
(d / "bt_quality.json").write_text(json.dumps(out, indent=1))
