"""Tokens per whitespace word on the test split for the per-language tokenizers of the vocabulary sweep.

Tokenizers: artifacts/controlled_tokenizers_noeos_v1000, _v2000, controlled_tokenizers_noeos (4k) and _vmax.
Output: artifacts/vocab_sweep_fertility.json ("<size>|<locale>" -> tokens per word), read by fig_tokenizer_sweep.
"""
from __future__ import annotations

import json

from transformers import AutoTokenizer

from langgap.paths import REPO_ROOT as ROOT

LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
DIRS = {"1k": "controlled_tokenizers_noeos_v1000", "2k": "controlled_tokenizers_noeos_v2000",
        "4k": "controlled_tokenizers_noeos", "max": "controlled_tokenizers_noeos_vmax"}


def main() -> None:
    out = {}
    print("size " + " ".join(l[:2] for l in LOCS))
    for name, d in DIRS.items():
        row = []
        for loc in LOCS:
            tok = AutoTokenizer.from_pretrained(str(ROOT / "artifacts" / d / loc))
            rows = [json.loads(x) for x in open(ROOT / "data/processed/massive8" / f"{loc}.jsonl", encoding="utf-8")]
            utts = [r["utt"] for r in rows if r["partition"] == "test"]
            toks = sum(len(tok(u, add_special_tokens=False)["input_ids"]) for u in utts)
            words = sum(len(u.split()) for u in utts)
            out[f"{name}|{loc}"] = round(toks / words, 3)
            row.append("%.2f" % (toks / words))
        print(name.ljust(4), " ".join(row), flush=True)
    (ROOT / "artifacts/vocab_sweep_fertility.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
