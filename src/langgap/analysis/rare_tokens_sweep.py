"""How often are the tokens of test words seen in training, by per-language vocabulary size? (CPU only)

Hypothesis: with a larger per-language vocabulary, the inflected forms of a word ('window', 'the window', 'in the
window') become separate tokens, each seen rarely in the limited training data, so the model cannot share what it
learns across forms. This should affect languages with many word forms (Dravidian) more than the others.

For every locale and per-language tokenizer (no end token; 1k, 2k, 4k, max entries), we tokenize the MASSIVE training
and test utterances and report, over test tokens: the share seen fewer than 5 times in training (rare), the share
never seen, the median training frequency, and the share of test words encoded as a single token.
Run on the cluster from ~/acling (tokenizers are in artifacts/). Output: analysis/rare_tokens_sweep.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = REPO_ROOT
LOCS = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
SIZES = {"1k": "controlled_tokenizers_noeos_v1000", "2k": "controlled_tokenizers_noeos_v2000",
         "4k": "controlled_tokenizers_noeos_v4000", "max": "controlled_tokenizers_noeos_vmax"}
OUT = ROOT / "analysis/rare_tokens_sweep.json"


def pieces(tok: Tokenizer, text: str) -> list[int]:
    return [i for i in tok.encode(text, add_special_tokens=False).ids]


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwriting")
    out = {}
    for loc in LOCS:
        rows = [json.loads(l) for l in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8")]
        train = [r["utt"] for r in rows if r["partition"] == "train"]
        test = [r["utt"] for r in rows if r["partition"] == "test"]
        for size, folder in SIZES.items():
            tok = Tokenizer.from_file(str(ROOT / "artifacts" / folder / loc / "tokenizer.json"))
            freq = Counter(i for u in train for i in pieces(tok, u))
            test_ids = [i for u in test for i in pieces(tok, u)]
            f = np.array([freq[i] for i in test_ids])
            words = [w for u in test for w in u.split()]
            single = np.mean([len(pieces(tok, w)) == 1 for w in words])
            out[f"{size}|{loc}"] = {"rare_lt5": round(float(np.mean(f < 5)) * 100, 2),
                                    "unseen": round(float(np.mean(f == 0)) * 100, 2),
                                    "median_freq": float(np.median(f)),
                                    "single_token_words": round(float(single) * 100, 2),
                                    "vocab": tok.get_vocab_size()}
            print(size, loc, out[f"{size}|{loc}"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
