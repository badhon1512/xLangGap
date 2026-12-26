#!/usr/bin/env python
"""Tokenizer fertility and word-structure statistics for the South Asian MASSIVE languages.

For each language (full official splits) and tokenizer (released Gemma 3, Qwen3, XLM-R, MuRIL; controlled 4k unigram):
  tokens per whitespace word on the test split (special tokens excluded), and the share of test words
  that contain a byte-fallback or unknown token.
Word statistics (whitespace tokens, NFKC): test-token rate unseen in training (OOV), training type-token
ratio, and mean words per test utterance.
Output: analysis/southasian/tokens_words.json
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

ROOT = REPO_ROOT
LOCALES = ["en-US", "hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
RELEASED = {
    "gemma": ("google/gemma-3-270m-it", "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"),
    "qwen": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "xlmr": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "muril": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
}


def load(loc: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"train": [], "test": []}
    for line in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["partition"] in out:
            out[r["partition"]].append(unicodedata.normalize("NFKC", r["utt"]))
    return out


def byte_like(piece: str) -> bool:
    return piece.startswith("<0x") and piece.endswith(">")


def fertility(tok, utts: list[str]) -> tuple[float, float]:
    """Tokens per whitespace word, and share of words with a byte-fallback/unknown token (words tokenized alone)."""
    words = [w for u in utts for w in u.split()]
    n_tok = sum(len(tok(u, add_special_tokens=False)["input_ids"]) for u in utts)
    unk = tok.unk_token_id
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    flagged = 0
    # a word counts as split below the character level if it gets an unknown or byte-fallback token,
    # or (byte-level BPE, as in Qwen3) more pieces than characters
    for w, c in counts.items():
        ids = tok(w, add_special_tokens=False)["input_ids"]
        pieces = tok.convert_ids_to_tokens(ids)
        if any(i == unk for i in ids if unk is not None) or any(byte_like(p) for p in pieces) or len(ids) > len(w):
            flagged += c
    return n_tok / len(words), 100 * flagged / len(words)


def main() -> None:
    data = {loc: load(loc) for loc in LOCALES}
    out: dict = {"word_stats": {}, "fertility": {}}
    for loc, d in data.items():
        train_words = [w for u in d["train"] for w in u.split()]
        test_words = [w for u in d["test"] for w in u.split()]
        vocab = set(train_words)
        out["word_stats"][loc] = {
            "test_oov_token_rate": round(100 * sum(w not in vocab for w in test_words) / len(test_words), 2),
            "train_type_token_ratio": round(len(vocab) / len(train_words), 4),
            "train_types": len(vocab),
            "words_per_test_utterance": round(len(test_words) / len(d["test"]), 2),
        }
    toks = {name: AutoTokenizer.from_pretrained(mid, revision=rev) for name, (mid, rev) in RELEASED.items()}
    for name, tok in toks.items():
        for loc, d in data.items():
            f, b = fertility(tok, d["test"])
            out["fertility"][f"{name}|{loc}"] = {"tokens_per_word": round(f, 3), "words_with_subchar_or_unk_pct": round(b, 2)}
        print("done", name, flush=True)
    for loc, d in data.items():
        tdir = ROOT / "artifacts/controlled_tokenizers" / loc
        tok = AutoTokenizer.from_pretrained(tdir)
        f, b = fertility(tok, d["test"])
        out["fertility"][f"controlled|{loc}"] = {"tokens_per_word": round(f, 3), "words_with_subchar_or_unk_pct": round(b, 2)}
    target = ROOT / "analysis/southasian/tokens_words.json"
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
