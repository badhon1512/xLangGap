"""Vocabulary-size sweep: separates segmentation from the rest of the tokenizer pipeline.

Trains per-language SentencePiece unigram tokenizers on the train split only, exactly as
langgap.tokenizers.train_controlled_tokenizers does for the 4k condition, at several vocabulary sizes, then converts them to
the no-end-token variant used by the matched C+NE condition (post-processor "<s> $A"). Training text comes from
data/processed/massive8/<loc>.jsonl (partition == train; same utterances as the raw MASSIVE files).
The 4k size is retrained as a check: it must reproduce artifacts/controlled_tokenizers_noeos/<loc> token for token.
Output: artifacts/controlled_tokenizers_noeos_v<size>/<loc>
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import shutil
import sys
from pathlib import Path

ROOT = REPO_ROOT
from langgap.core.data import Example  # noqa: E402
from langgap.tokenizers import train_controlled_tokenizers as tct  # noqa: E402

LOCS = ["en-US", "ur-PK", "kn-IN", "ml-IN", "bn-BD", "te-IN", "hi-IN", "ta-IN"]
SIZES = [int(s) for s in sys.argv[1:]] or [1000, 2000, 4000, 8000, 16000]


def rows(loc: str) -> list[Example]:
    out = []
    for line in (ROOT / "data/processed/massive8" / f"{loc}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        out.append(Example(id=r["id"], utterance=r["utt"], intent=r["intent"], domain=r.get("scenario", ""),
                           split=r["partition"], locale=loc))
    return out


def to_noeos(src: Path, dst: Path) -> None:
    from tokenizers import Tokenizer, processors
    from transformers import AutoTokenizer
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    tok = Tokenizer.from_file(str(dst / "tokenizer.json"))
    bos = tok.token_to_id("<s>")
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", pair="<s> $A <s> $B",
                                                       special_tokens=[("<s>", bos)])
    tok.save(str(dst / "tokenizer.json"))
    old, new = AutoTokenizer.from_pretrained(str(src)), AutoTokenizer.from_pretrained(str(dst))
    a, c = old("test")["input_ids"], new("test")["input_ids"]
    assert len(old) == len(new) and a[-1] == old.eos_token_id and c == a[:-1], (src, a, c)


def main() -> None:
    report = {}
    for size in SIZES:
        for loc in LOCS:
            eos_dir = ROOT / f"artifacts/vocab_sweep_eos/v{size}" / loc
            try:
                tct.train_locale_tokenizer(locale=loc, rows=rows(loc), output_dir=eos_dir, vocabulary_size=size,
                                           character_coverage=1.0, max_length=256, overwrite=True)
            except Exception as exc:  # e.g. vocabulary larger than the training text supports
                report[f"{size}|{loc}"] = f"FAILED: {exc}"[:300]
                print(size, loc, report[f"{size}|{loc}"], flush=True)
                continue
            dst = ROOT / f"artifacts/controlled_tokenizers_noeos_v{size}" / loc
            to_noeos(eos_dir, dst)
            report[f"{size}|{loc}"] = "ok"
            print(size, loc, "ok", flush=True)
    if 4000 in SIZES:
        from transformers import AutoTokenizer
        for loc in LOCS:
            new = AutoTokenizer.from_pretrained(str(ROOT / "artifacts/controlled_tokenizers_noeos_v4000" / loc))
            old = AutoTokenizer.from_pretrained(str(ROOT / "artifacts/controlled_tokenizers_noeos" / loc))
            same = new.get_vocab() == old.get_vocab()
            texts = [r.utterance for r in rows(loc)[:500]]
            same_ids = all(new(t)["input_ids"] == old(t)["input_ids"] for t in texts)
            report[f"check4000|{loc}"] = {"same_vocab": same, "same_ids_500": same_ids}
            print("check 4k", loc, same, same_ids, flush=True)
    (ROOT / "artifacts/vocab_sweep_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
