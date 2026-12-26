"""Bring the NLLB back-translations to the style of the original MASSIVE English (lowercase, no sentence punctuation).

Original English utterances are lowercase and contain only letters, digits, spaces, and ' & - . < > (dots inside
abbreviations). NLLB output is cased and punctuated, which would itself change a classifier's input. We lowercase,
drop , ? ! ; : " ( ) [ ] and sentence-final or space-followed dots, and collapse spaces; the raw translation is kept
in "bt_raw". Rewrites data/processed/massive8_bt/<loc>.jsonl from the cache files and writes normalized.ok.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import re
from pathlib import Path

ROOT = REPO_ROOT
SRC = ROOT / "data/processed/massive8"
OUT = ROOT / "data/processed/massive8_bt"
LOCS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
MODEL = "facebook/nllb-200-distilled-1.3B"
REVISION = "7be3e24664b38ce1cac29b8aeed6911aa0cf0576"


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", " ").replace("”", " ")
    s = re.sub(r"[,?!;:\"()\[\]{}]", " ", s)
    s = re.sub(r"\.(\s|$)", r" \1", s)
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    for loc in LOCS:
        cache = {}
        for line in (OUT / f"cache_{loc}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            cache[r["id"]] = r["en"]
        rows = [json.loads(x) for x in (SRC / f"{loc}.jsonl").open(encoding="utf-8")]
        with (OUT / f"{loc}.jsonl").open("w", encoding="utf-8") as h:
            for r in rows:
                raw = cache[r["id"]]
                r = dict(r, source_utt=r["utt"], bt_raw=raw, utt=norm(raw) or raw.lower(),
                         back_translation={"model": MODEL, "revision": REVISION, "normalization": "lowercase, no sentence punctuation"})
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("normalized", loc, len(rows), flush=True)
    (OUT / "en-US.jsonl").write_text((SRC / "en-US.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (OUT / "normalized.ok").write_text("ok\n")


if __name__ == "__main__":
    main()
