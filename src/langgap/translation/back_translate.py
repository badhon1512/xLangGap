"""Translationese control: translate every target-language utterance back into English.

For each of the seven target languages, all train/dev/test utterances of data/processed/massive8/<loc>.jsonl are
translated into English with NLLB-200-distilled-1.3B (pinned revision, beam 4, deterministic). IDs, labels, and
partitions are unchanged, so a model trained on the output sees English that was produced from the localized text.
Comparing original English, back-translated English, and the target language separates the effect of English being
the source from the effect of the target language (up to machine-translation noise).

Output: data/processed/massive8_bt/<loc>.jsonl (same rows; "utt" = English back-translation, "source_utt" = the
localized utterance; "locale" stays the target locale so the existing protocols accept the file).
Resumable: finished IDs are cached in data/processed/massive8_bt/cache_<loc>.jsonl.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = REPO_ROOT
MODEL = "facebook/nllb-200-distilled-1.3B"
REVISION = "7be3e24664b38ce1cac29b8aeed6911aa0cf0576"
CODES = {"hi-IN": "hin_Deva", "bn-BD": "ben_Beng", "ur-PK": "urd_Arab", "ta-IN": "tam_Taml",
         "te-IN": "tel_Telu", "kn-IN": "kan_Knda", "ml-IN": "mal_Mlym"}
SRC = ROOT / "data/processed/massive8"
OUT = ROOT / "data/processed/massive8_bt"


def translate(locales: list[str], batch: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")
    for loc in locales:
        rows = [json.loads(x) for x in (SRC / f"{loc}.jsonl").open(encoding="utf-8")]
        cache_path = OUT / f"cache_{loc}.jsonl"
        done = {}
        if cache_path.exists():
            for x in cache_path.open(encoding="utf-8"):
                r = json.loads(x)
                done[r["id"]] = r["en"]
        todo = sorted({r["utt"] for r in rows if r["id"] not in done}, key=len)
        by_text: dict[str, str] = {}
        tok.src_lang = CODES[loc]
        start = time.time()
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            with torch.inference_mode():
                gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=4, max_new_tokens=128, do_sample=False)
            for src, out in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
                by_text[src] = out.strip()
            if (i // batch) % 20 == 0:
                print(loc, f"{i + len(chunk)}/{len(todo)}", f"{time.time() - start:.0f}s", flush=True)
        with cache_path.open("a", encoding="utf-8") as h:
            for r in rows:
                if r["id"] not in done:
                    done[r["id"]] = by_text[r["utt"]]
                    h.write(json.dumps({"id": r["id"], "en": done[r["id"]]}, ensure_ascii=False) + "\n")
        with (OUT / f"{loc}.jsonl").open("w", encoding="utf-8") as h:
            for r in rows:
                r = dict(r, source_utt=r["utt"], utt=done[r["id"]], back_translation={"model": MODEL, "revision": REVISION})
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("done", loc, len(rows), f"{time.time() - start:.0f}s", flush=True)
    # original English is copied unchanged so the BT scope has the same file layout
    (OUT / "en-US.jsonl").write_text((SRC / "en-US.jsonl").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--locales", nargs="*", default=list(CODES))
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    translate(a.locales, a.batch)
    sys.exit(0)
