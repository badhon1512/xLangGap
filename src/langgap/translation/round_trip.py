"""Round-trip control for the back-translation analysis.

The original English utterances are machine-translated into a target language and back into English with the same
NLLB model and settings as the back-translation control. The result carries only machine-translation errors, not the
human localization, so training on it estimates how much NLLB alone lowers English performance for that language.
Output: data/processed/massive8_rt/<loc>.jsonl (rows of en-US with "utt" = round-trip English, normalized like the
back-translations; "locale" = the target locale so the protocols accept the file; "rt_pivot" = the intermediate text).
Usage: round_trip.py <locale>
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from langgap.translation.back_translate import CODES, MODEL, REVISION  # noqa: E402
from langgap.translation.normalize_bt import norm  # noqa: E402

ROOT = REPO_ROOT
OUT = ROOT / "data/processed/massive8_rt"


def run(texts, tok, model, src, tgt, device, batch=64):
    tok.src_lang = src
    tgt_id = tok.convert_tokens_to_ids(tgt)
    order = sorted(set(texts), key=len)
    res = {}
    for i in range(0, len(order), batch):
        chunk = order[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=4, max_new_tokens=128, do_sample=False)
        for s, o in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
            res[s] = o.strip()
        if (i // batch) % 40 == 0:
            print(src, "->", tgt, i + len(chunk), "/", len(order), flush=True)
    return res


def main(loc: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    rows = [json.loads(x) for x in (ROOT / "data/processed/massive8/en-US.jsonl").open(encoding="utf-8")]
    fwd = run([r["utt"] for r in rows], tok, model, "eng_Latn", CODES[loc], device)
    back = run(list(fwd.values()), tok, model, CODES[loc], "eng_Latn", device)
    tmp = OUT / f"{loc}.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as h:
        for r in rows:
            pivot = fwd[r["utt"]]; raw = back[pivot]
            r = dict(r, locale=loc, source_utt=r["utt"], rt_pivot=pivot, rt_raw=raw, utt=norm(raw) or raw.lower(),
                     round_trip={"model": MODEL, "revision": REVISION, "pivot": CODES[loc]})
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(OUT / f"{loc}.jsonl")
    print("done", loc, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
