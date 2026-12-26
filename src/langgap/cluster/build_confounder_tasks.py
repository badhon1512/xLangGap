#!/usr/bin/env python
"""Confounder controls: decoder pooling, common learning-rate grid, and clean vs control with the same development set.

1. Decoder pooling (EOS): the controlled tokenizers append </s>, so decoders with them pooled </s>
   while decoders with released tokenizers pool the last lexical token. New tokenizers in
   artifacts/controlled_tokenizers_noeos/ add only <s> (same vocabulary and ids). Decoder conditions
   C and C+ are rerun with them as C_ne / C_plus_ne on the full, clean, and clean-dev control data.
   XLM-R pools the first token and keeps the original tokenizers.

2. Common learning-rate grid on the full data: A+, B+, and C+ all select from {2e-5, 1e-4, 3e-4}.
   A_plus_cg / B_plus_cg (all families) and C_plus_cg (XLM-R) reuse the finished tuning runs of A+ / B+ /
   C+ (runner option reuse_from) and train only the missing learning rate; old final seeds are reused
   when the selection is unchanged. Decoder C_plus_ne uses the common grid from scratch.

3. Clean vs control with the same development set: scope q_<loc>_controlcd keeps the control training
   items but uses the clean development and test items, so clean and control differ only in training
   data. All families and conditions of the control are rerun on it (decoder C/C+ as C_ne/C_plus_ne).
   The XLM-R control redraws (control_d2/d3) are rewritten with the clean development items as well.

Run on the cluster from ~/acling:  langgap cluster build_confounder_tasks
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from langgap.data import build_cluster_experiments as b  # noqa: E402

NOEOS_ROOT = "artifacts/controlled_tokenizers_noeos"
TOKENIZER_LOCALES = list(b.LOCALES)
COMMON_GRID = [2e-05, 1e-04, 3e-04]
DECODERS = ("gemma", "qwen")
NEAR_CLEAN = ("ur-PK", "kn-IN")
SLOT = {"A": 0, "A_plus": 0, "B": 1, "B_plus": 1, "C": 2, "C_plus": 2}


def build_noeos_tokenizers() -> None:
    from tokenizers import Tokenizer, processors
    from transformers import AutoTokenizer
    for loc in TOKENIZER_LOCALES:
        src, dst = b.ROOT / "artifacts/controlled_tokenizers" / loc, b.ROOT / NOEOS_ROOT / loc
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
        assert len(old) == len(new) and a[-1] == old.eos_token_id and c == a[:-1], (loc, a, c)
    print(f"no-EOS tokenizers written for {len(TOKENIZER_LOCALES)} locales")


def save(config: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return path.relative_to(b.ROOT).as_posix()


def noeos_config(src: Path, grid: list[float] | None) -> dict:
    config = json.loads(src.read_text(encoding="utf-8"))
    enc = config["pretrained_encoders"]
    for key in list(enc):
        if key.startswith("xlm_roberta"):
            del enc[key]
        elif key != "shared":
            enc[key]["tokenizer_paths"] = {l: f"{NOEOS_ROOT}/{l}" for l in enc[key]["tokenizer_paths"]}
            enc[key]["tokenizer_initialization"] += "_no_eos"
    config["controlled_tokenizer"]["paths"] = {l: f"{NOEOS_ROOT}/{l}" for l in config["controlled_tokenizer"]["paths"]}
    config["controlled_tokenizer"]["post_processor"] = "<s> $A (no </s>; decoders pool the last lexical token)"
    if grid:
        enc["shared"]["learning_rate_grid"] = grid
    return config


def task(scope: str, cond: str, family: str, loc: str, config: str, data: Path, model_slot: int) -> list[str]:
    return [f"{scope}|{cond}|{family}|{loc}", config, data.relative_to(b.ROOT).as_posix(),
            f"results/cluster/{scope}/{cond}/{loc}/{family}", b.MODELS[family][model_slot]]


def full_tasks() -> list[list[str]]:
    rows, cdir = [], b.CONFIG_DIR / "full"
    pairs = [(l, b.FULL_DIR / f"{l}.jsonl") for l in b.LOCALES]
    # common grid for A+, B+ (all families) and C+ (XLM-R), reusing the finished runs
    for cond, families in (("A_plus", ("gemma", "qwen", "xlmr")), ("B_plus", ("gemma", "qwen", "xlmr")),
                           ("C_plus", ("xlmr",))):
        new = f"{cond}_cg"
        for suffix, fams in (("", [f for f in families if f in DECODERS]), ("_xlmr", [f for f in families if f == "xlmr"])):
            if not fams:
                continue
            config = json.loads((cdir / f"{cond}{suffix}.json").read_text(encoding="utf-8"))
            config["pretrained_encoders"]["shared"]["learning_rate_grid"] = COMMON_GRID
            config["pretrained_encoders"]["shared"]["reuse_from"] = [f"/{new}/", f"/{cond}/"]
            path = save(config, cdir / f"{new}{suffix}.json")
            rows += [task("full", new, f, l, path, d, SLOT[cond]) for f in fams for l, d in pairs]
    # decoder C / C+ without EOS (C+ on the common grid)
    for cond, grid in (("C_plus", COMMON_GRID), ("C", None)):
        path = save(noeos_config(cdir / f"{cond}.json", grid), cdir / f"{cond}_ne.json")
        rows += [task("full", f"{cond}_ne", f, l, path, d, 2) for f in DECODERS for l, d in pairs]
    return rows


def write_controlcd() -> None:
    """Control training items + clean development and test items (both languages)."""
    for loc in b.SOUTH_ASIAN:
        for kind in ["control", "control_d2", "control_d3"]:
            target = "controlcd" if kind == "control" else kind
            for lang in (b.EN, loc):
                ctrl = [json.loads(x) for x in (b.QUALITY_DIR / loc / kind / f"{lang}.jsonl").open(encoding="utf-8")]
                clean = [json.loads(x) for x in (b.QUALITY_DIR / loc / "clean" / f"{lang}.jsonl").open(encoding="utf-8")]
                rows = [r for r in ctrl if r["partition"] == "train"] + [r for r in clean if r["partition"] != "train"]
                assert Counter(r["partition"] for r in rows) == Counter(r["partition"] for r in clean), (loc, kind)
                b.write_rows(b.QUALITY_DIR / loc / target / f"{lang}.jsonl", rows)
    print("controlcd written; control_d2/d3 rewritten with clean development items")


def quality_tasks() -> tuple[list[list[str]], list[list[str]]]:
    control, clean = [], []
    for loc in b.SOUTH_ASIAN:
        conds = ("A", "C_plus") if loc in NEAR_CLEAN else ("A", "A_plus", "B", "B_plus", "C", "C_plus")
        for kind, bucket in (("control", control), ("clean", clean)):
            src_dir = b.CONFIG_DIR / f"q_{loc}_{kind}"
            scope = f"q_{loc}_controlcd" if kind == "control" else f"q_{loc}_clean"
            data_kind = "controlcd" if kind == "control" else "clean"
            pairs = [(l, b.QUALITY_DIR / loc / data_kind / f"{l}.jsonl") for l in (b.EN, loc)]
            for cond in conds:
                if cond.startswith("C"):  # decoders without EOS (original grid within clean/control)
                    path = save(noeos_config(src_dir / f"{cond}.json", None), src_dir / f"{cond}_ne.json")
                    bucket += [task(scope, f"{cond}_ne", f, l, path, d, 2) for f in DECODERS for l, d in pairs]
                if kind == "control":  # every other run of the control is repeated with the clean dev set
                    if not cond.startswith("C"):
                        path = (src_dir / f"{cond}.json").relative_to(b.ROOT).as_posix()
                        control += [task(scope, cond, f, l, path, d, SLOT[cond]) for f in DECODERS for l, d in pairs]
                    path = (src_dir / f"{cond}_xlmr.json").relative_to(b.ROOT).as_posix()
                    control += [task(scope, cond, "xlmr", l, path, d, SLOT[cond]) for l, d in pairs]
    return control, clean


def insert_before_hold(path: Path, new: list[list[str]]) -> None:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {l.split("\t")[0] for l in lines}
    added = ["\t".join(r) for r in new if r[0] not in names]
    path.write_text("\n".join(lines + added) + "\n", encoding="utf-8")
    print(f"{path.name}: appended {len(added)}, now {len(lines) + len(added)} lines")


def main() -> None:
    build_noeos_tokenizers()
    write_controlcd()
    full = full_tasks()
    control, clean = quality_tasks()
    print(f"full {len(full)}, controlcd {len(control)}, clean no-EOS {len(clean)}")
    new = full + control + clean
    for name in ("tasks.tsv", "tasks_later.tsv"):
        insert_before_hold(b.ROOT / "cluster" / name, new)


if __name__ == "__main__":
    main()
