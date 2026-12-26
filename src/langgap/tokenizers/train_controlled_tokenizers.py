#!/usr/bin/env python
"""Train reproducible train-only monolingual tokenizers for the controlled ablation."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import unicodedata
from pathlib import Path
from typing import Any

from langgap.core.common import atomic_json, file_sha256, rows_sha256
from langgap.core.data import Example, get_split, load_massive

DEFAULT_LOCALES = ("bn-BD", "en-US", "hi-IN", "ur-PK", "kn-IN", "ml-IN", "te-IN", "ta-IN")


def _tokenization_statistics(
    tokenizer: Any, rows: list[Example], max_length: int
) -> dict[str, Any]:
    lengths: list[int] = []
    unknown_tokens = 0
    truncated = 0
    for row in rows:
        token_ids = tokenizer.encode(
            unicodedata.normalize("NFKC", row.utterance), add_special_tokens=True
        )
        lengths.append(len(token_ids))
        unknown_tokens += token_ids.count(tokenizer.unk_token_id)
        truncated += int(len(token_ids) > max_length)
    ordered = sorted(lengths)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered)) - 1))
    return {
        "examples": len(rows),
        "mean_tokens": statistics.mean(lengths),
        "median_tokens": statistics.median(lengths),
        "p95_tokens": ordered[p95_index],
        "maximum_tokens": max(lengths),
        "unknown_tokens": unknown_tokens,
        "examples_over_max_length": truncated,
        "truncation_rate": truncated / len(rows),
    }


def _expected_manifest(
    locale: str,
    train_rows: list[Example],
    vocabulary_size: int,
    character_coverage: float,
) -> dict[str, Any]:
    normalized = [unicodedata.normalize("NFKC", row.utterance) for row in train_rows]
    return {
        "schema_version": 1,
        "locale": locale,
        "algorithm": "sentencepiece_unigram",
        "requested_vocabulary_size": vocabulary_size,
        "character_coverage": character_coverage,
        "byte_fallback": True,
        "normalization": "nfkc",
        "lowercasing": False,
        "training_split": "train",
        "training_examples": len(train_rows),
        "training_rows_sha256": rows_sha256(train_rows),
        "training_characters_nfkc": sum(len(text) for text in normalized),
        "training_utf8_bytes_nfkc": sum(len(text.encode("utf-8")) for text in normalized),
        "trainer_threads": 1,
        "shuffle_input_sentence": False,
        "special_tokens": {
            "pad_token": "<pad>",
            "pad_token_id": 0,
            "unk_token": "<unk>",
            "unk_token_id": 1,
            "bos_token": "<s>",
            "bos_token_id": 2,
            "eos_token": "</s>",
            "eos_token_id": 3
        },
    }


def train_locale_tokenizer(
    locale: str,
    rows: list[Example],
    output_dir: Path,
    vocabulary_size: int,
    character_coverage: float,
    max_length: int,
    overwrite: bool,
) -> dict[str, Any]:
    try:
        import sentencepiece as spm
        from sentencepiece import sentencepiece_model_pb2
        from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
        from tokenizers.models import Unigram
        from transformers import PreTrainedTokenizerFast
    except ImportError as error:
        raise RuntimeError(
            "Controlled tokenizer training requires sentencepiece and transformers."
        ) from error

    train_rows = get_split(rows, "train")
    expected = _expected_manifest(locale, train_rows, vocabulary_size, character_coverage)
    manifest_path = output_dir / "controlled_tokenizer_manifest.json"
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if previous.get(key) != value:
                raise RuntimeError(
                    f"Existing {locale} tokenizer does not match the requested protocol: {key}"
                )
        return previous

    output_dir.mkdir(parents=True, exist_ok=True)
    source_dir = output_dir / "sentencepiece_source"
    source_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = source_dir / "train_only.txt"
    corpus_path.write_text(
        "\n".join(unicodedata.normalize("NFKC", row.utterance) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    model_prefix = source_dir / "controlled"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        model_type="unigram",
        vocab_size=vocabulary_size,
        character_coverage=character_coverage,
        normalization_rule_name="nfkc",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        byte_fallback=True,
        hard_vocab_limit=True,
        num_threads=1,
        shuffle_input_sentence=False,
        input_sentence_size=0,
    )
    corpus_path.unlink()
    model_path = model_prefix.with_suffix(".model")
    model_proto = sentencepiece_model_pb2.ModelProto()
    model_proto.ParseFromString(model_path.read_bytes())
    vocabulary = [(piece.piece, piece.score) for piece in model_proto.pieces]
    backend = Tokenizer(
        Unigram(
            vocabulary,
            model_proto.trainer_spec.unk_id,
            model_proto.trainer_spec.byte_fallback,
        )
    )
    precompiled_charsmap = model_proto.normalizer_spec.precompiled_charsmap
    normalization_steps = []
    if precompiled_charsmap:
        normalization_steps.append(normalizers.Precompiled(precompiled_charsmap))
    normalization_steps.append(normalizers.Replace(Regex(" {2,}"), " "))
    backend.normalizer = normalizers.Sequence(normalization_steps)
    backend.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="always", split=True
    )
    backend.decoder = decoders.Sequence(
        [
            decoders.Metaspace(replacement="▁", prepend_scheme="always"),
            decoders.ByteFallback(),
            decoders.Fuse(),
        ]
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> <s> $B </s>",
        special_tokens=[("<s>", 2), ("</s>", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=max_length,
        padding_side="right",
        truncation_side="right",
        clean_up_tokenization_spaces=False,
    )
    tokenizer.save_pretrained(output_dir)
    if len(tokenizer) != vocabulary_size:
        raise RuntimeError(
            f"{locale} tokenizer has {len(tokenizer)} entries; expected {vocabulary_size}"
        )
    expected_special_ids = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
    actual_special_ids = {
        "pad": tokenizer.pad_token_id,
        "unk": tokenizer.unk_token_id,
        "bos": tokenizer.bos_token_id,
        "eos": tokenizer.eos_token_id,
    }
    if actual_special_ids != expected_special_ids:
        raise RuntimeError(f"{locale} tokenizer special IDs differ: {actual_special_ids}")

    split_statistics = {
        split: _tokenization_statistics(tokenizer, get_split(rows, split), max_length)
        for split in ("train", "dev", "test")
    }
    if any(values["unknown_tokens"] for values in split_statistics.values()):
        raise RuntimeError(f"{locale} tokenizer produced unknown tokens despite byte fallback")
    manifest = {
        **expected,
        "actual_vocabulary_size": len(tokenizer),
        "sentencepiece_model": str(model_path.resolve()),
        "sentencepiece_model_sha256": file_sha256(model_path),
        "tokenizer_config_sha256": file_sha256(output_dir / "tokenizer_config.json"),
        "split_statistics": split_statistics,
    }
    atomic_json(manifest_path, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train matched monolingual tokenizers using MASSIVE train text only."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/massive_full/1.1/data"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("artifacts/controlled_tokenizers")
    )
    parser.add_argument("--locales", nargs="+", default=list(DEFAULT_LOCALES))
    parser.add_argument("--vocabulary-size", type=int, default=4000)
    parser.add_argument("--character-coverage", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    locale_rows = {
        locale: load_massive(
            args.data_root / f"{locale}.jsonl",
            expected_locale=locale,
        )
        for locale in args.locales
    }
    reference = {row.id: (row.intent, row.split) for row in locale_rows[args.locales[0]]}
    for locale, rows in locale_rows.items():
        alignment = {row.id: (row.intent, row.split) for row in rows}
        if alignment != reference:
            raise RuntimeError(
                f"{locale} does not have the same aligned ID/intent/split inventory"
            )
    manifests = {}
    for locale, rows in locale_rows.items():
        manifests[locale] = train_locale_tokenizer(
            locale=locale,
            rows=rows,
            output_dir=args.output_root / locale,
            vocabulary_size=args.vocabulary_size,
            character_coverage=args.character_coverage,
            max_length=args.max_length,
            overwrite=args.overwrite,
        )
    atomic_json(
        args.output_root / "controlled_tokenizers_manifest.json",
        {
            "schema_version": 1,
            "locales": args.locales,
            "aligned_id_intent_split_inventory": True,
            "tokenizers": manifests,
        },
    )


if __name__ == "__main__":
    main()
