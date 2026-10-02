from __future__ import annotations

import argparse

from .data import DEFAULT_DATA_PATH
from .model_registry import DEFAULT_REGISTRY_PATH, load_registry
from .training import run_sft


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SFT + LoRA/QLoRA for Bengali intent detection")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--config", default="configs/sft.json")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--registry-path", default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--output-dir", default="results/finetuning")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--method",
        choices=("lora", "qlora"),
        help="Override the shared config's adapter method for this model/run.",
    )
    parser.add_argument("--resume-from-checkpoint")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry = load_registry(args.registry_path)
    if args.model_key not in registry:
        raise SystemExit(f"Unknown model key {args.model_key!r}; choose from {', '.join(registry)}")
    output_dir = run_sft(args)
    print(f"Training output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
