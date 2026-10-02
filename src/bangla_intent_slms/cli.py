from __future__ import annotations

import argparse

from .data import DEFAULT_DATA_PATH
from .model_registry import DEFAULT_REGISTRY_PATH, load_registry
from .runner import run_prompting


STRATEGIES = ["zero_label", "zero_description", "fixed_fewshot", "retrieval_fewshot"]
LANGUAGES = ["english", "bengali", "bilingual"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate small open-weight LMs on Bengali MASSIVE intent prompting."
    )
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, default="zero_description")
    parser.add_argument("--prompt-language", choices=LANGUAGES, default="bilingual")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--registry-path", default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--output-dir", default="results/prompting")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--retrieval-k", type=int, default=8)
    parser.add_argument("--fixed-examples-per-intent", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--subset-size",
        type=int,
        help="Select an exact-size intent-stratified subset (preferred over --limit).",
    )
    parser.add_argument("--save-prompts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = load_registry(args.registry_path)
    if args.model_key not in registry:
        parser.error(
            f"unknown --model-key {args.model_key!r}; choose from {', '.join(sorted(registry))}"
        )
    prediction_path, metrics_path = run_prompting(args)
    print(f"Predictions: {prediction_path}")
    print(f"Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

