"""Share of unseen target test words that fall inside annotated slot spans (data only, CPU).

A test word is unseen if its NFKC form (whitespace tokens) does not occur in the training split of its language.
Output: analysis/southasian/unseen_slots.json
"""
from __future__ import annotations

from collections import Counter
import json
import re
import unicodedata

from langgap.paths import REPO_ROOT


ROOT = REPO_ROOT
DATA = ROOT / "data" / "raw" / "massive_full" / "1.1" / "data"
OUT = ROOT / "analysis" / "southasian" / "unseen_slots.json"
LANGS = ["hi-IN", "bn-BD", "ur-PK", "ta-IN", "te-IN", "kn-IN", "ml-IN"]
SLOT = re.compile(r"\[[^:\[\]]+\s*:\s*([^\[\]]*)\]")


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def main() -> None:
    report: dict[str, dict[str, float | int]] = {}
    for locale in LANGS:
        rows = [json.loads(line) for line in (DATA / f"{locale}.jsonl").open(encoding="utf-8")]
        train_vocab = {word for row in rows if row["partition"] == "train" for word in norm(row["utt"]).split()}
        unseen_tokens = 0
        unseen_slot_tokens = 0
        unseen_types: set[str] = set()
        unseen_slot_types: set[str] = set()
        unseen_items = 0
        unseen_slot_items = 0
        unseen_only_slot_items = 0
        reconstruction_mismatches = 0

        for row in rows:
            if row["partition"] != "test":
                continue
            utterance = norm(row["utt"])
            annotated = norm(row["annot_utt"])
            reconstructed = SLOT.sub(lambda match: match.group(1), annotated)
            if " ".join(reconstructed.split()) != " ".join(utterance.split()):
                reconstruction_mismatches += 1
            slot_counts = Counter(
                word for match in SLOT.finditer(annotated) for word in match.group(1).split()
            )
            item_unseen = [word for word in utterance.split() if word not in train_vocab]
            item_slot_unseen = [word for word, count in slot_counts.items() if word not in train_vocab for _ in range(count)]
            unseen_tokens += len(item_unseen)
            unseen_slot_tokens += len(item_slot_unseen)
            unseen_types.update(item_unseen)
            unseen_slot_types.update(item_slot_unseen)
            if item_unseen:
                unseen_items += 1
                if item_slot_unseen:
                    unseen_slot_items += 1
                if Counter(item_unseen) == Counter(item_slot_unseen):
                    unseen_only_slot_items += 1

        report[locale] = {
            "unseen_test_token_occurrences": unseen_tokens,
            "unseen_slot_token_occurrences": unseen_slot_tokens,
            "unseen_occurrences_in_slots_pct": round(100 * unseen_slot_tokens / unseen_tokens, 2),
            "distinct_unseen_word_forms": len(unseen_types),
            "distinct_unseen_slot_word_forms": len(unseen_slot_types),
            "distinct_unseen_forms_in_slots_pct": round(100 * len(unseen_slot_types) / len(unseen_types), 2),
            "test_items_with_unseen_words": unseen_items,
            "unseen_items_with_any_unseen_slot_word_pct": round(100 * unseen_slot_items / unseen_items, 2),
            "unseen_items_with_all_unseen_words_in_slots_pct": round(100 * unseen_only_slot_items / unseen_items, 2),
            "annotation_reconstruction_mismatches": reconstruction_mismatches,
        }

    totals = {
        "unseen_test_token_occurrences": sum(v["unseen_test_token_occurrences"] for v in report.values()),
        "unseen_slot_token_occurrences": sum(v["unseen_slot_token_occurrences"] for v in report.values()),
        "distinct_unseen_word_forms": sum(v["distinct_unseen_word_forms"] for v in report.values()),
        "distinct_unseen_slot_word_forms": sum(v["distinct_unseen_slot_word_forms"] for v in report.values()),
        "test_items_with_unseen_words": sum(v["test_items_with_unseen_words"] for v in report.values()),
    }
    totals["unseen_occurrences_in_slots_pct"] = round(
        100 * totals["unseen_slot_token_occurrences"] / totals["unseen_test_token_occurrences"], 2
    )
    totals["distinct_unseen_forms_in_slots_pct"] = round(
        100 * totals["distinct_unseen_slot_word_forms"] / totals["distinct_unseen_word_forms"], 2
    )
    report["aggregate"] = totals
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
