# Data

MASSIVE itself is not included. Download MASSIVE 1.1 (`amazon-massive-dataset-1.1.tar.gz`, CC BY 4.0) and extract it so that

    data/raw/massive_full/1.1/data/<locale>.jsonl

exists for all 52 locales. `langgap data build_cluster_experiments` then writes the processed splits used by the
experiments:

- `processed/massive8/`: English (en-US) and the seven South Asian locales (bn-BD, hi-IN, kn-IN, ml-IN, ta-IN,
  te-IN, ur-PK)
- `processed/massive_quality/`: test subsets for the localization-quality analysis

Further derived sets (back-translated `massive8_bt`, round-trip `massive8_rt`, delexicalized `massive8_delex`,
NFKC `massive8_nfkc`, learning-curve `massive_lc`) are written by the commands in `langgap translation` and
`langgap data`.

## Translated data

`translations/` holds the machine-translated English used in the back-translation analyses, as gzipped CSV files with
the columns `id`, `partition`, `intent` and `text`. The IDs, partitions and intents are those of MASSIVE.

- `translations/back_translation/<locale>.csv.gz`: each target-language utterance translated into English
- `translations/round_trip/<locale>.csv.gz`: each original English utterance translated into the target language and
  back into English

Both were produced with NLLB-200-distilled-1.3B (`facebook/nllb-200-distilled-1.3B`, revision
`7be3e24664b38ce1cac29b8aeed6911aa0cf0576`) and brought to the style of the original English: lowercase, without
sentence punctuation. They derive from MASSIVE (CC BY 4.0) and from NLLB-200 output, and are released under
CC BY-NC 4.0.
