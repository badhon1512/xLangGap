# Data

Not tracked by git. Download MASSIVE 1.1 (`amazon-massive-dataset-1.1.tar.gz`, CC BY 4.0) and extract it so that

    data/raw/massive_full/1.1/data/<locale>.jsonl

exists for all 52 locales. `langgap data build_cluster_experiments` then writes the processed splits used by the
experiments:

- `processed/massive8/`: English (en-US) and the seven South Asian locales (bn-BD, hi-IN, kn-IN, ml-IN, ta-IN,
  te-IN, ur-PK)
- `processed/massive_quality/`: test subsets for the localization-quality analysis

Further derived sets (back-translated `massive8_bt`, round-trip `massive8_rt`, delexicalized `massive8_delex`,
NFKC `massive8_nfkc`, learning-curve `massive_lc`) are written by the commands in `langgap translation` and
`langgap data`.

## SIB-200 (second benchmark)

`langgap classical tfidf_sib200` expects SIB-200 (Adelani et al., 2024; CC BY-SA 4.0; `Davlan/sib200` on the Hugging
Face Hub, revision `38977a667f6fc264d5c26ec57a01e16db040b358`) as

    data/raw/sib200/<lang>/{train,dev,test}.tsv

for all 205 languages (for example `eng_Latn`, `ben_Beng`). It writes `processed/sib200/<lang>.jsonl` in the format of
the MASSIVE splits.
