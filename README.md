# Reading Language Gaps with a No-Pretraining Baseline

Code and results for *Reading Language Gaps with a No-Pretraining Baseline: English and Seven South Asian Languages
on MASSIVE*.

A model that scores higher in English than in another language may owe the difference to its pretraining, or to the
task data, the tokenizer or the benchmark itself. This project separates these sources by training the same models on
the same items from released checkpoints and from random weights.

- **Task:** 60-way intent classification on MASSIVE 1.1
- **Languages:** English, Hindi, Bengali, Urdu, Tamil, Telugu, Kannada and Malayalam
- **Models:** Gemma-3-270M, Qwen3-0.6B, XLM-R and MuRIL, with TF-IDF and linear SVM classifiers as a reference
- **Measure:** English minus target Macro-F1, with paired bootstrap intervals that resample items and seeds

## Experimental conditions

| Condition | Weights | Tokenizer |
|---|---|---|
| A, A+ | Released checkpoint | Released |
| B, B+ | Random | Released |
| C, C+ | Random | One per language (4,000 entries), trained on the task data |

A, B and C train for 5 epochs at a learning rate of 2e-5. A+, B+ and C+ train for 15 epochs at a rate selected on the
development set from {2e-5, 1e-4, 3e-4}. Every setting uses seeds 42, 43 and 44.

## Installation

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # analysis only
pip install -e ".[all]"              # with training, translation and development tools
```

Training needs a CUDA GPU. The analyses run on a CPU.

## Data

Download [MASSIVE 1.1](https://github.com/alexa/massive) and extract it so that
`data/raw/massive_full/1.1/data/<locale>.jsonl` exists. See [data/README.md](data/README.md) for the derived datasets.

## Usage

All commands share one entry point and run from the repository root:

```bash
langgap list                         # all commands with a short description
langgap list stats                   # commands of one group
langgap <group> <command> --help     # options of one command
```

| Group | Purpose |
|---|---|
| `data` | Build the processed splits, configurations and test subsets |
| `tokenizers` | Train the per-language tokenizers |
| `models` | Train and evaluate the neural models |
| `classical` | Train the TF-IDF classifiers |
| `translation` | Back-translation, round-trip translation and chrF |
| `cluster` | Build Slurm task lists and run the GPU workers |
| `stats` | Bootstrap intervals and the main comparisons |
| `analysis` | Further analyses and robustness checks |
| `paper` | Generate tables and figures |

### Reproducing the experiments

```bash
# 1. Processed data and configurations
langgap data build_cluster_experiments

# 2. Neural models: check one run, then build the full task list and start the workers
langgap train --data data/processed/massive8/bn-BD.jsonl --config configs/cluster/full/A_plus.json --dry-run
langgap cluster build_cg_complete_tasks --dry
langgap cluster worker --help

# 3. TF-IDF classifiers
langgap classical run_tfidf_grid

# 4. Statistics
langgap stats bootstrap_gaps tfidf
langgap stats table3_cg
```

Workers share one task list and resume interrupted runs, so several can run on the same GPU.

## Results

The repository contains the test predictions and scores of the reported runs, the computed statistics, the
machine-translated data and the per-language tokenizers. Model checkpoints are not included.

| Path | Content |
|---|---|
| `results/predictions/runs.csv` | One row per neural run: model revision, seed, learning rate, best epoch and scores |
| `results/predictions/<setting>.csv.gz` | Gold and predicted intent for every test item, one column per run |
| `results/cluster/tfidf/` | Predictions of the TF-IDF classifiers |
| `results/cluster/stats/` | Gaps, contrasts and intervals |
| `configs/runs.csv` | The training configuration behind each setting and model |
| `data/translations/` | Back-translated and round-trip English |

The main statistics can be recomputed without training. Unpack the predictions first, then run a command from the
table below:

```bash
langgap data unpack_predictions      # restores the run folders under results/cluster/
langgap stats table3_cg
```

| Result | Command | Output |
|---|---|---|
| Checkpoint effect | `langgap stats table3_cg` | `results/cluster/stats/table3_cg.json` |
| TF-IDF gaps | `langgap stats bootstrap_gaps tfidf` | `results/cluster/stats/tfidf_gaps.json` |
| Comparison with 30-epoch training | `langgap analysis checkpoint_vs_ep30_cg` | `results/cluster/stats/checkpoint_vs_ep30_cg.json` |
| Training on judge-approved items | `langgap analysis quality_cg` | `results/cluster/stats/quality_cg.json` |
| Back-translation by language | `langgap analysis bt_perlang_cg` | `results/cluster/stats/bt_perlang_cg.json` |
| Slot values replaced | `langgap analysis delex_checkpoint_cg` | `results/cluster/stats/delex_checkpoint_cg.json` |
| Item overlap between conditions | `langgap analysis item_overlap_cg` | `results/cluster/stats/item_overlap_cg.json` |
| TF-IDF gaps in 45 languages | `langgap analysis tfidf45_robustness` | `analysis/southasian_fp32/tfidf45_robustness.json` |

Settings and files ending in `_cg` use the common learning-rate grid given above.

## Repository structure

```
src/langgap/    Python package, one module per command
configs/        training configurations
artifacts/      per-language tokenizers
results/        predictions, scores and statistics
analysis/       further analyses and diagnostics
data/           translated data and instructions for obtaining MASSIVE
tests/          unit tests
```

Run the tests with `pytest`.

## License

The code is released under the [MIT License](LICENSE). Datasets and models keep their own licenses: MASSIVE 1.1 is
released under CC BY 4.0 and NLLB-200, used for back-translation, under CC BY-NC 4.0. The translated data in
`data/translations/` are released under CC BY-NC 4.0.
