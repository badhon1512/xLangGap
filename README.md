# langgap

Code for *Reading Language Gaps with a No-Pretraining Baseline: English and Seven South Asian Languages on MASSIVE*.

The experiments compare English with seven South Asian locales of MASSIVE 1.1 (bn-BD, hi-IN, kn-IN, ml-IN,
ta-IN, te-IN, ur-PK) on intent classification. Four models (Gemma-3-270M, Qwen3-0.6B, XLM-R, MuRIL) are trained
from released checkpoints and from random weights, with the released tokenizer or a task-trained per-language
tokenizer. TF-IDF + linear SVM classifiers serve as a reference. All gaps are English minus target Macro-F1,
with seed-aware paired bootstrap intervals.

| Condition | Weights | Tokenizer | Schedule |
|---|---|---|---|
| A / A+ | checkpoint | released | 5 epochs at 2e-5 / 15 epochs, LR from {2e-5, 1e-4, 3e-4} on dev |
| B / B+ | random | released | same |
| C / C+ | random | per-language 4k unigram, trained on the task data | same |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[train,translation,analysis,dev]"      # analysis and tables only: pip install -e .
```

Python 3.10 or later. Training needs a CUDA GPU; every analysis and table runs on CPU from stored predictions.
Download MASSIVE 1.1 (`amazon-massive-dataset-1.1.tar.gz`) and extract it so that
`data/raw/massive_full/1.1/data/<locale>.jsonl` exists.

## Command line

One entry point, `langgap <group> <command> [args]`. Every command is a module `langgap.<group>.<command>` with
its own options (`--help`); commands run from the repository root, so paths are given relative to it.

```bash
langgap list                 # all commands with a one-line description
langgap list stats           # the commands of one group
langgap train --help         # alias for: langgap models classifier
```

| Group | Contents |
|---|---|
| `data` | build the experiment data, configs and test subsets; export predictions |
| `tokenizers` | train and check the per-language tokenizers (condition C, vocabulary sweep) |
| `models` | training and evaluation runner for all four models and conditions |
| `classical` | TF-IDF + linear SVM baselines |
| `translation` | NLLB back-translation, round trips, chrF |
| `cluster` | Slurm task lists and the GPU worker |
| `stats` | seed-aware paired bootstrap |
| `analysis` | analyses of the stored predictions |
| `paper` | generators of the paper's tables and figures |
| `core` | library code (data loading, labels, metrics, protocol checks); not commands |

The repository root is found from the installed package (or set `LANGGAP_ROOT`).

## Pipeline

```bash
# 1. data, per-language tokenizers, configs and the task list
langgap data build_cluster_experiments
langgap tokenizers train_controlled_tokenizers --help

# 2. training (one run; the cluster runs the full grid through the worker)
langgap train --data data/processed/massive8/bn-BD.jsonl --config configs/cluster/fp32/A.json --dry-run
langgap cluster build_cg_complete_tasks --dry        # common learning-rate grid, all four models
langgap cluster worker --help                         # GPU worker: pulls tasks from cluster/tasks.tsv

# 3. classical reference
langgap classical run_tfidf_grid

# 3b. second benchmark: TF-IDF on SIB-200 topic classification (205 languages; data/README.md says where to put it)
langgap classical tfidf_sib200
langgap analysis sib200_gaps

# 4. statistics and paper tables
langgap stats bootstrap_gaps tfidf
langgap stats table3_cg
langgap paper appendix_d_cg
```

Results are written under `results/cluster/` (runs, predictions, `stats/`) and the paper tables and figures
under `paper/submission_v2/`. On a Slurm cluster, start several `langgap cluster worker` processes per GPU
(see `--help` for `--gpu`, `--slot`, `--deadline` and `--tasks`); they share the task list and resume interrupted runs.

## Results layout

Tracked: the statistics and analysis outputs the paper reports (`results/cluster/stats/`, `analysis/southasian*/`),
the TF-IDF predictions (`results/cluster/tfidf/`) and the per-language tokenizers (`artifacts/`). Run directories
(checkpoints, per-seed predictions) are not tracked. Locations:

```
results/cluster/fp32/<cond>/<locale>/{gemma,qwen}/         decoder runs (FP32 master weights); scopes delex/, lc25/,
                                                           lc50/ (also the encoder runs), q_<loc>_{clean,control}/,
                                                           bt/, rt/, ep30/, vocab/
results/cluster/full/<cond>/<locale>/{xlmr,muril}/         encoder runs; bfloat16 decoder runs kept only for the
                                                           precision comparison (A, A_lr1e4, A_plus, B, B_plus, C, C_plus, C_ne, C_plus_ne)
results/cluster/q_<loc>_<kind>/<cond>/<locale>/{xlmr,muril}/  encoder runs on the localization-quality subsets
results/cluster/cgshlr/, fp32shlr/                         one shared learning rate per condition (check)
results/cluster/tfidf/                                     TF-IDF + linear SVM predictions (full, quality subsets, all52)
results/cluster/stats/                                     statistics on the common learning-rate grid (*_cg.json) and test_subsets.json
analysis/southasian_fp32/                                  FP32 analyses (bootstrap intervals, robustness, diagnostics)
analysis/southasian/                                       token and word statistics, judge agreement, precision comparison
release/predictions/                                       anonymized per-item predictions for release
```

Each run directory holds `*/final/seed{42,43,44}/test_predictions.jsonl`, `test_metrics.json`, the selected
configuration and the run manifest.

The tables and figures are written by `langgap paper ...` and `langgap analysis ...`. Four tables (data statistics,
learning-rate selection, precision comparison, TF-IDF feature sweep) and the method overview figure were made by
hand from these outputs; no script regenerates them.

## Layout

```
src/langgap/   package (one module per command, grouped as above)
configs/       training configs (configs/cluster/ is generated by step 1)
tests/         unit tests (pytest)
data/          MASSIVE 1.1 and processed splits (not tracked)
results/       runs, predictions and statistics (not tracked)
```

## License

Code: MIT License (see `LICENSE`). Data and models keep their own licenses: MASSIVE 1.1 is released under CC BY 4.0; the NLLB-200 model used for
back-translation is released under CC BY-NC 4.0.
