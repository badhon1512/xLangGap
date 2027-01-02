#!/usr/bin/env bash
# Neural SIB-200 runs (langgap.models.sib200_neural): 4 models x conditions A, B x 8 languages x 5 folds, seed 42.
#
# Machine: one NVIDIA GPU, CUDA driver visible in Linux or WSL2 (`nvidia-smi` works), tested target RTX 3050 8 GB.
# Needs: Python 3.11 or later (langgap.core.common imports datetime.UTC), git, about 6 GB free disk
#        (venv ~4 GB with CUDA torch, model downloads ~4 GB in ~/.cache/huggingface; fold outputs are small because
#        model weights are deleted after each fold's predictions are written).
#        Gemma-3-270M is gated: accept its licence on huggingface.co and run `huggingface-cli login` first
#        (or export HF_TOKEN), otherwise every gemma fold fails and the others continue.
# Python packages: pip install -e ".[train,analysis]"  (torch>=2.2, transformers>=4.55,<5 tested with 4.57.6,
#        accelerate, tokenizers, sentencepiece, protobuf, lexicalrichness, scikit-learn, huggingface_hub)
#
# Resumable: run it again after an interruption; finished folds are skipped, an unfinished fold restarts.
# Progress: python -m langgap.models.sib200_neural status
# Output:   results/cluster/sib200_neural/<cond>/<lang>/<family>/seed42/{fold0..4,cv_predictions.jsonl,cv_summary.json}
#
# Qwen3-0.6B (596M parameters) with FP32 weights and AdamW needs about 9.5 GB for weights, gradients and optimizer
# state alone, so on an 8 GB card it is expected to fail with out-of-memory; it runs last and its failures are
# recorded in failure.json without stopping the rest. See the report for the options.
#
# Usage: bash scripts/run_sib200_neural.sh            # everything
#        bash scripts/run_sib200_neural.sh --families muril xlmr   # extra arguments go to `run`
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
if [ ! -d .venv-sib200 ]; then
  "$PYTHON" -m venv .venv-sib200
  .venv-sib200/bin/pip install --upgrade pip
  .venv-sib200/bin/pip install -e ".[train,analysis]" "transformers>=4.55,<5" huggingface_hub
fi
PY=.venv-sib200/bin/python
"$PY" -c "import sys; assert sys.version_info >= (3, 11), sys.version"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print(torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

if [ ! -f data/processed/sib200/tam_Taml.jsonl ]; then
  "$PY" -m langgap.models.sib200_neural fetch
fi
"$PY" -m pytest -q tests/test_sib200_neural.py

export TOKENIZERS_PARALLELISM=false
mkdir -p results/cluster/sib200_neural
"$PY" -m langgap.models.sib200_neural run --require-cuda --continue-on-error "$@" 2>&1 \
  | tee -a results/cluster/sib200_neural/run_$(date +%Y%m%d_%H%M%S).log
"$PY" -m langgap.models.sib200_neural status
