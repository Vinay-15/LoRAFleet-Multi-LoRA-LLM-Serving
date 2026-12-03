#!/bin/bash
#SBATCH --job-name=lf-adapters
#SBATCH --partition=atesting_a100
#SBATCH --qos=testing
#SBATCH --gres=gpu:1
#SBATCH --ntasks=8
#SBATCH --time=01:00:00
#SBATCH --output=lf-adapters-%j.out
# 100 random adapters (rank 16) + 3 quickly trained adapters (sql, summ, math).
source "$SLURM_SUBMIT_DIR/config.sh"
set -eo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$ENV_DIR/bin/python
mkdir -p "$ADAPTER_DIR"

$PY "$LF_ROOT/adapters/make_random_adapters.py" --base "$MODEL_DIR" --out "$ADAPTER_DIR" --n "${N_RANDOM:-100}"
for task in sql summ math; do
  $PY "$LF_ROOT/adapters/train_adapter.py" --task $task --base "$MODEL_DIR" --out "$ADAPTER_DIR/$task" --steps "${STEPS:-150}" \
    || echo "[lf] training $task failed; E5 will be skipped"
done
ls "$ADAPTER_DIR" | head; echo "total: $(ls "$ADAPTER_DIR" | wc -l) adapters"
