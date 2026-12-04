#!/bin/bash
# One-time setup on Alpine. Run from the repo root on a compile node (not a login node):
#   acompile --ntasks=4 --time=02:00:00
#   bash scripts/setup_alpine.sh
# Pulls the container images, builds the Python env, downloads the model and datasets.
set -eo pipefail
source "$(pwd)/config.sh"
mkdir -p "$SIF_DIR" "$ADAPTER_DIR" "$OUT" "$HF_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$VLLM_CACHE_ROOT" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
[ -z "$EXISTING_MODEL_DIR" ] && mkdir -p "$(dirname "$MODEL_DIR")"
module load anaconda 2>/dev/null || true

echo "== 1/5 Python env ($ENV_DIR)"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  conda create -y -p "$ENV_DIR" python=3.11 openjdk=17 -c conda-forge
fi
"$ENV_DIR/bin/pip" install -q -r requirements.txt
# Training deps (torch etc.) are only needed to retrain adapters: INSTALL_TRAIN=1 bash scripts/setup_alpine.sh
[ "${INSTALL_TRAIN:-0}" = 1 ] && "$ENV_DIR/bin/pip" install -q -r requirements-train.txt

echo "== 2/5 Container images ($SIF_DIR)  (vLLM is large: allow 15-30 min)"
[ -f "$SIF_DIR/redis.sif" ] || apptainer pull "$SIF_DIR/redis.sif" "$REDIS_IMAGE"
[ -f "$SIF_DIR/kafka.sif" ] || apptainer pull "$SIF_DIR/kafka.sif" "$KAFKA_IMAGE"
[ -f "$SIF_DIR/vllm.sif" ] || apptainer pull "$SIF_DIR/vllm.sif" "$VLLM_IMAGE"
if [ -n "$LF_IMAGE" ] && [ ! -f "$SIF_DIR/lorafleet.sif" ]; then apptainer pull "$SIF_DIR/lorafleet.sif" "$LF_IMAGE"; fi
apptainer exec "$SIF_DIR/vllm.sif" vllm --version || true

echo "== 3/5 Base model: $MODEL_DIR"
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "   found existing model (used read-only; nothing is written there)"
  ls "$MODEL_DIR" | grep -E "safetensors|config.json|tokenizer" || true
elif [ -n "$EXISTING_MODEL_DIR" ]; then
  echo "   ERROR: EXISTING_MODEL_DIR=$EXISTING_MODEL_DIR has no config.json; fix the path in config.sh"; exit 1
else
  "$ENV_DIR/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('$BASE_MODEL_ID', local_dir='$MODEL_DIR', allow_patterns=['*.json', '*.safetensors', '*.txt', 'merges.txt', 'vocab.json'])"
fi

echo "== 4/5 Adapters -> $ADAPTER_DIR"
bash scripts/prep_adapters.sh

if [ "${INSTALL_TRAIN:-0}" = 1 ]; then
  echo "== 5/5 Training datasets -> $HF_HOME (only for retraining)"
  "$ENV_DIR/bin/python" -c "from datasets import load_dataset; [print(r, len(load_dataset(r, c, split='train'))) for r, c in [('b-mc2/sql-create-context', None), ('knkarthick/dialogsum', None), ('openai/gsm8k', 'main')]]"
fi
echo "Setup done. Next: sbatch slurm/smoke_cpu.sbatch"
