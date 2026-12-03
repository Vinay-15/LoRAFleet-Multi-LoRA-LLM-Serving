#!/bin/bash
# One-time setup on Alpine. Run from the repo root on a compile node (not a login node):
#   acompile --ntasks=4 --time=02:00:00
#   bash scripts/setup_alpine.sh
# Pulls the container images, builds the Python env, downloads the model and datasets.
set -eo pipefail
source "$(pwd)/config.sh"
mkdir -p "$SIF_DIR" "$ADAPTER_DIR" "$OUT" "$HF_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$VLLM_CACHE_ROOT" "$(dirname "$MODEL_DIR")"
module load anaconda 2>/dev/null || true

echo "== 1/4 Python env ($ENV_DIR)"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  conda create -y -p "$ENV_DIR" python=3.11 openjdk=17 -c conda-forge
fi
"$ENV_DIR/bin/pip" install -q -r requirements.txt -r requirements-train.txt

echo "== 2/4 Container images ($SIF_DIR)  (vLLM is large: allow 15-30 min)"
[ -f "$SIF_DIR/redis.sif" ] || apptainer pull "$SIF_DIR/redis.sif" "$REDIS_IMAGE"
[ -f "$SIF_DIR/kafka.sif" ] || apptainer pull "$SIF_DIR/kafka.sif" "$KAFKA_IMAGE"
[ -f "$SIF_DIR/vllm.sif" ] || apptainer pull "$SIF_DIR/vllm.sif" "$VLLM_IMAGE"
if [ -n "$LF_IMAGE" ] && [ ! -f "$SIF_DIR/lorafleet.sif" ]; then apptainer pull "$SIF_DIR/lorafleet.sif" "$LF_IMAGE"; fi
apptainer exec "$SIF_DIR/vllm.sif" vllm --version || true

echo "== 3/4 Base model -> $MODEL_DIR"
"$ENV_DIR/bin/python" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$BASE_MODEL_ID", local_dir="$MODEL_DIR", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json"])
EOF

echo "== 4/4 Training datasets -> $HF_HOME"
"$ENV_DIR/bin/python" - <<'EOF'
from datasets import load_dataset
for repo, cfg in [("b-mc2/sql-create-context", None), ("knkarthick/dialogsum", None), ("openai/gsm8k", "main")]:
    ds = load_dataset(repo, cfg, split="train")
    print(repo, len(ds))
EOF
echo "Setup done. Next: sbatch slurm/smoke_cpu.sbatch"
