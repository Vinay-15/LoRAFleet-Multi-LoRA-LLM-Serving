# LoRAFleet settings for Alpine. Edit the top block; everything else derives from it.
export LF_ROOT=${LF_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}      # this repo
export LF_DATA=${LF_DATA:-/scratch/alpine/$USER/lorafleet}  # big files + results

export VLLM_IMAGE=${VLLM_IMAGE:-docker://vllm/vllm-openai:v0.32.0}  # same vLLM version the team already ran on Alpine
export VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:---enforce-eager}         # proven on the 20 GB MIG slice; saves memory with 2 replicas
export KAFKA_IMAGE=${KAFKA_IMAGE:-docker://apache/kafka:3.8.0}
export REDIS_IMAGE=${REDIS_IMAGE:-docker://redis:7.2}
export LF_IMAGE=${LF_IMAGE:-}   # e.g. docker://<dockerhub-user>/lorafleet:latest (optional; conda env is the fallback)
export BASE_MODEL_ID=${BASE_MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}

# Your existing model folder (the one with config.json + *.safetensors). LoRAFleet only READS it.
# Leave empty to download a fresh copy into $LF_DATA/models instead.
export EXISTING_MODEL_DIR=${EXISTING_MODEL_DIR:-}

# Derived paths
export SIF_DIR=$LF_DATA/sif
export ENV_DIR=$LF_DATA/env
export MODEL_DIR=${EXISTING_MODEL_DIR:-$LF_DATA/models/Qwen2.5-1.5B-Instruct}
export ADAPTER_DIR=$LF_DATA/adapters
export OUT=$LF_DATA/store          # results/, meta/, metrics/, traces/, analysis/
export HF_HOME=$LF_DATA/hf
export APPTAINER_CACHEDIR=$LF_DATA/apptainer-cache
export APPTAINER_TMPDIR=$LF_DATA/apptainer-tmp
export VLLM_CACHE_ROOT=$LF_DATA/cache/vllm
export XDG_CACHE_HOME=$LF_DATA/cache
# Every cache stays inside $LF_DATA: nothing shared with other projects, nothing in the small home quota
export CONDA_PKGS_DIRS=$LF_DATA/conda-pkgs
export PIP_CACHE_DIR=$LF_DATA/pip-cache
export PYTHONPATH=$LF_ROOT${PYTHONPATH:+:$PYTHONPATH}
