# LoRAFleet settings for Alpine. Edit the top block; everything else derives from it.
export LF_ROOT=${LF_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}      # this repo
export LF_DATA=${LF_DATA:-/scratch/alpine/$USER/lorafleet}  # big files + results

export VLLM_IMAGE=${VLLM_IMAGE:-docker://vllm/vllm-openai:v0.32.0}  # same vLLM version the team already ran on Alpine
# Optional: reuse an existing vLLM install by pointing at its `vllm` executable, e.g.
#   /projects/$USER/vllm_env/bin/vllm   (find it with: conda activate <env>; which vllm)
# It is only executed; nothing is installed into it and all caches go to $LF_DATA.
# Leave empty to use a fresh container ($SIF_DIR/vllm.sif) instead.
export VLLM_BIN=${VLLM_BIN:-}
# Optional: an existing vLLM Apptainer image to run read-only, e.g. /projects/$USER/vllm-085.sif
# (it is only executed, never modified). Empty = pull a fresh image to $SIF_DIR/vllm.sif.
export VLLM_SIF=${VLLM_SIF:-/projects/viko1211/vllm-085.sif}
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:---enforce-eager}         # proven on the 20 GB MIG slice; saves memory with 2 replicas
export KAFKA_IMAGE=${KAFKA_IMAGE:-docker://apache/kafka:3.8.0}
export REDIS_IMAGE=${REDIS_IMAGE:-docker://redis:7.2}
export LF_IMAGE=${LF_IMAGE:-}   # e.g. docker://<dockerhub-user>/lorafleet:latest (optional; conda env is the fallback)
export BASE_MODEL_ID=${BASE_MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}

# Your existing model folder (the one with config.json + *.safetensors). LoRAFleet only READS it.
# Leave empty to download a fresh copy into $LF_DATA/models instead.
export EXISTING_MODEL_DIR=${EXISTING_MODEL_DIR:-/projects/viko1211/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306}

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
export TRITON_CACHE_DIR=$LF_DATA/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$LF_DATA/cache/inductor
# Every cache stays inside $LF_DATA: nothing shared with other projects, nothing in the small home quota
export CONDA_PKGS_DIRS=$LF_DATA/conda-pkgs
export PIP_CACHE_DIR=$LF_DATA/pip-cache
export PYTHONPATH=$LF_ROOT${PYTHONPATH:+:$PYTHONPATH}

# vLLM image actually used, and the folder to mount for the model. For a Hugging Face cache path
# (.../models--Org--Name/snapshots/<hash>) the whole models--Org--Name folder is mounted read-only,
# because the snapshot files are links into its blobs/ folder.
export VLLM_SIF_PATH=${VLLM_SIF:-$SIF_DIR/vllm.sif}
case "$MODEL_DIR" in
  */snapshots/*) export MODEL_MOUNT=${MODEL_DIR%%/snapshots/*} ;;
  *) export MODEL_MOUNT=$MODEL_DIR ;;
esac
