#!/bin/bash
#SBATCH --job-name=lf-routing
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --time=01:00:00
#SBATCH --output=lf-routing-%j.out
# E4: 2 vLLM replicas behind the router; random vs round-robin vs adapter-aware, uniform vs Zipf.
# With 1 GPU (or a MIG slice) both replicas share it (labeled shared_gpu=1).
# With 2 GPUs (sbatch --qos=normal --gres=gpu:2 ...) each replica gets its own.
source "$SLURM_SUBMIT_DIR/config.sh"
source "$LF_ROOT/slurm/common.sh"
lf_setup

RATE=${RATE:-12}
ML=${MAX_LORAS:-8}
N=${N_ADAPTERS:-32}
P0=$REPLICA_PORT0; P1=$((REPLICA_PORT0 + 1))
URLS=http://127.0.0.1:$P0,http://127.0.0.1:$P1

IFS=',' read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-0}"
if [ "${#DEVS[@]}" -ge 2 ]; then
  SHARED=0; MEM=${GPU_MEM:-0.85}; D0=${DEVS[0]}; D1=${DEVS[1]}; RATE_E4=${RATE_E4:-$((RATE * 2))}
else
  SHARED=1; MEM=${GPU_MEM:-0.40}; D0=""; D1=""; RATE_E4=${RATE_E4:-$RATE}
fi
echo "[lf] E4: shared_gpu=$SHARED mem=$MEM rate=$RATE_E4"

start_redis
start_kafka
start_vllm 0 "$P0" "$MEM" "$ML" "$D0"
MEM1=$MEM; [ "$SHARED" = 1 ] && MEM1=${GPU_MEM1:-$MEM}   # shared GPU: replica 1 budget includes replica 0
start_vllm 1 "$P1" "$MEM1" "$ML" "$D1"
start_router "$ML" "$URLS"

for dist in uniform zipf; do
  tid=e4-$dist-n$N-r$RATE_E4
  gen_trace "$tid" --n-adapters "$N" --rate "$RATE_E4" --dist "$dist"
  for pol in random round_robin aware; do   # same Kafka trace replayed for each policy
    run_one "$JOB-$tid-$pol" "$tid" E4 "$pol" "$URLS" n_adapters="$N" rate="$RATE_E4" dist="$dist" max_loras="$ML" replicas=2 adapter_kind=random shared_gpu="$SHARED"
  done
done

stop_router; stop_vllm_all
run_analysis
echo "[lf] done. Results in $OUT; charts in $OUT/analysis/charts"
