#!/bin/bash
#SBATCH --job-name=lf-smoke
#SBATCH --partition=atesting
#SBATCH --qos=testing
#SBATCH --ntasks=4
#SBATCH --time=00:30:00
#SBATCH --output=lf-smoke-%j.out
# No GPU: the whole pipeline (Kafka, Redis, router, client, sink, scraper, Spark) against 2 mock vLLM
# replicas. Run this first: it proves the containers and Kafka work before you spend GPU time.
# If the atesting partition is not available to you, run it on the MIG slice instead:
#   sbatch --partition=aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1 slurm/smoke_cpu.sbatch
source "$SLURM_SUBMIT_DIR/config.sh"
export OUT=$LF_DATA/smoke-store
source "$LF_ROOT/slurm/common.sh"
lf_setup
export DURATION=${DURATION:-30} MAX_TOKENS=32 WARMUP=5

P0=$REPLICA_PORT0; P1=$((REPLICA_PORT0 + 1))
URLS=http://127.0.0.1:$P0,http://127.0.0.1:$P1
start_redis
start_kafka
start_mock 0 "$P0" 8
start_mock 1 "$P1" 8
start_router 8 "$URLS"

for dist in uniform zipf; do
  gen_trace smoke-$dist --n-adapters 32 --rate 30 --dist "$dist"
  for pol in random round_robin aware; do
    run_one "$JOB-smoke-$dist-$pol" smoke-$dist E4 "$pol" "$URLS" n_adapters=32 rate=30 dist="$dist" max_loras=8 replicas=2 adapter_kind=mock shared_gpu=0
  done
done
stop_router; stop_vllm_all
run_analysis
echo "[lf] smoke test done: $OUT/analysis/summary.csv"
