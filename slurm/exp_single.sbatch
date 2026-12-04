#!/bin/bash
#SBATCH --job-name=lf-single
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --time=01:00:00
#SBATCH --output=lf-single-%j.out
# Single replica: E1 (adapter scaling), E3 (skewed traffic), E5 (trained vs random), E2 (GPU slots).
# Fits in the 1-hour gpu-testing limit on a 20 GB MIG slice. For a full A100: sbatch --qos=normal --gres=gpu:1 ...
source "$SLURM_SUBMIT_DIR/config.sh"
source "$LF_ROOT/slurm/common.sh"
lf_setup

RATES=${RATES:-"4 12"}        # E1 request rates (req/s); RATE must be one of them
RATE=${RATE:-12}              # rate for E2, E3, E5
ML=${MAX_LORAS:-8}            # GPU adapter slots for E1/E3/E5
N_MID=${N_MID:-32}            # adapter count for E2/E3
E1_COUNTS=${E1_COUNTS:-"1 8 32 100"}
E2_SLOTS=${E2_SLOTS:-"2 16"}  # extra --max-loras values (ML is reused from E1)
MEM=${GPU_MEM:-0.85}
PORT=$REPLICA_PORT0
R0=http://127.0.0.1:$PORT

start_redis
start_kafka
start_vllm 0 "$PORT" "$MEM" "$ML"
start_router "$ML" "$R0"

# E1: latency vs number of active adapters
for rate in $RATES; do
  for n in $E1_COUNTS; do
    tid=e1-n$n-r$rate
    gen_trace "$tid" --n-adapters "$n" --rate "$rate"
    run_one "$JOB-$tid" "$tid" E1 aware "$R0" n_adapters="$n" rate="$rate" dist=uniform max_loras="$ML" replicas=1 adapter_kind=random shared_gpu=0
  done
done

# E3: skewed (Zipf) traffic on one replica; the uniform baseline is the E1 run with the same n and rate
tid=e3-zipf-n$N_MID-r$RATE
gen_trace "$tid" --n-adapters "$N_MID" --rate "$RATE" --dist zipf
run_one "$JOB-$tid" "$tid" E3 aware "$R0" n_adapters="$N_MID" rate="$RATE" dist=zipf max_loras="$ML" replicas=1 adapter_kind=random shared_gpu=0

# E5: the team's 2 trained adapters vs 2 random adapters, identical arrivals and prompts (same seed)
if [ -f "$ADAPTER_DIR/customer_support/adapter_config.json" ] && [ -f "$ADAPTER_DIR/text_to_sql/adapter_config.json" ]; then
  gen_trace e5-trained-r$RATE --adapters customer_support,text_to_sql --rate "$RATE" --seed 11
  gen_trace e5-random-r$RATE --adapters rand-000,rand-001 --rate "$RATE" --seed 11
  run_one "$JOB-e5-trained" "e5-trained-r$RATE" E5 aware "$R0" n_adapters=2 rate="$RATE" dist=uniform max_loras="$ML" replicas=1 adapter_kind=trained shared_gpu=0
  run_one "$JOB-e5-random" "e5-random-r$RATE" E5 aware "$R0" n_adapters=2 rate="$RATE" dist=uniform max_loras="$ML" replicas=1 adapter_kind=random shared_gpu=0
else
  echo "[lf] trained adapters not found in $ADAPTER_DIR; skipping E5"
fi

# E2: GPU adapter slots. Restart vLLM per value and replay the E1 trace from Kafka.
gen_trace "e1-n$N_MID-r$RATE" --n-adapters "$N_MID" --rate "$RATE"
for ml in $E2_SLOTS; do
  stop_router; stop_vllm_all
  start_vllm 0 "$PORT" "$MEM" "$ml"
  start_router "$ml" "$R0"
  run_one "$JOB-e2-ml$ml-r$RATE" "e1-n$N_MID-r$RATE" E2 aware "$R0" n_adapters="$N_MID" rate="$RATE" dist=uniform max_loras="$ml" replicas=1 adapter_kind=random shared_gpu=0
done

stop_router; stop_vllm_all
run_analysis
echo "[lf] done. Results in $OUT; charts in $OUT/analysis/charts"
