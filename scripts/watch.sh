#!/bin/bash
# Live "behind the scenes" view of a running LoRAFleet job (demo, smoke test or experiment).
# Run it on the job's node, from the repo root:
#   srun --jobid=<JOBID> --overlap --pty bash -l
#   cd <repo> && bash scripts/watch.sh <JOBID>
# Refreshes every 2 s. Ctrl+C stops watching only; the job keeps running.
source "$(pwd)/config.sh"
JOB=${1:-$SLURM_JOB_ID}
[ -z "$JOB" ] && { echo "usage: bash scripts/watch.sh <JOBID>"; exit 1; }
num=${JOB//[!0-9]/}
BASE=$((20000 + (num % 400) * 100))
REDIS=$BASE; KAFKA=$((BASE + 1)); ROUTER=$((BASE + 3)); R0=$((BASE + 10)); R1=$((BASE + 11))
RUN_DIR=$LF_DATA/runs/$JOB
RCLI="apptainer exec $SIF_DIR/redis.sif redis-cli -p $REDIS"

while true; do
  out=$(
    echo "LoRAFleet job $JOB   $(date +%T)   ports: redis=$REDIS kafka=$KAFKA router=$ROUTER replicas=$R0,$R1"
    echo
    echo "── GPU"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null \
      || echo "  (no GPU on this node: smoke test uses mock replicas)"
    for p in $R0 $R1; do
      m=$(curl -s --max-time 1 "http://127.0.0.1:$p/metrics") || continue
      [ -z "$m" ] && continue
      run=$(echo "$m" | awk '/^vllm:num_requests_running/ {s+=$NF} END {print s+0}')
      wt=$(echo "$m" | awk '/^vllm:num_requests_waiting/ {s+=$NF} END {print s+0}')
      kv=$(echo "$m" | awk '/^vllm:(gpu|kv)_cache_usage_perc/ {s+=$NF} END {printf "%.0f%%", (s+0)*100}')
      lora=$(echo "$m" | grep '^vllm:lora_requests_info' | tail -1 | sed -n -E 's/.*running_lora_adapters="([^"]*)".*/\1/p')
      echo "── replica :$p   running=$run  waiting=$wt  kv_cache=$kv"
      echo "   adapters in the current batch: [${lora}]"
    done
    echo
    echo "── Router (policy, in-flight, adapters it believes are on each GPU)"
    curl -s --max-time 1 "http://127.0.0.1:$ROUTER/stats" | python3 -c '
import json, sys
try:
    s = json.load(sys.stdin)
except Exception:
    print("  router not up"); sys.exit()
for k in sorted(x for x in s if x.startswith("replica_")):
    r = s[k]
    print("  %s: inflight=%-3s hot(%d)=%s" % (k, r["inflight"], len(r["hot_adapters"]), r["hot_adapters"]))
' 2>/dev/null || echo "  router not up"
    echo
    echo "── Redis live counters per run (requests, estimated adapter swaps, split across replicas)"
    for k in $($RCLI --scan --pattern "run:*" 2>/dev/null | grep -v prewarm | sort); do
      echo "  ${k#run:}: $($RCLI hgetall "$k" 2>/dev/null | paste -sd' ' | sed 's/ \([0-9]*\) / \1  /g')"
    done
    echo
    echo "── Client (last lines)"
    tail -n 4 "$RUN_DIR/logs/client.log" 2>/dev/null || echo "  no client output yet"
  )
  clear
  echo "$out"
  [ "${ONCE:-0}" = 1 ] && break
  sleep 2
done
