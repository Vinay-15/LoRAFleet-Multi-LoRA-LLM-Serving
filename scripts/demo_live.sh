#!/bin/bash
# Live walkthrough for the demo video. Run INSIDE an interactive GPU session, from the repo root:
#   sinteractive --partition=aa100 --qos=gpu-testing --gres=gpu:a100_3g.20gb:1 --nodes=1 --ntasks=10 --time=01:00:00
#   bash scripts/demo_live.sh
# Brings the system up one component at a time, sends a request, replays one Kafka trace under
# each routing policy, runs Spark, then keeps everything running until you press Enter.
export LF_ROOT=$(pwd) USER=${USER:-$(id -un)}
source "$(pwd)/config.sh"
export OUT=$LF_DATA/demo-store            # kept apart from the experiment results
export DURATION=${DURATION:-30} WARMUP=${WARMUP:-5}
RATE=${RATE:-12}; N=${N_ADAPTERS:-32}
source "$LF_ROOT/slurm/common.sh"
lf_setup
set +e   # cosmetic steps may fail without stopping the demo; startup steps exit explicitly

step() { echo; echo "=================================================================="; echo "  $*"; echo "=================================================================="; }
P0=$REPLICA_PORT0; P1=$((REPLICA_PORT0 + 1))
URLS=http://127.0.0.1:$P0,http://127.0.0.1:$P1
REDIS_CLI="apptainer exec $SIF_DIR/redis.sif redis-cli -p $REDIS_PORT"
KBIN="apptainer exec --bind $RUN_DIR $SIF_DIR/kafka.sif /opt/kafka/bin"

step "1/8  Redis + Kafka (Apptainer containers from Docker Hub images)"
start_redis || exit 1
start_kafka || exit 1
$REDIS_CLI ping

step "2/8  Two vLLM replicas of Qwen2.5-1.5B-Instruct sharing one GPU, LoRA enabled"
start_vllm 0 "$P0" "${GPU_MEM:-0.40}" "${MAX_LORAS:-8}" || exit 1
start_vllm 1 "$P1" "${GPU_MEM1:-0.80}" "${MAX_LORAS:-8}" || exit 1
nvidia-smi 2>/dev/null | grep -E "MiB|MIG|A100" | head -8
curl -s "http://127.0.0.1:$P0/v1/models" | python3 -c "import json,sys; ids=[m['id'] for m in json.load(sys.stdin)['data']]; print(len(ids)-1, 'LoRA adapters registered on replica 0, e.g.', [i for i in ids if not i.startswith('rand')][:4], ids[-1])"

step "3/8  Adapter-aware router; Redis holds the adapter registry"
start_router "${MAX_LORAS:-8}" "$URLS" || exit 1
echo "registered adapters per replica (Redis):"
for i in 0 1; do echo "  replica $i: $($REDIS_CLI scard replica:$i:registered)"; done

step "4/8  One request through the router to the trained text_to_sql adapter"
curl -s -D /tmp/lf-demo-headers.$$ "http://127.0.0.1:$ROUTER_PORT/v1/completions" -H 'Content-Type: application/json' \
  -H "x-run-id: demo-single" -d '{"model": "text_to_sql", "max_tokens": 60, "temperature": 0,
  "prompt": "Schema: CREATE TABLE employees (name VARCHAR, salary INTEGER)\nQuestion: List employees earning more than 50000.\nSQL:"}' \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print('response:', r['choices'][0]['text'].strip()[:300])"
grep -i -E "x-replica|x-est-miss" /tmp/lf-demo-headers.$$; rm -f /tmp/lf-demo-headers.$$

step "5/8  Seeded trace -> Kafka, replayed once per routing policy ($N adapters, Zipf, $RATE req/s, ${DURATION}s)"
gen_trace demo-zipf --n-adapters "$N" --rate "$RATE" --dist zipf
for pol in random round_robin aware; do
  run_one "$JOB-demo-$pol" demo-zipf E4 "$pol" "$URLS" n_adapters="$N" rate="$RATE" dist=zipf max_loras="${MAX_LORAS:-8}" replicas=2 adapter_kind=random shared_gpu=1
done

step "6/8  Kafka topics and a sample result record"
if [ "${LF_NO_KAFKA:-0}" != 1 ]; then
  $KBIN/kafka-topics.sh --bootstrap-server "$KAFKA_BOOTSTRAP" --list
  $KBIN/kafka-console-consumer.sh --bootstrap-server "$KAFKA_BOOTSTRAP" --topic results --from-beginning \
    --max-messages 1 --timeout-ms 15000 2>/dev/null | python3 -m json.tool
fi

step "7/8  Live state in Redis: per-run counters and each replica's hot adapters"
for pol in random round_robin aware; do echo "  $pol: $($REDIS_CLI hgetall run:$JOB-demo-$pol | paste -sd' ')"; done
curl -s "http://127.0.0.1:$ROUTER_PORT/stats" | python3 -c "import json,sys; s=json.load(sys.stdin); [print(f'  replica {i} hot adapters:', s[f'replica_{i}']['hot_adapters']) for i in (0,1)]"

step "8/8  Spark analysis of the Parquet results"
run_analysis
echo "charts: $OUT/analysis/charts"

echo
echo "Everything is still running. In another terminal on this node you can show, for example:"
echo "  curl -s http://127.0.0.1:$ROUTER_PORT/stats | python3 -m json.tool"
echo "  $REDIS_CLI keys 'replica:*'"
read -r -p "Press Enter to shut everything down... " _
