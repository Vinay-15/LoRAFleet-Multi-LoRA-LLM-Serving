#!/bin/bash
# Shared helpers for LoRAFleet Slurm jobs. Every service runs inside the job on 127.0.0.1;
# ports are offset by job id so two jobs on one node never collide.
set -eo pipefail

lf_setup() {
  JOB=${SLURM_JOB_ID:-local$$}
  RUN_DIR=$LF_DATA/runs/$JOB
  mkdir -p "$RUN_DIR/logs" "$RUN_DIR/traces" "$OUT"
  local num=${JOB//[!0-9]/}
  BASE_PORT=${LF_PORT_BASE:-$((20000 + (${num:-0} % 400) * 100))}   # LF_PORT_BASE overrides
  REDIS_PORT=$BASE_PORT; KAFKA_PORT=$((BASE_PORT + 1)); KAFKA_CTRL_PORT=$((BASE_PORT + 2))
  ROUTER_PORT=$((BASE_PORT + 3)); REPLICA_PORT0=$((BASE_PORT + 10))
  export REDIS_URL=redis://127.0.0.1:$REDIS_PORT/0
  if [ "${LF_NO_KAFKA:-0}" = 1 ]; then
    unset KAFKA_BOOTSTRAP; export BUS_DIR=$RUN_DIR/bus   # emergency fallback only
  else
    export KAFKA_BOOTSTRAP=127.0.0.1:$KAFKA_PORT
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  PIDS=(); VLLM_PIDS=(); ROUTER_PID=""

  local nv=""; command -v nvidia-smi >/dev/null 2>&1 && nv="--nv"
  if [ -f "$SIF_DIR/lorafleet.sif" ]; then
    LF_PY="apptainer exec $nv --bind $LF_ROOT,$LF_DATA $SIF_DIR/lorafleet.sif python"
  else
    LF_PY="$ENV_DIR/bin/python"
  fi
  GPU_DESC=$( (nvidia-smi -L 2>/dev/null | head -2 | tr '\n' ';' | sed 's/,/ /g') || echo none)
  trap lf_cleanup EXIT
  echo "[lf] job=$JOB ports base=$BASE_PORT py='$LF_PY' gpu='$GPU_DESC'"
}

lf_cleanup() {
  echo "[lf] cleanup"
  for p in $ROUTER_PID "${VLLM_PIDS[@]}" "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  sleep 3
  for p in $ROUTER_PID "${VLLM_PIDS[@]}" "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null || true; done
}

wait_port() { # port timeout_s
  for _ in $(seq "$2"); do (echo > "/dev/tcp/127.0.0.1/$1") 2>/dev/null && return 0; sleep 1; done
  echo "[lf] port $1 not open after $2 s"; return 1
}

wait_http() { # url timeout_s
  for _ in $(seq "$2"); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 1; done
  echo "[lf] $1 not healthy after $2 s"; return 1
}

start_redis() {
  apptainer exec --bind "$RUN_DIR" "$SIF_DIR/redis.sif" redis-server --port "$REDIS_PORT" --bind 127.0.0.1 \
    --save "" --appendonly no --dir "$RUN_DIR" > "$RUN_DIR/logs/redis.log" 2>&1 &
  PIDS+=($!)
  wait_port "$REDIS_PORT" 60 || { echo "[lf] redis failed to start:"; tail -20 "$RUN_DIR/logs/redis.log"; return 1; }
  echo "[lf] redis up on $REDIS_PORT"
}

start_kafka() {
  [ "${LF_NO_KAFKA:-0}" = 1 ] && { echo "[lf] LF_NO_KAFKA=1: using file bus"; return 0; }
  local kd=$RUN_DIR/kafka
  mkdir -p "$kd/data" "$kd/applogs"
  cat > "$kd/server.properties" <<EOF
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:$KAFKA_CTRL_PORT
listeners=PLAINTEXT://127.0.0.1:$KAFKA_PORT,CONTROLLER://127.0.0.1:$KAFKA_CTRL_PORT
advertised.listeners=PLAINTEXT://127.0.0.1:$KAFKA_PORT
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
inter.broker.listener.name=PLAINTEXT
log.dirs=$kd/data
num.partitions=1
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
group.initial.rebalance.delay.ms=0
auto.create.topics.enable=true
log.retention.hours=-1
EOF
  local K="apptainer exec --bind $RUN_DIR $SIF_DIR/kafka.sif"
  export LOG_DIR=$kd/applogs
  local cid
  cid=$($K /opt/kafka/bin/kafka-storage.sh random-uuid 2>/dev/null | tail -1)
  $K /opt/kafka/bin/kafka-storage.sh format -t "$cid" -c "$kd/server.properties" > "$RUN_DIR/logs/kafka-format.log" 2>&1
  KAFKA_HEAP_OPTS="-Xmx1g -Xms512m" $K /opt/kafka/bin/kafka-server-start.sh "$kd/server.properties" \
    > "$RUN_DIR/logs/kafka.log" 2>&1 &
  PIDS+=($!)
  wait_port "$KAFKA_PORT" 180 || { tail -40 "$RUN_DIR/logs/kafka.log"; return 1; }
  sleep 3
  echo "[lf] kafka up on $KAFKA_PORT"
}

adapter_modules() { # all adapter dirs -> name=path
  for d in "$ADAPTER_DIR"/*/; do
    [ -f "$d/adapter_config.json" ] && echo "$(basename "$d")=${d%/}"
  done
}

start_vllm() { # idx port gpu_mem_util max_loras [cuda_device]
  local idx=$1 port=$2 mem=$3 ml=$4 dev=${5:-} cvd=""
  [ -n "$dev" ] && cvd="CUDA_VISIBLE_DEVICES=$dev"
  local mods; mods=$(adapter_modules | tr '\n' ' ')
  local vcmd
  if [ -n "${VLLM_BIN:-}" ]; then
    vcmd="$VLLM_BIN"   # existing install, only executed (nothing is installed into it)
  else
    vcmd="apptainer exec --nv --bind $LF_DATA --bind $MODEL_MOUNT:$MODEL_MOUNT:ro $VLLM_SIF_PATH vllm"
  fi
  echo "[lf] starting vLLM replica $idx on :$port (max_loras=$ml mem=$mem dev=${dev:-default}, $(echo $mods | wc -w) adapters)"
  env $cvd $vcmd serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$port" --enable-lora --max-lora-rank 16 --max-loras "$ml" \
    --max-cpu-loras "${MAX_CPU_LORAS:-128}" --gpu-memory-utilization "$mem" --max-model-len 2048 $VLLM_EXTRA_ARGS \
    --lora-modules $mods > "$RUN_DIR/logs/vllm$idx-ml$ml.log" 2>&1 &
  local pid=$!
  VLLM_PIDS+=($pid)
  local log="$RUN_DIR/logs/vllm$idx-ml$ml.log" ok=0
  for _ in $(seq 900); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$pid" 2>/dev/null || break   # vLLM exited: stop waiting
    sleep 1
  done
  if [ "$ok" != 1 ]; then
    echo "[lf] vLLM replica $idx failed to start. Root cause from $log:"
    grep -E "Error|error:|Exception" "$log" | grep -v "^\s*File" | head -8
    tail -15 "$log"
    return 1
  fi
  echo "[lf] vLLM replica $idx ready"
}

start_mock() { # idx port max_loras
  HOST=127.0.0.1 PORT=$2 MAX_LORAS=$3 $LF_PY -m lorafleet.mockvllm > "$RUN_DIR/logs/mock$1.log" 2>&1 &
  VLLM_PIDS+=($!)
  wait_http "http://127.0.0.1:$2/health" 120
}

stop_vllm_all() {
  for p in "${VLLM_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  for p in "${VLLM_PIDS[@]}"; do wait "$p" 2>/dev/null || true; done
  VLLM_PIDS=(); sleep 5
}

start_router() { # max_loras replica_urls(comma)
  REPLICAS=$2 POLICY=aware MAX_LORAS=$1 HOST=127.0.0.1 PORT=$ROUTER_PORT $LF_PY -m lorafleet.router \
    > "$RUN_DIR/logs/router.log" 2>&1 &
  ROUTER_PID=$!
  wait_http "http://127.0.0.1:$ROUTER_PORT/health" 120
  echo "[lf] router up on $ROUTER_PORT -> $2"
}

stop_router() { [ -n "$ROUTER_PID" ] && { kill "$ROUTER_PID" 2>/dev/null || true; wait "$ROUTER_PID" 2>/dev/null || true; }; ROUTER_PID=""; }

gen_trace() { # trace_id tracegen-args... (once per job; later runs replay the same Kafka topic)
  local tid=$1; shift
  [ -f "$RUN_DIR/traces/$tid.done" ] && return 0
  $LF_PY -m lorafleet.tracegen --trace-id "$tid" --out-dir "$OUT/traces" --duration "${DURATION:-60}" \
    --max-tokens "${MAX_TOKENS:-128}" "$@"
  touch "$RUN_DIR/traces/$tid.done"
}

run_one() { # run_id trace_id experiment policy replica_urls [key=value meta...]
  local rid=$1 tid=$2 exp=$3 pol=$4 urls=$5; shift 5
  echo "[lf] === run $rid ($exp, policy=$pol, trace=$tid)"
  $LF_PY -m lorafleet.scraper --run-id "$rid" --replicas "$urls" --out "$OUT" > "$RUN_DIR/logs/scraper-$rid.log" 2>&1 &
  local sp=$!
  $LF_PY -m lorafleet.client --trace-id "$tid" --run-id "$rid" --experiment "$exp" --policy "$pol" \
    --router "http://127.0.0.1:$ROUTER_PORT" --warmup "${WARMUP:-10}" 2>&1 | tee -a "$RUN_DIR/logs/client.log" \
    || echo "[lf] client failed for $rid (continuing)"
  kill -TERM "$sp" 2>/dev/null || true; wait "$sp" 2>/dev/null || true
  $LF_PY -m lorafleet.sink --run-id "$rid" --out "$OUT" --meta experiment="$exp" policy="$pol" job="$JOB" \
    trace_id="$tid" warmup_s="${WARMUP:-10}" duration_s="${DURATION:-60}" gpu="$GPU_DESC" "$@"
  curl -s "http://127.0.0.1:$ROUTER_PORT/stats?run_id=$rid" > "$RUN_DIR/logs/stats-$rid.json" || true
}

run_analysis() {
  $LF_PY -m lorafleet.analysis.spark_metrics --data "$OUT" --warmup "${WARMUP:-10}" 2>&1 | grep -v -E "WARN|FutureWarning|require_minimum" || true
  $LF_PY -m lorafleet.analysis.charts --data "$OUT" --warmup "${WARMUP:-10}"
}
