#!/bin/bash
# Demo experiment used by docker compose and the Kubernetes Job (mock backends, no GPU):
# one seeded trace per traffic shape, replayed from Kafka once per routing policy, then Spark.
set -eo pipefail
ROUTER=${ROUTER:-http://router:8000}
REPLICA_URLS=${REPLICA_URLS:-http://mock0:8000,http://mock1:8000}
OUT=${OUT:-/app/data}
RATE=${RATE:-30}; DURATION=${DURATION:-30}; N=${N_ADAPTERS:-32}
until curl -sf "$ROUTER/health" >/dev/null; do echo "waiting for router"; sleep 2; done
python - <<'PY'
import os, time
from confluent_kafka.admin import AdminClient
for _ in range(60):
    try:
        AdminClient({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"]}).list_topics(timeout=5); break
    except Exception:
        print("waiting for kafka"); time.sleep(3)
PY
RUN=${RUN_PREFIX:-k8s}-$(date +%H%M%S)
for dist in uniform zipf; do
  tid=$RUN-$dist
  python -m lorafleet.tracegen --trace-id "$tid" --n-adapters "$N" --rate "$RATE" --duration "$DURATION" --dist "$dist" --max-tokens 32 --out-dir "$OUT/traces"
  for pol in random round_robin aware; do
    python -m lorafleet.scraper --run-id "$tid-$pol" --replicas "$REPLICA_URLS" --out "$OUT" & SP=$!
    python -m lorafleet.client --trace-id "$tid" --run-id "$tid-$pol" --experiment E4 --policy "$pol" --router "$ROUTER" --warmup 5
    kill -TERM $SP; wait $SP || true
    python -m lorafleet.sink --run-id "$tid-$pol" --out "$OUT" --meta experiment=E4 policy=$pol dist=$dist n_adapters=$N rate=$RATE max_loras=8 replicas=2 adapter_kind=mock shared_gpu=0 job=$RUN
  done
done
python -m lorafleet.analysis.spark_metrics --data "$OUT" --warmup 5 2>&1 | grep -v -E "WARN|FutureWarning|require_minimum" || true
python -m lorafleet.analysis.charts --data "$OUT" --warmup 5
curl -s "$ROUTER/stats"; echo
