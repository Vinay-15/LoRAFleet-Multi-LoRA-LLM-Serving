#!/bin/bash
# Gathers everything needed for the report into one archive. Run from the repo root on a
# compile node (Spark is re-run over ALL finished jobs so E1–E5 end up in one table):
#   acompile --ntasks=4 --time=00:30:00
#   bash scripts/collect_results.sh
# Output: $LF_DATA/lorafleet-results-<date>.tar.gz  (copy it to your laptop with scp)
set -eo pipefail
export LF_ROOT=$(pwd)
source "$LF_ROOT/config.sh"
PY=$ENV_DIR/bin/python
STAMP=$(date +%Y%m%d-%H%M)
DEST=$LF_DATA/lorafleet-results-$STAMP
mkdir -p "$DEST"/{jobs,logs,data}

echo "== 1/4 Spark analysis over all runs in $OUT"
$PY -m lorafleet.analysis.spark_metrics --data "$OUT" --warmup "${WARMUP:-10}" 2>&1 | grep -v -E "WARN|FutureWarning|Picked up|log4j|setLogLevel" || true
$PY -m lorafleet.analysis.charts --data "$OUT" --warmup "${WARMUP:-10}"
$PY -m lorafleet.analysis.report_tables --data "$OUT"

echo "== 2/4 Results, charts and raw data"
cp -r "$OUT/analysis" "$DEST/"
for d in results meta metrics traces; do [ -d "$OUT/$d" ] && cp -r "$OUT/$d" "$DEST/data/"; done

echo "== 3/4 Job outputs and service logs"
cp "$LF_ROOT"/lf-*.out "$DEST/jobs/" 2>/dev/null || true
for job in $(ls "$OUT/meta" | sed -n 's/^\([0-9]*\)-.*/\1/p' | sort -u); do
  src=$LF_DATA/runs/$job/logs
  [ -d "$src" ] || continue
  mkdir -p "$DEST/logs/$job"
  cp "$src"/client.log "$src"/router.log "$src"/stats-*.json "$DEST/logs/$job/" 2>/dev/null || true
  for f in "$src"/vllm*.log; do [ -f "$f" ] && tail -n 300 "$f" > "$DEST/logs/$job/$(basename "$f")"; done
done

echo "== 4/4 Environment"
{
  echo "date: $(date -Is)"
  echo "git commit: $(git -C "$LF_ROOT" rev-parse --short HEAD 2>/dev/null || echo n/a)"
  echo "vLLM image: $VLLM_SIF_PATH"
  grep -h -m1 -E "vLLM API server version|version [0-9]" "$LF_DATA"/runs/*/logs/vllm0-*.log 2>/dev/null | head -1 | sed 's/^/vLLM log: /' || true
  echo "base model: $MODEL_DIR"
  echo "adapters: $(ls "$ADAPTER_DIR" | wc -l) in $ADAPTER_DIR"
  echo "GPU_MEM1 (2nd replica on shared GPU): ${GPU_MEM1:-n/a}"
  echo "VLLM_EXTRA_ARGS: ${VLLM_EXTRA_ARGS:-}"
  echo; echo "runs per job:"; ls "$OUT/meta" | sed -n 's/^\([0-9]*\)-.*/\1/p' | sort | uniq -c
} > "$DEST/environment.txt"

tar -czf "$DEST.tar.gz" -C "$LF_DATA" "$(basename "$DEST")"
echo
cat "$OUT/analysis/results.md" | head -60
echo
echo "Archive: $DEST.tar.gz ($(du -h "$DEST.tar.gz" | cut -f1))"
echo "Copy to your laptop:  scp viko1211@login.rc.colorado.edu:$DEST.tar.gz ~/Desktop/"
