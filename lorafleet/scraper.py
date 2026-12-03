"""Polls each replica's /metrics and nvidia-smi once per second until SIGTERM/SIGINT,
then writes <out>/metrics/<run_id>.parquet in long format (ts, source, metric, value).
Long format keeps it working across vLLM versions that rename metrics."""
import argparse
import re
import signal
import subprocess
import time
from pathlib import Path

import httpx
import pandas as pd

KEEP = re.compile(r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc|lora_requests_info|cache_config_info)")
LINE = re.compile(r'^([a-zA-Z_:][\w:]*)(\{(.*)\})?\s+([-+0-9.eE]+|NaN)')
LABEL = re.compile(r'(\w+)="([^"]*)"')

stop = False


def on_signal(*_):
    global stop
    stop = True


def parse_metrics(text):
    rows = []
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = LINE.match(line)
        if not m or not KEEP.match(m.group(1)):
            continue
        name, labels = m.group(1), dict(LABEL.findall(m.group(3) or ""))
        if name == "vllm:lora_requests_info":
            running = [a for a in labels.get("running_lora_adapters", "").split(",") if a]
            waiting = [a for a in labels.get("waiting_lora_adapters", "").split(",") if a]
            rows += [("lora_running_adapters", len(running)), ("lora_waiting_adapters", len(waiting))]
        elif name == "vllm:cache_config_info":
            if labels.get("num_gpu_blocks", "").isdigit():
                rows.append(("num_gpu_blocks", int(labels["num_gpu_blocks"])))
        else:
            rows.append((name.replace("vllm:", "").replace("gpu_cache", "kv_cache"), float(m.group(4))))
    return rows


def nvidia_smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            for name, val in (("gpu_mem_used_mb", parts[1]), ("gpu_util_pct", parts[2])):
                try:
                    rows.append((f"gpu{parts[0]}", name, float(val)))
                except ValueError:  # MIG slices report [N/A]
                    pass
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--replicas", required=True, help="comma list of replica base URLs")
    p.add_argument("--out", default="./data")
    p.add_argument("--interval", type=float, default=1.0)
    args = p.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    urls = [u.strip().rstrip("/") for u in args.replicas.split(",") if u.strip()]
    rows = []
    with httpx.Client(timeout=3) as http:
        while not stop:
            ts = time.time()
            for i, u in enumerate(urls):
                try:
                    for name, val in parse_metrics(http.get(f"{u}/metrics").text):
                        rows.append({"run_id": args.run_id, "ts": ts, "source": f"replica{i}", "metric": name, "value": float(val)})
                except Exception:
                    pass
            for src, name, val in nvidia_smi():
                rows.append({"run_id": args.run_id, "ts": ts, "source": src, "metric": name, "value": val})
            time.sleep(max(0.0, args.interval - (time.time() - ts)))

    out = Path(args.out) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["run_id", "ts", "source", "metric", "value"]).to_parquet(out / f"{args.run_id}.parquet", index=False)
    print(f"[scraper] {args.run_id}: {len(rows)} samples")


if __name__ == "__main__":
    main()
