"""Seeded trace generator: writes timestamped requests to Kafka topic trace.<trace_id>
and to Parquet. The same seed gives the same arrivals, prompts and adapter sequence."""
import argparse
from pathlib import Path

import numpy as np

from .bus import get_bus
from .prompts import POOL


def adapter_names(args) -> list[str]:
    if args.adapters:
        return [a.strip() for a in args.adapters.split(",") if a.strip()]
    return [f"{args.adapter_prefix}{i:03d}" for i in range(args.n_adapters)]


def build_trace(args) -> list[dict]:
    rng = np.random.default_rng(args.seed)
    names = adapter_names(args)
    n = len(names)
    if args.dist == "uniform":
        probs = np.full(n, 1.0 / n)
    else:  # zipf: popularity rank is a seeded permutation of the adapters
        weights = 1.0 / np.arange(1, n + 1) ** args.zipf_s
        probs = np.empty(n)
        probs[rng.permutation(n)] = weights / weights.sum()

    records, t, i = [], 0.0, 0
    while True:
        t += rng.exponential(1.0 / args.rate)  # Poisson arrivals
        if t > args.duration:
            break
        idx = int(rng.choice(n, p=probs))
        records.append({
            "trace_id": args.trace_id,
            "request_id": f"{args.trace_id}-{i:06d}",
            "arrival_s": round(float(t), 6),
            "adapter_idx": idx,
            "adapter": names[idx],
            "prompt": POOL[int(rng.integers(len(POOL)))],
            "max_tokens": args.max_tokens,
        })
        i += 1
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace-id", required=True)
    p.add_argument("--n-adapters", type=int, default=1)
    p.add_argument("--adapter-prefix", default="rand-")
    p.add_argument("--adapters", default="", help="comma list; overrides --n-adapters")
    p.add_argument("--dist", choices=["uniform", "zipf"], default="uniform")
    p.add_argument("--zipf-s", type=float, default=1.1)
    p.add_argument("--rate", type=float, required=True, help="requests per second")
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", default="./data/traces")
    args = p.parse_args()

    records = build_trace(args)
    bus = get_bus()
    topic = f"trace.{args.trace_id}"
    bus.ensure_topic(topic)
    for r in records:
        bus.produce(topic, r, key=r["request_id"])
    bus.flush()

    import pandas as pd
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(out / f"{args.trace_id}.parquet", index=False)
    print(f"[tracegen] {len(records)} requests -> topic {topic}, {len(set(r['adapter'] for r in records))} adapters used")


if __name__ == "__main__":
    main()
