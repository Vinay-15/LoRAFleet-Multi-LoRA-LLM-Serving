"""Results sink: reads the Kafka results topic, keeps one run's records, writes
<out>/results/<run_id>.parquet and <out>/meta/<run_id>.json (run settings for Spark)."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .bus import get_bus


def parse_meta(pairs):
    meta = {}
    for item in pairs or []:
        k, _, v = item.partition("=")
        try:
            meta[k] = int(v)
        except ValueError:
            try:
                meta[k] = float(v)
            except ValueError:
                meta[k] = v
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--topic", default="results")
    p.add_argument("--out", default="./data")
    p.add_argument("--meta", nargs="*", help="key=value run settings")
    args = p.parse_args()

    rows = [r for r in get_bus().read_all(args.topic) if r.get("run_id") == args.run_id]
    out = Path(args.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_parquet(out / "results" / f"{args.run_id}.parquet", index=False)
    meta = {"run_id": args.run_id, **parse_meta(args.meta), "n_records": len(rows)}
    (out / "meta" / f"{args.run_id}.json").write_text(json.dumps(meta))
    print(f"[sink] {args.run_id}: {len(rows)} records -> {out}/results/{args.run_id}.parquet")


if __name__ == "__main__":
    main()
