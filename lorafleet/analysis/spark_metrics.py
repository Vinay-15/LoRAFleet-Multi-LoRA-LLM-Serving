"""Spark job: turns raw per-request results + scraper samples + run metadata into
per-run metrics tables.

Input  (<data>): results/*.parquet, metrics/*.parquet, meta/*.json
Output (<data>/analysis): summary.csv (one row per run), per_adapter.csv, per_replica.csv
"""
import argparse
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def pct(col, p):
    return F.percentile_approx(col, p, 10000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--warmup", type=float, default=10.0, help="drop requests scheduled before this many seconds")
    args = ap.parse_args()
    data = Path(args.data).resolve()
    out = data / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    spark = (SparkSession.builder.appName("lorafleet-analysis").master("local[*]")
             .config("spark.sql.shuffle.partitions", "8").config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    res = spark.read.option("mergeSchema", "true").parquet(str(data / "results"))
    meta = spark.read.json(str(data / "meta"))
    res = res.withColumn("est_miss_i", F.col("est_miss").cast("int"))
    steady = res.filter(F.col("scheduled_s") >= args.warmup)
    ok = steady.filter(F.col("status") == "ok")

    span = steady.groupBy("run_id").agg((F.max("end_ts") - F.min("send_ts")).alias("duration_s"),
                                        F.count("*").alias("n_requests"),
                                        F.sum((F.col("status") != "ok").cast("int")).alias("n_errors"))
    lat = ok.groupBy("run_id").agg(
        F.count("*").alias("n_ok"),
        F.sum("output_tokens").alias("output_tokens"),
        pct("ttft_ms", 0.5).alias("ttft_p50_ms"), pct("ttft_ms", 0.95).alias("ttft_p95_ms"), pct("ttft_ms", 0.99).alias("ttft_p99_ms"),
        pct("e2e_ms", 0.5).alias("e2e_p50_ms"), pct("e2e_ms", 0.95).alias("e2e_p95_ms"), pct("e2e_ms", 0.99).alias("e2e_p99_ms"),
        F.avg("est_miss_i").alias("est_miss_rate"),
        F.sum("est_miss_i").alias("est_swaps"),
        pct("sched_lag_ms", 0.95).alias("client_lag_p95_ms"),
    )
    summary = (span.join(lat, "run_id", "left")
               .withColumn("throughput_rps", F.col("n_ok") / F.col("duration_s"))
               .withColumn("output_tok_s", F.col("output_tokens") / F.col("duration_s")))

    per_replica = ok.groupBy("run_id", "replica").agg(F.count("*").alias("requests"), pct("e2e_ms", 0.95).alias("e2e_p95_ms"),
                                                      F.avg("est_miss_i").alias("est_miss_rate"))
    balance = per_replica.groupBy("run_id").agg((F.max("requests") / F.sum("requests")).alias("max_replica_share"))
    summary = summary.join(balance, "run_id", "left")

    metrics_dir = data / "metrics"
    if metrics_dir.exists() and any(metrics_dir.glob("*.parquet")):
        m = spark.read.parquet(str(metrics_dir))
        sysm = m.groupBy("run_id").pivot("metric", [
            "lora_running_adapters", "lora_waiting_adapters", "num_gpu_blocks", "kv_cache_usage_perc",
            "num_requests_waiting", "gpu_mem_used_mb"]).agg(F.max("value"))
        for c in sysm.columns:
            if c != "run_id":
                sysm = sysm.withColumnRenamed(c, f"max_{c}")
        summary = summary.join(sysm, "run_id", "left")

    summary = meta.join(summary, "run_id", "right")
    per_adapter = ok.groupBy("run_id", "adapter").agg(F.count("*").alias("requests"), pct("e2e_ms", 0.95).alias("e2e_p95_ms"),
                                                      F.avg("est_miss_i").alias("est_miss_rate"))

    summary.orderBy("run_id").toPandas().to_csv(out / "summary.csv", index=False)
    per_adapter.orderBy("run_id", "adapter").toPandas().to_csv(out / "per_adapter.csv", index=False)
    per_replica.orderBy("run_id", "replica").toPandas().to_csv(out / "per_replica.csv", index=False)

    cols = [c for c in ["run_id", "experiment", "policy", "dist", "n_adapters", "max_loras", "rate", "n_ok",
                        "throughput_rps", "e2e_p95_ms", "ttft_p95_ms", "est_miss_rate"] if c in summary.columns]
    summary.select(*cols).orderBy("run_id").show(100, truncate=False)
    print(f"[spark] wrote {out}/summary.csv, per_adapter.csv, per_replica.csv")
    spark.stop()


if __name__ == "__main__":
    main()
