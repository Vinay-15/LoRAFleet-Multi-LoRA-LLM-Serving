"""Turns <data>/analysis/summary.csv into results.md: one table per experiment plus the
key comparisons for each hypothesis, ready to paste into the report.
If a configuration was run more than once, only the latest job is used."""
import argparse
from pathlib import Path

import pandas as pd

KEYS = ["experiment", "policy", "dist", "n_adapters", "max_loras", "rate", "replicas", "adapter_kind", "shared_gpu"]


def table(df, cols, names):
    rows = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if pd.isna(v):
                cells.append("–")
            elif c == "est_miss_rate":
                cells.append(f"{v:.0%}")
            elif c.endswith("_ms"):
                cells.append(f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms")
            elif isinstance(v, float):
                cells.append(f"{v:.2f}" if v < 100 else f"{v:,.0f}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def pct(a, b):
    return f"{(a - b) / b:+.0%}" if b else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    args = ap.parse_args()
    data = Path(args.data)
    s = pd.read_csv(data / "analysis" / "summary.csv")
    keys = [k for k in KEYS if k in s]
    if "job" in s:
        s = s.sort_values("job", key=lambda c: c.astype(str)).drop_duplicates(keys, keep="last")

    std = ["throughput_rps", "output_tok_s", "ttft_p50_ms", "ttft_p95_ms", "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "est_miss_rate", "n_ok", "n_errors"]
    std_names = ["req/s", "out tok/s", "TTFT p50", "TTFT p95", "E2E p50", "E2E p95", "E2E p99", "est. swaps", "ok", "errors"]
    out = ["# LoRAFleet results", "",
           "Generated from `analysis/summary.csv`. Latency excludes the first warm-up seconds of each run. "
           "*Est. swaps* = share of requests whose adapter was not in the router's shadow LRU of the replica's GPU slots "
           "(an estimate, not a vLLM counter).", ""]
    gpu = s["gpu"].dropna().iloc[0] if "gpu" in s and s["gpu"].notna().any() else "unknown"
    out += [f"GPU: {gpu}", ""]

    e1 = s[s.experiment == "E1"].sort_values(["rate", "n_adapters"])
    if not e1.empty:
        out += ["## E1 · Adapter scaling (1 replica, GPU slots = %s)" % int(e1.max_loras.iloc[0]), "",
                table(e1, ["rate", "n_adapters"] + std, ["rate", "adapters"] + std_names), ""]
        for rate, g in e1.groupby("rate"):
            base = g.iloc[0]
            worst = g.iloc[-1]
            out.append(f"- {rate:g} req/s: p95 {base.e2e_p95_ms / 1000:.1f} s with {int(base.n_adapters)} adapter(s) → "
                       f"{worst.e2e_p95_ms / 1000:.1f} s with {int(worst.n_adapters)} adapters "
                       f"({pct(worst.e2e_p95_ms, base.e2e_p95_ms)}); throughput {base.throughput_rps:.2f} → {worst.throughput_rps:.2f} req/s.")
        out.append("")

    e2 = s[s.experiment == "E2"]
    if not e2.empty:
        n, rate = e2.n_adapters.iloc[0], e2.rate.iloc[0]
        base = s[(s.experiment == "E1") & (s.n_adapters == n) & (s.rate == rate)]
        e2 = pd.concat([e2, base]).sort_values("max_loras")
        extra = [c for c in ["max_num_gpu_blocks"] if c in e2]
        out += [f"## E2 · GPU adapter slots ({int(n)} adapters, {rate:g} req/s, 1 replica)", "",
                table(e2, ["max_loras"] + std + extra, ["max_loras"] + std_names + ["KV blocks" for _ in extra]), ""]

    e3 = s[s.experiment == "E3"]
    if not e3.empty:
        n, rate = e3.n_adapters.iloc[0], e3.rate.iloc[0]
        uni = s[(s.experiment == "E1") & (s.n_adapters == n) & (s.rate == rate)]
        e3 = pd.concat([uni, e3])
        out += [f"## E3 · Traffic skew on 1 replica ({int(n)} adapters, {rate:g} req/s)", "",
                table(e3, ["dist"] + std, ["traffic"] + std_names), ""]

    e4 = s[s.experiment == "E4"].copy()
    if not e4.empty:
        order = {"random": 0, "round_robin": 1, "aware": 2}
        e4["o"] = e4.policy.map(order)
        e4 = e4.sort_values(["dist", "o"])
        shared = "2 replicas sharing one GPU" if str(e4.shared_gpu.iloc[0]) in ("1", "1.0", "True") else "2 replicas, one GPU each"
        out += [f"## E4 · Routing policy ({shared}, {int(e4.n_adapters.iloc[0])} adapters, {e4.rate.iloc[0]:g} req/s)", "",
                table(e4, ["dist", "policy"] + std + ["max_replica_share"], ["traffic", "policy"] + std_names + ["busiest replica share"]), ""]
        for dist, g in e4.groupby("dist"):
            a = g[g.policy == "aware"]
            r = g[g.policy == "random"]
            if len(a) and len(r):
                a, r = a.iloc[0], r.iloc[0]
                out.append(f"- {dist}: aware vs random → p95 {pct(a.e2e_p95_ms, r.e2e_p95_ms)}, throughput {pct(a.throughput_rps, r.throughput_rps)}, "
                           f"est. swaps {r.est_miss_rate:.0%} → {a.est_miss_rate:.0%}.")
        out.append("")

    e5 = s[s.experiment == "E5"]
    if not e5.empty:
        out += ["## E5 · Trained vs random adapters (same rank, same trace)", "",
                table(e5, ["adapter_kind"] + std, ["adapters"] + std_names), ""]
        t, r = e5[e5.adapter_kind == "trained"], e5[e5.adapter_kind == "random"]
        if len(t) and len(r):
            out.append(f"- p95 difference trained vs random: {pct(t.e2e_p95_ms.iloc[0], r.e2e_p95_ms.iloc[0])}; "
                       f"throughput difference: {pct(t.throughput_rps.iloc[0], r.throughput_rps.iloc[0])}.")
            out.append("")

    (data / "analysis" / "results.md").write_text("\n".join(out))
    print(f"[report] wrote {data / 'analysis' / 'results.md'}")


if __name__ == "__main__":
    main()
