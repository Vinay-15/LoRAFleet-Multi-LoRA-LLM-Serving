"""Report charts from the Spark output (<data>/analysis/summary.csv) and raw results.
Writes PNGs to <data>/analysis/charts/. Each chart is skipped if its runs are missing."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
POLICY_ORDER = ["random", "round_robin", "aware"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.labelcolor": INK2, "figure.dpi": 150, "savefig.bbox": "tight",
})


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")


def line_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", color=INK2, fontsize=8.5, va="center")


def e1(s, outdir):
    d = s[s.experiment == "E1"].sort_values("n_adapters")
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (rate, g) in enumerate(d.groupby("rate")):
        ax.plot(g.n_adapters, g.e2e_p95_ms, "-o", color=SERIES[i], lw=2, ms=6, label=f"{rate:g} req/s")
        line_label(ax, g.n_adapters.iloc[-1], g.e2e_p95_ms.iloc[-1], f"{rate:g} req/s")
    ml = d.max_loras.dropna().unique()
    if len(ml) == 1:
        ax.axvline(ml[0], color=AXIS, lw=1, ls="--")
        ax.text(ml[0], ax.get_ylim()[1], f" GPU slots (max_loras={int(ml[0])})", color=INK2, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xticks(sorted(d.n_adapters.unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Active adapters (log scale)")
    ax.set_ylabel("End-to-end latency p95 (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("E1 · Latency as active adapters grow", loc="left", pad=18)
    subtitle(ax, "1 replica; each line is one request rate")
    if d.rate.nunique() > 1:
        ax.legend(loc="upper left")
    fig.savefig(outdir / "e1_adapter_scaling.png")
    plt.close(fig)


def e2(s, outdir):
    d = s[s.experiment == "E2"]
    if d.empty:
        return
    n, rate = d.n_adapters.iloc[0], d.rate.iloc[0]
    base = s[(s.experiment == "E1") & (s.n_adapters == n) & (s.rate == rate) & (~s.max_loras.isin(d.max_loras))]
    d = pd.concat([d, base]).sort_values("max_loras")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
    axes[0].plot(d.max_loras, d.e2e_p95_ms, "-o", color=SERIES[0], lw=2, ms=6)
    axes[0].set_ylabel("End-to-end latency p95 (ms)")
    axes[0].set_title("Latency", loc="left")
    if "max_num_gpu_blocks" in d and d.max_num_gpu_blocks.notna().any():
        axes[1].plot(d.max_loras, d.max_num_gpu_blocks, "-o", color=SERIES[0], lw=2, ms=6)
        axes[1].set_ylabel("KV-cache blocks on GPU")
        axes[1].set_title("GPU memory left for KV cache", loc="left")
    else:
        axes[1].plot(d.max_loras, d.est_miss_rate * 100, "-o", color=SERIES[0], lw=2, ms=6)
        axes[1].set_ylabel("Estimated adapter swaps (% of requests)")
        axes[1].set_title("Adapter swaps", loc="left")
    for ax in axes:
        ax.set_xlabel("GPU adapter slots (--max-loras)")
        ax.set_xticks(sorted(d.max_loras.unique()))
        ax.set_ylim(bottom=0)
    fig.suptitle(f"E2 · GPU adapter slots: {int(n)} adapters at {rate:g} req/s, 1 replica", x=0.01, ha="left",
                 fontweight="bold", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "e2_gpu_slots.png")
    plt.close(fig)


def e3(s, outdir):
    z = s[s.experiment == "E3"]
    if z.empty:
        return
    n, rate = z.n_adapters.iloc[0], z.rate.iloc[0]
    u = s[(s.experiment == "E1") & (s.n_adapters == n) & (s.rate == rate)]
    if u.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    labels = ["uniform", "zipf"]
    for ax, col, scale, ylabel in [(axes[0], "e2e_p95_ms", 1, "End-to-end latency p95 (ms)"),
                                   (axes[1], "est_miss_rate", 100, "Estimated adapter swaps (% of requests)")]:
        vals = [u[col].iloc[0] * scale, z[col].iloc[0] * scale]
        ax.bar(labels, vals, 0.5, color=SERIES[0])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", color=INK2, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"E3 · Traffic skew on 1 replica ({int(n)} adapters, {rate:g} req/s)", x=0.01, ha="left",
                 fontweight="bold", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "e3_traffic_skew.png")
    plt.close(fig)


def e4(s, outdir):
    d = s[s.experiment == "E4"]
    if d.empty:
        return
    dists = [x for x in ["uniform", "zipf"] if x in set(d.dist)]
    policies = [p for p in POLICY_ORDER if p in set(d.policy)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    width = 0.8 / len(policies)
    x = np.arange(len(dists))
    for ax, col, scale, ylabel, title in [
        (axes[0], "e2e_p95_ms", 1, "End-to-end latency p95 (ms)", "p95 latency"),
        (axes[1], "est_miss_rate", 100, "Estimated adapter swaps (% of requests)", "Adapter swaps"),
    ]:
        for i, pol in enumerate(policies):
            vals = [d[(d.dist == ds) & (d.policy == pol)][col].mean() * scale for ds in dists]
            ax.bar(x + (i - (len(policies) - 1) / 2) * width, vals, width * 0.92, color=SERIES[i], label=pol)
        ax.set_xticks(x, [f"{ds} traffic" for ds in dists])
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"{l}" for l in labels], title="Routing policy:", title_fontsize=8.5, fontsize=8.5,
               loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=len(labels), alignment="left")
    shared = " (2 replicas sharing one GPU)" if str(d.get("shared_gpu", pd.Series([0])).iloc[0]) in ("1", "1.0", "True") else ""
    fig.suptitle(f"E4 · Routing policy across 2 replicas{shared}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(outdir / "e4_routing.png")
    plt.close(fig)


def e5(s, data, outdir, warmup):
    d = s[s.experiment == "E5"]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (_, row) in enumerate(d.sort_values("adapter_kind").iterrows()):
        r = pd.read_parquet(data / "results" / f"{row.run_id}.parquet")
        r = r[(r.status == "ok") & (r.scheduled_s >= warmup)]
        v = np.sort(r.e2e_ms.values)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=SERIES[i], lw=2, label=f"{row.adapter_kind} adapters")
    ax.set_xlabel("End-to-end latency (ms)")
    ax.set_ylabel("Share of requests")
    ax.set_title("E5 · Trained vs random adapters (same rank, same trace)", loc="left", pad=18)
    subtitle(ax, "Overlapping curves support using random adapters for scaling tests")
    ax.legend(loc="lower right")
    fig.savefig(outdir / "e5_trained_vs_random.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--warmup", type=float, default=10.0)
    args = ap.parse_args()
    data = Path(args.data)
    s = pd.read_csv(data / "analysis" / "summary.csv")
    outdir = data / "analysis" / "charts"
    outdir.mkdir(parents=True, exist_ok=True)
    for col in ["experiment", "policy", "dist", "adapter_kind"]:
        if col not in s:
            s[col] = None
    keys = [c for c in ["experiment", "policy", "dist", "n_adapters", "max_loras", "rate", "replicas", "adapter_kind", "shared_gpu"] if c in s]
    if "job" in s:  # if a configuration was run more than once, keep the latest job
        s = s.sort_values("job", key=lambda c: c.astype(str)).drop_duplicates(keys, keep="last")
    e1(s, outdir)
    e2(s, outdir)
    e3(s, outdir)
    e4(s, outdir)
    e5(s, data, outdir, args.warmup)
    print(f"[charts] wrote {sorted(p.name for p in outdir.glob('*.png'))}")


if __name__ == "__main__":
    main()
