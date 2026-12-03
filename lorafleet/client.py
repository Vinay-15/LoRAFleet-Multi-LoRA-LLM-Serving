"""Load client: replays trace.<trace_id> from Kafka against the router at each request's
scheduled arrival time, streams every response, and writes one result record per request
to the Kafka results topic (plus live counters in Redis)."""
import argparse
import asyncio
import json
import os
import time

import httpx
import numpy as np

from .bus import get_bus


async def send_one(http, url, req, headers, run_meta):
    body = {
        "model": req["adapter"],
        "prompt": req["prompt"],
        "max_tokens": req["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,  # fixed output length for every adapter
        "stream_options": {"include_usage": True},
    }
    rec = {**run_meta, "request_id": req["request_id"], "adapter": req["adapter"],
           "scheduled_s": req["arrival_s"], "replica": -1, "est_miss": None,
           "ttft_ms": None, "e2e_ms": None, "prompt_tokens": None, "output_tokens": 0,
           "status": "ok", "error": ""}
    t0 = time.perf_counter()
    rec["send_ts"] = time.time()
    first = None
    chunks = 0
    try:
        async with http.stream("POST", url, json=body, headers=headers) as resp:
            rec["replica"] = int(resp.headers.get("x-replica", -1))
            rec["est_miss"] = resp.headers.get("x-est-miss") == "1"
            if resp.status_code != 200:
                rec["status"] = "error"
                rec["error"] = f"http {resp.status_code}: {(await resp.aread())[:200].decode(errors='ignore')}"
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    msg = json.loads(data)
                    if msg.get("choices") and msg["choices"][0].get("text"):
                        chunks += 1
                        if first is None:
                            first = time.perf_counter()
                    if msg.get("usage"):
                        rec["prompt_tokens"] = msg["usage"].get("prompt_tokens")
                        rec["output_tokens"] = msg["usage"].get("completion_tokens", chunks)
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    end = time.perf_counter()
    rec["e2e_ms"] = (end - t0) * 1000
    rec["ttft_ms"] = (first - t0) * 1000 if first else None
    if not rec["output_tokens"]:
        rec["output_tokens"] = chunks
    rec["end_ts"] = rec["send_ts"] + (end - t0)
    return rec


async def prewarm(http, url, adapters, headers, concurrency=8):
    """One tiny request per adapter so first-use disk loads happen before timing starts."""
    sem = asyncio.Semaphore(concurrency)

    async def one(a):
        async with sem:
            body = {"model": a, "prompt": "Hello", "max_tokens": 1, "temperature": 0.0}
            try:
                await http.post(url, json=body, headers=headers)
            except Exception as e:
                print(f"[client] prewarm {a} failed: {e}")

    await asyncio.gather(*(one(a) for a in adapters))


async def run(args):
    bus = get_bus()
    trace = sorted(bus.read_all(f"trace.{args.trace_id}"), key=lambda r: r["arrival_s"])
    if not trace:
        raise SystemExit(f"trace.{args.trace_id} is empty")
    url = f"{args.router.rstrip('/')}/v1/completions"
    headers = {"x-run-id": args.run_id, "x-policy": args.policy}
    run_meta = {"run_id": args.run_id, "trace_id": args.trace_id, "experiment": args.experiment, "policy": args.policy}
    bus.ensure_topic(args.results_topic)

    limits = httpx.Limits(max_connections=4000, max_keepalive_connections=500)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits) as http:
        if args.prewarm:
            adapters = sorted({r["adapter"] for r in trace})
            t = time.time()
            await prewarm(http, url, adapters, {"x-run-id": f"{args.run_id}-prewarm", "x-policy": args.policy})
            print(f"[client] prewarmed {len(adapters)} adapters in {time.time() - t:.1f}s")

        results = []
        loop = asyncio.get_running_loop()
        start = loop.time() + 0.5

        async def fire(req):
            delay = start + req["arrival_s"] - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            rec = await send_one(http, url, req, headers, run_meta)
            rec["sched_lag_ms"] = max(0.0, (loop.time() - start - req["arrival_s"]) * 1000 - rec["e2e_ms"])
            bus.produce(args.results_topic, rec, key=rec["request_id"])
            results.append(rec)

        print(f"[client] run {args.run_id}: replaying {len(trace)} requests over {trace[-1]['arrival_s']:.0f}s")
        await asyncio.gather(*(fire(r) for r in trace))
    bus.flush()

    ok = [r for r in results if r["status"] == "ok" and r["scheduled_s"] >= args.warmup]
    errs = sum(r["status"] != "ok" for r in results)
    if ok:
        e2e = np.array([r["e2e_ms"] for r in ok])
        ttft = np.array([r["ttft_ms"] for r in ok if r["ttft_ms"] is not None])
        miss = np.mean([bool(r["est_miss"]) for r in ok])
        print(f"[client] done: ok={len(ok)} errors={errs} e2e p50={np.percentile(e2e, 50):.0f}ms "
              f"p95={np.percentile(e2e, 95):.0f}ms ttft p95={np.percentile(ttft, 95) if len(ttft) else float('nan'):.0f}ms "
              f"est_miss={miss:.2%}")
    else:
        print(f"[client] done: no successful requests (errors={errs}); first error: {results[0]['error'] if results else '-'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace-id", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--experiment", default="adhoc")
    p.add_argument("--policy", default=os.environ.get("POLICY", "aware"))
    p.add_argument("--router", default="http://localhost:8000")
    p.add_argument("--results-topic", default="results")
    p.add_argument("--warmup", type=float, default=10.0, help="seconds excluded from the printed summary")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--no-prewarm", dest="prewarm", action="store_false")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
