"""Adapter-aware router: OpenAI-compatible proxy in front of N vLLM replicas.

Redis registry (per replica r):
  replica:{r}:registered  set   adapters the replica can serve (from /v1/models)
  replica:{r}:hot         zset  shadow LRU of the replica's GPU adapter slots (size MAX_LORAS)
  replica:{r}:inflight    int   requests currently in flight
  run:{run_id}            hash  live counters: requests, est_misses, errors, replica_<r>

Policies: random | round_robin | aware (policy can be overridden per request with X-Policy).
aware: a replica where the adapter is hot (least loaded if several), else the adapter's
home replica (hash), unless that replica has LOAD_CAP more in-flight requests than the
least loaded one, in which case the least loaded replica is used.
"""
import hashlib
import itertools
import os
import random
import time
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

REPLICAS = [u.strip().rstrip("/") for u in os.environ.get("REPLICAS", "http://localhost:8001").split(",") if u.strip()]
POLICY = os.environ.get("POLICY", "aware")
MAX_LORAS = int(os.environ.get("MAX_LORAS", "8"))
LOAD_CAP = int(os.environ.get("LOAD_CAP", "16"))
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# Atomically: was the adapter in the slot LRU? Touch it and trim the LRU to MAX_LORAS.
LRU_TOUCH = """
local hit = redis.call('ZSCORE', KEYS[1], ARGV[1])
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
local n = redis.call('ZCARD', KEYS[1])
local cap = tonumber(ARGV[3])
if n > cap then redis.call('ZREMRANGEBYRANK', KEYS[1], 0, n - cap - 1) end
if hit then return 1 else return 0 end
"""

rds = aioredis.from_url(REDIS_URL, decode_responses=True)
http = httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=httpx.Limits(max_connections=4000, max_keepalive_connections=500))
rr_counter = itertools.count()
rng = random.Random(1234)
lru_touch = rds.register_script(LRU_TOUCH)


def home_replica(adapter: str) -> int:
    return int(hashlib.md5(adapter.encode()).hexdigest(), 16) % len(REPLICAS)


async def refresh_registry():
    for i, url in enumerate(REPLICAS):
        try:
            resp = await http.get(f"{url}/v1/models", timeout=10)
            ids = [m["id"] for m in resp.json().get("data", [])]
            if ids:
                await rds.delete(f"replica:{i}:registered")
                await rds.sadd(f"replica:{i}:registered", *ids)
        except Exception as e:  # replica not up yet; aware policy falls back to all replicas
            print(f"[router] registry refresh failed for {url}: {e}")


async def startup():
    keys = await rds.keys("replica:*")
    if keys:
        await rds.delete(*keys)
    await rds.set("router:policy", POLICY)
    await rds.set("router:replicas", ",".join(REPLICAS))
    await refresh_registry()
    print(f"[router] replicas={REPLICAS} policy={POLICY} max_loras={MAX_LORAS} load_cap={LOAD_CAP}")


async def choose(adapter: str, policy: str) -> int:
    n = len(REPLICAS)
    if n == 1:
        return 0
    if policy == "random":
        return rng.randrange(n)
    if policy == "round_robin":
        return next(rr_counter) % n
    pipe = rds.pipeline()
    for i in range(n):
        pipe.get(f"replica:{i}:inflight")
        pipe.zscore(f"replica:{i}:hot", adapter)
        pipe.sismember(f"replica:{i}:registered", adapter)
    vals = await pipe.execute()
    inflight = [int(vals[3 * i] or 0) for i in range(n)]
    hot = [vals[3 * i + 1] is not None for i in range(n)]
    registered = [bool(vals[3 * i + 2]) for i in range(n)]
    allowed = [i for i in range(n) if registered[i]] or list(range(n))
    hot_cands = [i for i in allowed if hot[i]]
    if hot_cands:
        choice = min(hot_cands, key=lambda i: inflight[i])
    else:
        choice = home_replica(adapter)
        if choice not in allowed:
            choice = min(allowed, key=lambda i: inflight[i])
    least = min(allowed, key=lambda i: inflight[i])
    if inflight[choice] - inflight[least] > LOAD_CAP:
        choice = least
    return choice


@asynccontextmanager
async def lifespan(_app):
    await startup()
    yield


app = FastAPI(title="LoRAFleet router", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/v1/models")
async def models():
    resp = await http.get(f"{REPLICAS[0]}/v1/models")
    return JSONResponse(resp.json(), status_code=resp.status_code)


@app.get("/stats")
async def stats(run_id: str | None = None):
    out = {"policy": POLICY, "replicas": REPLICAS, "max_loras": MAX_LORAS}
    for i in range(len(REPLICAS)):
        out[f"replica_{i}"] = {
            "inflight": int(await rds.get(f"replica:{i}:inflight") or 0),
            "hot_adapters": await rds.zrange(f"replica:{i}:hot", 0, -1),
            "registered": await rds.scard(f"replica:{i}:registered"),
        }
    if run_id:
        out["run"] = await rds.hgetall(f"run:{run_id}")
    return out


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    adapter = body.get("model", "")
    policy = request.headers.get("x-policy", POLICY)
    run_id = request.headers.get("x-run-id", "adhoc")
    idx = await choose(adapter, policy)
    hit = await lru_touch(keys=[f"replica:{idx}:hot"], args=[adapter, time.time_ns(), MAX_LORAS])
    miss = 0 if hit else 1

    pipe = rds.pipeline()
    pipe.incr(f"replica:{idx}:inflight")
    pipe.hincrby(f"run:{run_id}", "requests", 1)
    pipe.hincrby(f"run:{run_id}", "est_misses", miss)
    pipe.hincrby(f"run:{run_id}", f"replica_{idx}", 1)
    await pipe.execute()

    headers = {"x-replica": str(idx), "x-est-miss": str(miss)}

    async def done():
        await rds.decr(f"replica:{idx}:inflight")

    try:
        upstream_req = http.build_request("POST", f"{REPLICAS[idx]}/v1/completions", json=body)
        upstream = await http.send(upstream_req, stream=True)
    except Exception as e:
        await done()
        await rds.hincrby(f"run:{run_id}", "errors", 1)
        return JSONResponse({"error": f"upstream {idx} failed: {e}"}, status_code=502, headers=headers)

    async def cleanup():
        await upstream.aclose()
        await done()

    if upstream.status_code != 200:
        await rds.hincrby(f"run:{run_id}", "errors", 1)
    media = upstream.headers.get("content-type", "application/json")
    return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code, media_type=media,
                             headers=headers, background=BackgroundTask(cleanup))


def main():
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")), log_level="warning")


if __name__ == "__main__":
    main()
