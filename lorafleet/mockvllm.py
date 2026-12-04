"""Mock vLLM server for laptop development and the Kubernetes demo (no GPU).

Copies the parts of vLLM the system depends on: /v1/models, streaming /v1/completions
(OpenAI format with usage), /metrics in vLLM's metric names, an LRU of MAX_LORAS GPU
adapter slots with a load delay on a miss, and slower decoding when many requests or
more distinct adapters than slots are in flight.
"""
import asyncio
import json
import os
import time
import uuid
from collections import Counter, OrderedDict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_LORAS = int(os.environ.get("MAX_LORAS", "8"))
N_ADAPTERS = int(os.environ.get("N_ADAPTERS", "100"))
EXTRA = [a for a in os.environ.get("EXTRA_ADAPTERS", "customer_support,text_to_sql,test_adapter").split(",") if a]
LOAD_MS = float(os.environ.get("LOAD_MS", "30"))
PREFILL_MS = float(os.environ.get("PREFILL_MS", "15"))
TPOT_MS = float(os.environ.get("TPOT_MS", "8"))

ADAPTERS = [f"rand-{i:03d}" for i in range(N_ADAPTERS)] + EXTRA
app = FastAPI(title="mock vLLM")
slots: OrderedDict[str, None] = OrderedDict()
active: Counter = Counter()
state = {"running": 0, "loads": 0, "requests": 0}
lock = asyncio.Lock()


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/v1/models")
async def models():
    data = [{"id": BASE, "object": "model"}] + [{"id": a, "object": "model", "parent": BASE} for a in ADAPTERS]
    return {"object": "list", "data": data}


@app.get("/metrics")
async def metrics():
    running = ",".join(a for a, c in active.items() if c > 0 and a != BASE)
    lines = [
        f"vllm:num_requests_running {state['running']}",
        "vllm:num_requests_waiting 0",
        f"vllm:kv_cache_usage_perc {min(1.0, state['running'] / 256):.4f}",
        f'vllm:lora_requests_info{{max_lora="{MAX_LORAS}",running_lora_adapters="{running}",waiting_lora_adapters=""}} {time.time():.3f}',
        f'vllm:cache_config_info{{block_size="16",num_gpu_blocks="{40000 - 500 * MAX_LORAS}"}} 1.0',
        f"mock:adapter_loads_total {state['loads']}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n")


async def acquire_slot(adapter: str):
    if adapter == BASE:
        return
    async with lock:
        if adapter in slots:
            slots.move_to_end(adapter)
            return
        state["loads"] += 1
        slots[adapter] = None
        while len(slots) > MAX_LORAS:
            slots.popitem(last=False)
    await asyncio.sleep(LOAD_MS / 1000)


def tpot() -> float:
    distinct = sum(1 for a, c in active.items() if c > 0)
    over = max(0, distinct - MAX_LORAS) / max(1, MAX_LORAS)
    return TPOT_MS / 1000 * (1 + state["running"] / 48) * (1 + 0.5 * over)


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    adapter = body.get("model", BASE)
    if adapter != BASE and adapter not in ADAPTERS:
        return JSONResponse({"error": {"message": f"The model `{adapter}` does not exist."}}, status_code=404)
    max_tokens = int(body.get("max_tokens", 16))
    prompt_tokens = max(1, len(str(body.get("prompt", ""))) // 4)
    stream = bool(body.get("stream", False))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
    rid, created = f"cmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    state["requests"] += 1

    def chunk(text, finish=None):
        return {"id": rid, "object": "text_completion", "created": created, "model": adapter,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}]}

    async def generate():
        state["running"] += 1
        active[adapter] += 1
        try:
            await acquire_slot(adapter)
            await asyncio.sleep(PREFILL_MS / 1000 * (1 + prompt_tokens / 200))
            for i in range(max_tokens):
                await asyncio.sleep(tpot())
                yield chunk(" tok", "length" if i == max_tokens - 1 else None)
        finally:
            state["running"] -= 1
            active[adapter] -= 1

    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": max_tokens, "total_tokens": prompt_tokens + max_tokens}
    if not stream:
        text = ""
        async for c in generate():
            text += c["choices"][0]["text"]
        resp = chunk(text, "length")
        resp["usage"] = usage
        return resp

    async def sse():
        async for c in generate():
            yield f"data: {json.dumps(c)}\n\n"
        if include_usage:
            yield f"data: {json.dumps({'id': rid, 'object': 'text_completion', 'created': created, 'model': adapter, 'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


def main():
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8001")), log_level="warning")


if __name__ == "__main__":
    main()
