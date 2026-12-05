"""Demo helper: sends the same prompts through the router to the plain base model and to
each trained adapter, and prints the answers side by side with the replica that served
each one. Shows one GPU serving several customized versions of one model.

Usage: python scripts/ask_adapters.py --router http://127.0.0.1:<router port>
"""
import argparse
import json
import textwrap
import urllib.request

PROMPTS = [
    ("text_to_sql",
     "<|im_start|>user\nSchema: CREATE TABLE employees (name VARCHAR, dept VARCHAR, salary INTEGER)\n"
     "Question: List the names of employees in the Sales department earning more than 50000.\n"
     "Write the SQL query.<|im_end|>\n<|im_start|>assistant\n"),
    ("customer_support",
     "<|im_start|>user\nI ordered a laptop last week and it arrived with a cracked screen. "
     "How do I get a replacement?<|im_end|>\n<|im_start|>assistant\n"),
]


def post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read()), resp.headers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", required=True)
    ap.add_argument("--max-tokens", type=int, default=70)
    args = ap.parse_args()
    base_url = args.router.rstrip("/")

    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as resp:
        ids = [m["id"] for m in json.loads(resp.read())["data"]]
    base = next(i for i in ids if not i.startswith(("rand-", "text_to_sql", "customer_support", "test_adapter")))

    for adapter, prompt in PROMPTS:
        question = prompt.split("user\n", 1)[1].split("<|im_end|>", 1)[0]
        print("-" * 78)
        print("QUESTION:", textwrap.shorten(question.replace("\n", " "), 150))
        for model, label in ((base, "base model (no adapter)"), (adapter, f"adapter: {adapter}")):
            body = {"model": model, "prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0,
                    "stop": ["<|im_end|>"]}
            r, h = post(f"{base_url}/v1/completions", body, {"x-run-id": "demo-adapters", "x-policy": "aware"})
            text = r["choices"][0]["text"].strip()
            gpu = ("" if model == base else
                   f", adapter already on GPU: {'yes' if h.get('x-est-miss') == '0' else 'no (loaded now)'}")
            print(f"\n  [{label}]  served by replica {h.get('x-replica')}{gpu}")
            print(textwrap.indent(textwrap.fill(text, 74) or "(empty)", "    "))
        print()


if __name__ == "__main__":
    main()
