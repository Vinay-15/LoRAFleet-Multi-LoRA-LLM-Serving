"""Create N randomly initialized LoRA adapters by cloning the layout of a template adapter.

The template is one of the team's PEFT adapters (adapters/trained/test_adapter), so every
random adapter has exactly the same tensor names, shapes, dtype (fp32), rank (16) and target
modules (q_proj, v_proj) as the trained adapters. Serving cost is therefore identical (H3).
Needs only numpy + safetensors (no GPU, no torch); takes well under a minute.

Usage: python adapters/make_random_adapters.py --template adapters/trained/test_adapter --out $ADAPTER_DIR --n 100
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--template", required=True, help="adapter dir with adapter_config.json + adapter_model.safetensors")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--prefix", default="rand-")
    args = p.parse_args()

    template = Path(args.template)
    cfg = json.loads((template / "adapter_config.json").read_text())
    tensors = load_file(str(template / "adapter_model.safetensors"))
    rank = int(cfg["r"])
    print(f"template: rank={rank} targets={cfg['target_modules']} tensors={len(tensors)} "
          f"dtype={next(iter(tensors.values())).dtype}")

    out = Path(args.out)
    for i in range(args.n):
        rng = np.random.default_rng(i)
        new = {}
        for name, t in tensors.items():
            std = 1.0 / rank if "lora_A" in name else 0.01
            new[name] = rng.normal(0.0, std, size=t.shape).astype(t.dtype)
        d = out / f"{args.prefix}{i:03d}"
        d.mkdir(parents=True, exist_ok=True)
        save_file(new, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
        shutil.copy(template / "adapter_config.json", d / "adapter_config.json")
    print(f"done: {args.n} random adapters in {out}")


if __name__ == "__main__":
    main()
