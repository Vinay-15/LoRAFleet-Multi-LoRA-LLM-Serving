"""Create N randomly initialized LoRA adapters (PEFT format) for scaling tests.

Same rank and target modules as the trained adapters, so serving cost is identical.
Usage: python adapters/make_random_adapters.py --base $MODEL_DIR --out $ADAPTER_DIR --n 100
"""
import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="local path of the base model")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--prefix", default="rand-")
    args = p.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=TARGETS, lora_dropout=0.0,
                     task_type="CAUSAL_LM", init_lora_weights=False)
    peft_model = get_peft_model(model, cfg)
    out = Path(args.out)
    for i in range(args.n):
        torch.manual_seed(i)
        for name, param in peft_model.named_parameters():
            if "lora_A" in name:
                torch.nn.init.normal_(param, std=1.0 / args.rank)
            elif "lora_B" in name:
                torch.nn.init.normal_(param, std=0.01)
        path = out / f"{args.prefix}{i:03d}"
        peft_model.save_pretrained(path)
        if i % 10 == 0:
            print(f"saved {path}")
    print(f"done: {args.n} adapters in {out}")


if __name__ == "__main__":
    main()
