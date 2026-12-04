"""Quick PEFT LoRA fine-tune of the base model on one public task dataset.

Deliberately short (default 150 steps, about 2-4 min on an A100 / MIG slice): the
point is real trained weights for experiment E5, not a strong model.
Usage: python adapters/train_adapter.py --task sql --base $MODEL_DIR --out $ADAPTER_DIR/sql
Datasets must be in the HF cache (run scripts/setup_alpine.sh first if nodes are offline).
"""
import argparse
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ["q_proj", "v_proj"]  # same as the team adapters

TASKS = {
    "sql": ("b-mc2/sql-create-context", None, "train",
            lambda r: (f"Schema: {r['context']}\nQuestion: {r['question']}\nWrite the SQL query.", r["answer"])),
    "summ": ("knkarthick/dialogsum", None, "train",
             lambda r: (f"Summarize this dialogue.\n{r['dialogue']}", r["summary"])),
    "math": ("openai/gsm8k", "main", "train",
             lambda r: (f"{r['question']} Solve step by step.", r["answer"])),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--examples", type=int, default=2000)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--lr", type=float, default=2e-4)
    args = p.parse_args()

    repo, config, split, fmt = TASKS[args.task]
    ds = load_dataset(repo, config, split=split).shuffle(seed=0).select(range(args.examples))
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"

    def to_text(r):
        prompt, answer = fmt(r)
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        return tok.apply_chat_template(msgs, tokenize=False)

    texts = [to_text(r) for r in ds]
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=TARGETS,
                                             lora_dropout=0.05, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    model.train()
    t0 = time.time()
    for step in range(args.steps):
        batch_texts = [texts[(step * args.batch + j) % len(texts)] for j in range(args.batch)]
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to("cuda")
        labels = enc.input_ids.clone()
        labels[enc.attention_mask == 0] = -100
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"[{args.task}] step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
    model.save_pretrained(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
