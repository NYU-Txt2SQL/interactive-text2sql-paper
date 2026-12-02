"""Train an S3 LoRA adapter on one GPU with the data, masking and settings of the verl SFT mode.

This is the fallback for NYU Burst. It reads the S3 training files (one agent turn per line, a user
message holding the exact runner prompt and an assistant message holding the teacher's reply),
renders each with the model's chat template with thinking off, trains only on the reply and its
end-of-turn token, and saves PEFT adapters that export_lora.py and verl's LORA_ADAPTER_PATH read.

    python colab_sft.py --train interaction.jsonl --val validation.jsonl --out runs/interaction
    python colab_sft.py ... --check-only      # tokenization and mask check, no GPU
    python colab_sft.py ... --smoke           # two steps on the 16 longest examples
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

SEED = 20261117
REPLY_END = "<|im_end|>\n"
RESERVED = ("<think>", "</think>")


def parse_args(argv=None):
    """Read the command line and return the training settings."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--batch", type=int, default=32, help="examples per optimizer step")
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=10, help="optimizer steps between validations")
    p.add_argument("--smoke", action="store_true", help="two steps of 8 on the 16 longest examples")
    p.add_argument("--check-only", action="store_true", help="tokenize and check masks, then stop")
    return p.parse_args(argv)


def read_examples(path: Path) -> list[dict]:
    """Return a JSON Lines file's examples, refusing replies that hold reserved thinking tags."""
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    for i, row in enumerate(rows):
        roles = [m["role"] for m in row["messages"]]
        if roles != ["user", "assistant"]:
            raise ValueError(f"{path}:{i + 1} has roles {roles}, expected user then assistant")
        reply = row["messages"][1]["content"]
        if any(tag in reply for tag in RESERVED):
            raise ValueError(
                f"{path}:{i + 1} ({row.get('task_id')}) has a reserved thinking tag in its reply"
            )
    return rows


def encode(tokenizer, row: dict, max_length: int) -> dict | None:
    """Return input ids and labels for one example with the prompt masked, or None if too long."""
    user, assistant = row["messages"]
    kwargs = {"tokenize": True, "return_dict": False, "enable_thinking": False}
    prompt = list(tokenizer.apply_chat_template([user], add_generation_prompt=True, **kwargs))
    full = list(tokenizer.apply_chat_template([user, assistant], **kwargs))
    if full[: len(prompt)] != prompt:
        raise ValueError(
            f"{row.get('task_id')} turn {row.get('turn')}: "
            "the prompt tokens differ inside the full conversation"
        )
    trained = tokenizer.decode(full[len(prompt) :])
    if not trained.endswith(REPLY_END) or not trained.startswith(assistant["content"][:20]):
        raise ValueError(
            f"{row.get('task_id')} turn {row.get('turn')}: "
            f"trained text {trained[:60]!r} ... {trained[-30:]!r}"
        )
    if len(full) > max_length:
        return None
    return {
        "input_ids": full,
        "labels": [-100] * len(prompt) + full[len(prompt) :],
        "task_id": row.get("task_id"),
    }


def check(tokenizer, rows: list[dict], name: str, max_length: int) -> list[dict]:
    """Encode every example, print the counts and boundaries, and return the encoded examples."""
    encoded, dropped = [], 0
    for row in rows:
        item = encode(tokenizer, row, max_length)
        if item is None:
            dropped += 1
        else:
            encoded.append(item)
    lengths = [len(e["input_ids"]) for e in encoded]
    trained = sum(sum(1 for t in e["labels"] if t != -100) for e in encoded)
    first = encoded[0]
    cut = sum(1 for t in first["labels"] if t == -100)
    print(
        f"{name}: {len(encoded)} examples, {dropped} over {max_length} tokens dropped, "
        f"tokens mean {sum(lengths) / len(lengths):.0f} max {max(lengths)}, "
        f"trained tokens {trained}"
    )
    print(f"  prompt ends: {tokenizer.decode(first['input_ids'][cut - 12 : cut])!r}")
    print(f"  trained ends: {tokenizer.decode(first['input_ids'][-12:])!r}")
    return encoded


def lr_at(step: int, total: int, args) -> float:
    """Return the learning rate after linear warmup and cosine decay to min-lr-ratio of the peak."""
    warmup = max(1, math.ceil(args.warmup_ratio * total))
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    floor = args.lr * args.min_lr_ratio
    return floor + (args.lr - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def model_class(config):
    """Return the transformers class that loads this checkpoint as verl and export_lora.py do."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    if type(config) in AutoModelForImageTextToText._model_mapping.keys():
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def main(argv=None) -> int:
    """Check the data, then train and save the adapter, and return the exit code."""
    args = parse_args(argv)
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train = check(tokenizer, read_examples(args.train), "train", args.max_length)
    val = check(tokenizer, read_examples(args.val), "val", args.max_length)
    overlap = {e["task_id"] for e in train} & {e["task_id"] for e in val}
    if overlap:
        raise ValueError(
            f"{len(overlap)} tasks are in both files, for example {sorted(overlap)[:3]}"
        )
    if args.check_only:
        return 0
    if args.smoke:
        train = sorted(train, key=lambda e: len(e["input_ids"]), reverse=True)[:16]
        val = sorted(val, key=lambda e: len(e["input_ids"]), reverse=True)[:8]
        args.batch, args.epochs, args.eval_every = 8, 1, 1

    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(SEED)
    config = AutoConfig.from_pretrained(args.model)
    model = model_class(config).from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules="all-linear",
        exclude_modules=r".*visual.*",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay
    )

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = steps_per_epoch * args.epochs
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train_log.jsonl").open("a", encoding="utf-8")
    (args.out / "settings.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2)
    )
    print(
        f"{len(train)} training examples, {steps_per_epoch} steps per epoch, {total} steps",
        flush=True,
    )

    def loss_sum(example):
        # The trained reply is the end of each example, so logits are computed only for its tokens
        # and the position before them, which keeps the full-vocabulary logits small.
        ids = torch.tensor([example["input_ids"]], device="cuda")
        reply = sum(1 for t in example["labels"] if t != -100)
        target = torch.tensor([example["input_ids"][-reply:]], device="cuda")
        logits = model(input_ids=ids, logits_to_keep=reply + 1).logits[:, :-1].float()
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="sum"
        )

    def validate():
        model.eval()
        total_loss, tokens = 0.0, 0
        with torch.no_grad():
            for e in val:
                total_loss += loss_sum(e).item()
                tokens += sum(1 for t in e["labels"] if t != -100)
        model.train()
        return total_loss / tokens

    rng = random.Random(SEED)
    step = 0
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch):
            batch = [train[i] for i in order[start : start + args.batch]]
            tokens = sum(sum(1 for t in e["labels"] if t != -100) for e in batch)
            for group in optim.param_groups:
                group["lr"] = lr_at(step, total, args)
            began = time.time()
            batch_loss = 0.0
            for e in batch:
                loss = loss_sum(e) / tokens
                loss.backward()
                batch_loss += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.clip).item()
            optim.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            record = {
                "step": step,
                "epoch": epoch + 1,
                "loss": batch_loss,
                "grad_norm": grad_norm,
                "lr": optim.param_groups[0]["lr"],
                "tokens": sum(len(e["input_ids"]) for e in batch),
                "seconds": round(time.time() - began, 1),
                "max_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            if step % args.eval_every == 0 or step == total:
                record["val_loss"] = validate()
            if not (math.isfinite(batch_loss) and math.isfinite(grad_norm)):
                print(json.dumps(record), flush=True)
                raise RuntimeError("non-finite loss or gradient norm")
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
        model.save_pretrained(args.out / f"adapter_epoch{epoch + 1}")
        print(f"saved {args.out / f'adapter_epoch{epoch + 1}'}", flush=True)
    model.save_pretrained(args.out / "adapter_final")
    print(f"done; adapter in {args.out / 'adapter_final'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
