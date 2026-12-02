"""Train a Qwen LoRA adapter on binary per-turn feedback using KTO on one or more GPUs.

Input JSONL rows contain task_id, messages (one user prompt and one assistant response),
and a boolean label. A row may also carry a positive weight that scales its loss, and a kind
such as "ask" or "submit", whose implicit rewards are then logged separately. The frozen
reference is the initial policy, including --adapter if given.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from colab_sft import SEED, encode, model_class, read_examples

from interactive_text2sql.rl.kto_curves import plot_curves
from interactive_text2sql.rl.sft import check_split


@dataclass
class Pair:
    prompt: list[int]
    reply: list[int]
    label: bool
    kl_reply: list[int]
    reference: float = math.nan
    kl_reference: float = math.nan
    weight: float = 1.0
    kind: str = "submit"


def read_feedback(path: Path) -> list[dict]:
    rows = read_examples(path)
    for i, row in enumerate(rows, 1):
        if type(row.get("label")) is not bool:
            raise ValueError(f"{path}:{i} needs a boolean label")
        if not isinstance(row.get("task_id"), str) or not row["task_id"].strip():
            raise ValueError(f"{path}:{i} needs a task_id")
        if any(
            not isinstance(m["content"], str) or not m["content"].strip() for m in row["messages"]
        ):
            raise ValueError(f"{path}:{i} needs nonempty prompt and reply text")
        weight = row.get("weight", 1.0)
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{path}:{i} needs a positive finite weight")
        if not isinstance(row.get("kind", "submit"), str) or not row.get("kind", "submit"):
            raise ValueError(f"{path}:{i} needs a kind such as ask or submit")
        # A repeated attempt at the same BIRD question still belongs to the same split.
        row["task_id"] = re.sub(r"__t\d+$", "", row["task_id"])
    return rows


def prepare(tokenizer, rows, name, max_length, seed, limit=None):
    encoded = []
    for row in rows:
        item = encode(tokenizer, row, max_length)
        if item is not None:
            ids = item["input_ids"]
            cut = item["labels"].count(-100)
            extra = (float(row.get("weight", 1.0)), row.get("kind", "submit"))
            encoded.append((ids[:cut], ids[cut:], row["label"], *extra))
    rng = random.Random(seed)
    rng.shuffle(encoded)
    pairs = []
    for i, (prompt, reply, label, weight, kind) in enumerate(encoded):
        # Rotate replies within this split. If the next prompt is identical or its reply
        # overflows our context, try the next donor. No completion is truncated.
        for offset in range(1, len(encoded)):
            other_prompt, other_reply = encoded[(i + offset) % len(encoded)][:2]
            if other_prompt != prompt and len(prompt) + len(other_reply) <= max_length:
                pairs.append(Pair(prompt, reply, label, other_reply, weight=weight, kind=kind))
                break
    if not pairs:
        raise ValueError(f"{name}: need two different prompts with replies that fit --max-length")
    available = len(pairs)
    selected = pairs[:limit]
    if name == "train":
        representatives = {p.label: p for p in pairs}
        if len(representatives) < 2 or len(selected) < 2:
            raise ValueError("KTO training needs both a desirable and an undesirable example")
        # Keep both labels in a capped smoke run, even if the minority class is rare.
        if all(p.label == selected[0].label for p in selected):
            selected[-1] = representatives[not selected[0].label]
    kinds = sorted({p.kind for p in selected})
    by_kind = ", ".join(
        f"{sum(p.kind == k and p.label for p in selected)} desirable and "
        f"{sum(p.kind == k and not p.label for p in selected)} undesirable {k}"
        for k in kinds
    )
    print(
        f"{name}: used {len(selected)} pairs ({by_kind}), "
        f"{len(rows) - len(encoded)} overlength, {len(encoded) - available} without KL donor",
        flush=True,
    )
    return selected


def reply_logp(model, device, prompt, reply):
    """Summed log-probability of only the completion (including end-of-turn)."""
    import torch

    ids = torch.tensor([prompt + reply], device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(reply) + 1).logits
    return -torch.nn.functional.cross_entropy(
        logits[0, :-1].float(), ids[0, -len(reply) :], reduction="sum"
    )


def workers():
    """Return the torchrun rank and world size, also supporting ordinary Python."""
    import torch.distributed as dist

    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def ddp_scorer(model, device):
    """Wrap the scalar score so DDP only tracks one output per forward."""
    import torch
    from torch.nn.parallel import DistributedDataParallel

    class ReplyScorer(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, pair):
            return reply_logp(self.policy, device, pair.prompt, pair.reply)

    scorer = DistributedDataParallel(
        ReplyScorer(model),
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )
    # Keep the initial buffer broadcast. Uneven shards may do different numbers of forwards.
    scorer.broadcast_buffers = False
    return scorer


def cache_reference(model, device, pairs):
    """Score disjoint shards of the frozen initial policy, then share the two scalars per row."""
    import torch
    import torch.distributed as dist

    rank, size = workers()
    scores = torch.zeros((len(pairs), 2), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        shard = range(rank, len(pairs), size)
        for number, index in enumerate(shard, 1):
            p = pairs[index]
            scores[index, 0] = reply_logp(model, device, p.prompt, p.reply)
            scores[index, 1] = reply_logp(model, device, p.prompt, p.kl_reply)
            if rank == 0 and number % 100 == 0:
                print(f"Cached reference scores for {number}/{len(shard)} on rank 0", flush=True)
        if size > 1:
            dist.all_reduce(scores)
        if not scores.isfinite().all().item():
            raise FloatingPointError("Non-finite initial reference log probability")
        for p, values in zip(pairs, scores.tolist(), strict=True):
            p.reference, p.kl_reference = values


def kto_loss(log_ratio, label, kl, beta, desirable_weight, undesirable_weight):
    """KTO loss from Ethayarajh et al. (2024), with an unscaled, detached KL estimate."""
    advantage = beta * (log_ratio - kl)
    if label:
        return desirable_weight * (-advantage).sigmoid()
    return undesirable_weight * advantage.sigmoid()


def score_batch(model, device, pairs, args, *, train, ddp=None):
    """Use the global batch for the KL reference, gradient denominator and metrics."""
    import torch
    import torch.distributed as dist

    rank, size = workers()
    local_pairs = pairs[rank::size]
    with torch.no_grad():
        estimate = sum(
            reply_logp(model, device, p.prompt, p.kl_reply).item() - p.kl_reference
            for p in local_pairs
        )
        if size > 1:
            kl_sum = torch.tensor(estimate, dtype=torch.float64, device=device)
            dist.all_reduce(kl_sum)
            estimate = kl_sum.item()
        estimate /= len(pairs)
        if not math.isfinite(estimate):
            raise FloatingPointError("Non-finite KTO KL estimate")
        kl = max(0.0, estimate)
    loss_sum = positive_reward = negative_reward = 0.0
    # Implicit rewards of the kinds other than submissions, such as questions, by label
    kinds = sorted({p.kind for p in pairs} - {"submit"})
    kind_reward = {(kind, label): 0.0 for kind in kinds for label in (True, False)}
    with torch.set_grad_enabled(train):
        # An empty shard of a short final batch must enter DDP's backward collective.
        if train and not local_pairs:
            (ddp(pairs[0]) * 0).backward()
        for index, p in enumerate(local_pairs):
            sync_later = ddp is not None and index + 1 < len(local_pairs)
            with ddp.no_sync() if sync_later else nullcontext():
                logp = ddp(p) if ddp is not None else reply_logp(model, device, p.prompt, p.reply)
                ratio = logp - p.reference
                loss = p.weight * kto_loss(
                    ratio, p.label, kl, args.beta, args.desirable_weight, args.undesirable_weight
                )
                if train:
                    # DDP averages per-rank gradients; weight each real example equally.
                    (loss * (size / len(pairs))).backward()
            loss_sum += loss.item()
            reward = args.beta * ratio.item()
            if p.label:
                positive_reward += reward
            else:
                negative_reward += reward
            if p.kind != "submit":
                kind_reward[(p.kind, p.label)] += reward
    if size > 1:
        totals = torch.tensor(
            [loss_sum, positive_reward, negative_reward, *kind_reward.values()],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(totals)
        loss_sum, positive_reward, negative_reward, *rest = totals.tolist()
        kind_reward = dict(zip(kind_reward, rest, strict=True))
    positives = sum(p.label for p in pairs)
    negatives = len(pairs) - positives
    metrics = {"loss": loss_sum / len(pairs), "kl": kl}
    if positives:
        metrics["reward_desirable"] = positive_reward / positives
    if negatives:
        metrics["reward_undesirable"] = negative_reward / negatives
    if positives and negatives:
        metrics["reward_margin"] = metrics["reward_desirable"] - metrics["reward_undesirable"]
    for kind in kinds:
        means = {}
        for label, name in ((True, "desirable"), (False, "undesirable")):
            count = sum(p.kind == kind and p.label is label for p in pairs)
            if count:
                means[name] = metrics[f"reward_{kind}_{name}"] = kind_reward[(kind, label)] / count
        if len(means) == 2:
            metrics[f"reward_{kind}_margin"] = means["desirable"] - means["undesirable"]
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Non-finite KTO loss or implicit reward")
    return metrics


def load_policy(args, device):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.model)
    model = model_class(config).from_pretrained(
        args.model,
        dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
        device_map={"": device},
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.rank,
                lora_alpha=args.alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules="all-linear",
                exclude_modules=r".*visual.*",
                task_type="CAUSAL_LM",
            ),
        )
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="base or merged Qwen checkpoint")
    parser.add_argument("--adapter", help="start the policy and reference from this PEFT adapter")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="cap optimizer steps and reference scoring")
    parser.add_argument("--val-limit", type=int, help="cap validation examples for a smoke run")
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=8, help="global examples per optimizer step")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--desirable-weight", type=float, default=1.0)
    parser.add_argument("--undesirable-weight", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    for key in (
        "epochs",
        "max_steps",
        "val_limit",
        "max_length",
        "batch",
        "eval_every",
        "lr",
        "beta",
        "desirable_weight",
        "undesirable_weight",
        "rank",
        "alpha",
    ):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    return args


def run_training(args, device):
    import torch
    from transformers import AutoTokenizer

    rank, size = workers()
    train_rows, val_rows = read_feedback(args.train), read_feedback(args.val)
    check_split(train_rows, val_rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_limit = args.max_steps * args.batch if args.max_steps else None
    train = prepare(tokenizer, train_rows, "train", args.max_length, args.seed, train_limit)
    val = prepare(tokenizer, val_rows, "validation", args.max_length, args.seed + 1, args.val_limit)
    if rank == 0:
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "settings.json").open("x", encoding="utf-8") as settings:
            json.dump({**vars(args), "world_size": size}, settings, default=str, indent=2)
    torch.manual_seed(args.seed)
    model = load_policy(args, device)
    ddp = ddp_scorer(model, device) if size > 1 else None
    if rank == 0:
        model.print_trainable_parameters()
    cache_reference(model, device, train + val)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = math.ceil(len(train) / args.batch) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    rng = random.Random(args.seed)
    log_path = args.out / "train_log.jsonl"
    with log_path.open("x", encoding="utf-8") if rank == 0 else nullcontext() as log:
        step = 0
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for start in range(0, len(train), args.batch):
                model.train()
                batch = train[start : start + args.batch]
                metrics = score_batch(model, device, batch, args, train=True, ddp=ddp)
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                record = {
                    "step": step,
                    "epoch": epoch,
                    "grad_norm": grad_norm.item(),
                    "lr": args.lr,
                    **metrics,
                }
                evaluate = step % args.eval_every == 0 or step == total
                if evaluate:
                    model.eval()
                    validation = score_batch(model, device, val, args, train=False)
                    record.update({f"val_{k}": v for k, v in validation.items()})
                if rank == 0:
                    line = json.dumps(record, allow_nan=False)
                    log.write(line + "\n")
                    log.flush()
                    print(line, flush=True)
                    if evaluate and step < total:
                        plot_curves(log_path)
                if step == total:
                    break
            if step == total:
                break
    if rank == 0:
        adapter_dir = args.out / "adapter_final"
        model.save_pretrained(adapter_dir)
        print(f"Saved adapter to {adapter_dir} and curves to {plot_curves(log_path)}")


def main(argv=None):
    args = parse_args(argv)
    import torch
    import torch.distributed as dist

    size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if device.type == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {local_rank} unavailable for this worker")
        torch.cuda.set_device(local_rank)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("KTO expects a CUDA GPU with BF16 support")
        device = torch.device("cuda", local_rank)
    if size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        run_training(args, device)
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
