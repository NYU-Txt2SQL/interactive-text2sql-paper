# RL training with verl

This folder trains the interactive agent with [verl](https://github.com/verl-project/verl) v0.9.1. Its `MiniInteractAgentLoop` plays real mini-interact tasks inside verl. [`training/grpo/verl.sbatch`](../../../training/grpo/verl.sbatch) builds the training environment, runs two small smoke tests, trains LoRA adapters on Qwen3.5-9B with GRPO, a language-model user, validation and checkpoints, or fine-tunes LoRA adapters on the S3 teacher's runs with supervised learning.

## Setup

Run from this repository on a GPU node that can reach the internet:

```bash
bash training/grpo/verl.sbatch setup
```

Setup locates `interactive-text2sql` from the script location and installs verl in `interactive-text2sql/verl`, with its Python 3.12 environment at `interactive-text2sql/verl/.venv`, separate from the project's `.venv`. This works when launching the script from another directory too. For Slurm, submit from the repository root or set `REPO` explicitly, because Slurm copies the script to its spool directory. Set `VERL_ROOT` to override the checkout location. The checkout is ignored by Git.

`HPC_STORAGE=home` selects `/home/$USER` for the default model and uv cache locations; `scratch` (the default) selects `/scratch/$USER`. It does not change the repository or verl installation location. Explicit `MODEL_PATH` and `UV_CACHE_DIR` values take precedence. Setup downloads the model and GSM8K, writes the toy task to `data/toy-interact`, and runs the agent-loop and grader tests in the new environment. The CUDA 13 packages require NVIDIA driver 580 or newer.

verl v0.9.1's lock points FlashAttention 2.8.3 at a retired release URL that returns 404. Before syncing, setup runs [`training/grpo/fix_verl_lock.py`](../../../training/grpo/fix_verl_lock.py) to update only those wheel entries in the **verl checkout's** `uv.lock` to the [restored Python 3.12 / Torch 2.11 build](https://github.com/verl-project/verl-wheelhouse/releases/tag/flash-attention-v2.8.3-py3.12-torch2.11.0), with SHA-256 hashes for x86_64 and aarch64. Package versions stay unchanged. If setup previously failed with this 404, pull the project update and run the same setup command again; there is no need to delete the existing checkout or environment. Setup also imports `flash_attn` to check that its native extension loads.

## Smoke tests

```bash
bash training/grpo/verl.sbatch gsm8k
bash training/grpo/verl.sbatch toy
```

Both also run through Slurm, as `HPC_STORAGE=home bash hpc/submit.sh --account=ACCOUNT --partition=PARTITION training/grpo/verl.sbatch gsm8k` (use `scratch` for scratch storage). This also selects the Slurm log directory; see the [HPC guide](../../../hpc/README.md#choose-scratch-or-home). A run writes `outputs/verl/<name>-<time>/train.log` and ends with one PASS or FAIL line per check, each read from the metrics of the training step:

| Run | Check | Evidence in the log |
|---|---|---|
| Both | Ray ran one training step | `training/global_step` is 1 |
| Both | vLLM generated the rollouts | Generation time and response length are above 0 |
| Both | FSDP actor took an optimizer step | Update time and learning rate are above 0, and the gradient norm is finite |
| `gsm8k` | GRPO advantages differ within the batch | The largest advantage is above the smallest |
| `gsm8k` | The update changed the parameters | The gradient norm is above 0 |
| `toy` | The agent loop ran more than one turn | Mean turns per episode are above 2 |
| `toy` | Rewards are in the ledger's range | Every reward is between -0.5 and 1 |

`gsm8k` samples 128 questions 8 times each and `toy` runs 16 copies of the toy task 4 times each. A model this small does not solve the toy task, so `toy` shows that the agent loop works inside training, not that the policy improves.

## Agent loop

[`episode.py`](episode.py) advances one task by one model reply at a time. It applies the evaluation harness's own parser, action prices, budget, format-error rules, tools and grader, so the cost ledger fills in as it does in evaluation and the reward is the ledger's 1[pass] − 0.25 · C/B. [`agent_loop.py`](agent_loop.py) is the verl side. Each turn it sends the model the prompt the batch runner sends, the harness's prompt rebuilt from the task's history in the run's context layout as the only user message, which is also how the SFT examples are built. Each turn returns as its own sample of that prompt and the reply, every sample carries the episode's reward, and only the reply tokens are trained. verl's v1 trainer, the default in 0.9.1, accepts several samples per episode and gives every turn the GRPO advantage of the episode's last sample. A turn whose prompt leaves no room for a reply within `rollout.max_model_len` ends the episode as a scored failure.

[`toy.py`](toy.py) holds a toy task in mini-interact's format, a user whose answers are scripted, and eleven agent replies that call all nine actions. The replies ask twice, send one reply with no action, which costs 0.2, and overspend on the final submission. They cost 12.7 against a budget of 10 and pass, so the reward is 1 − 0.25 · 12.7/10 = 0.6825.

Two test files check this, and the second needs verl:

```bash
uv run pytest tests/test_rl_episode.py
verl/.venv/bin/python -m pytest tests/test_rl_agent_loop.py
```

The first sends the scripted replies, and eight other runs that end in different ways, through both the episode and the real batch runner and compares their records. The second sends the scripted replies through verl's agent-loop classes with a scripted model in place of vLLM. Check real-task preparation and simulator behavior with `uv run pytest tests/test_rl_benchmark.py`; these checks use a fake API client.

## Real mini-interact tasks

`mini-interact` runs real tasks with the language-model user, evaluates the policy before and
after training, and saves checkpoints and trajectories. It uses **4096 tokens per reply,
60 actions and a 32768-token context**. The `mini_interact_benchmark` entry in
[`training/grpo/verl_agent_loops.yaml`](../../../training/grpo/verl_agent_loops.yaml) selects the real user;
the separate toy entry keeps the small smoke-test limits.

On the GPU node, after setup and preparing the dev split with its answer key:

```bash
# Plain setup downloads the 0.5B smoke policy. Select 9B explicitly for real tasks.
HPC_STORAGE=home MODEL=Qwen/Qwen3.5-9B \
  MODEL_PATH="$PWD/models/Qwen3.5-9B" bash training/grpo/verl.sbatch setup

export HPC_STORAGE=home
export OPENAI_API_KEY=...  # or load your private simulator environment file
export OPENAI_BASE_URL=...  # optional, for an OpenAI-compatible provider
export USER_MODEL=gpt-6-luna
export MODEL_PATH="$PWD/models/Qwen3.5-9B"
export GPUS=4
export ROLLOUT_GPU_MEMORY_UTILIZATION=0.6
export RUN_DIR="$PWD/outputs/verl/mini-interact-first"
ALLOW_DEV_TRAINING=1 TRAIN_LIMIT=4 TOTAL_STEPS=1 bash training/grpo/verl.sbatch mini-interact
```

The default task file is `data/mini-interact/mini_interact_dev.jsonl`. The last two tasks are
reserved for validation and excluded from training. Dev is the evaluation split, so `prepare`
refuses to write a training file from mini-interact or BIRD-Dev-Interactive tasks unless
`ALLOW_DEV_TRAINING=1` is set, which these smoke commands do because their model is not evaluated.
A real training run sets `TASKS_PATH` to a file of training tasks, such as the BIRD training tasks
from `bird_tasks build`, and leaves the variable unset. Validation files may use dev. `TRAIN_LIMIT=4` selects a small real batch
for the first complete run; omit it to prepare all remaining dev tasks. The default runs one
GRPO step with four tasks sampled twice. Each turn is one sample, and verl updates the actor once
per mini-batch of `PPO_MINI_BATCH_SIZE` tasks (default `TRAIN_BATCH_SIZE`) times `ROLLOUT_N`
samples, so a step of eight episodes averaging five turns makes about five updates. Set
`TOTAL_STEPS`, `TRAIN_BATCH_SIZE`, `ROLLOUT_N`, `PPO_MINI_BATCH_SIZE` and optionally
`TOTAL_EPOCHS` for longer runs. The benchmark command uses FSDP2 and trains
LoRA adapters on a BF16 base with no CPU offload, as [LoRA settings](#lora-settings) describes.
`AGENT_LOOP=mini_interact_template` swaps the Luna user for the template user, which answers from each task's hidden facts, needs no API key and suits a smoke run. `VAL_ROLLOUT_N`, `VAL_DO_SAMPLE` and `VAL_TEMPERATURE` set how many episodes validation plays per task and how it samples (default one greedy episode), and `TEST_FREQ=-1` skips validation after training steps. `NORM_ADV_BY_STD=False` subtracts each group's mean reward without dividing by the group's standard deviation, so a group whose episodes all pass or all fail, and differ only by cost, gets small updates. The default keeps verl's division. The GRPO pilot on Colab used eight sampled episodes at temperature 1.0 to measure solve rates before its update. `ROLLOUT_GPU_MEMORY_UTILIZATION` sets vLLM's memory fraction. Training and log-probability calculation use one trajectory per GPU per
microbatch, with gradient accumulation preserving the full GRPO batch. This accommodates
trajectories up to the 32768-token context without a smaller dynamic token-budget cap. One update
checks the integration; it does not establish benchmark performance. The 0.5B smoke model can
also run this command, but may produce only format errors and no GRPO learning signal.
GRPO normalizes the ledger rewards within each task's sampled group. KL is excluded from
the reward (`algorithm.use_kl_in_reward=False`); the actor loss has a separate KL regularizer
with coefficient 0.001. verl's shared `ppo_loss` function applies the clipped policy objective
to the GRPO advantages; no critic is used.
The benchmark command defaults to Qwen3.5-9B on four GPUs, preferring a matching directory
under the repository's `models/` when present, and otherwise using the selected storage root.
Thinking is disabled in both training and validation through
`data.apply_chat_template_kwargs.enable_thinking=False`, matching the local agent settings.
The completed 9B run trained every weight in FP32 across two dual-A100 nodes (see below),
before the launcher changed to LoRA.

### LoRA settings

The launcher trains LoRA adapters and leaves the base model frozen. The base loads in BF16,
and parameter, optimizer and policy offload are off, because the frozen base needs no FP32
master copy and the adapters with their optimizer state take about 1 GB. Qwen3.5-9B in BF16
is about 18 GB, which FSDP2 splits to about 9 GB per GPU on two GPUs, beside vLLM's share of
the same GPUs. The FP32 run before it offloaded parameters and optimizer state to the CPU and
took 314 s for one step of four tasks sampled twice. The LoRA smoke test on Burst (Slurm job
33882, Nov 15) ran the same step of four tasks sampled twice with Qwen3.5-9B, rank-32 adapters,
a BF16 base and no offload, on one node with two A100 GPUs. The step took 461 s: 108 s for
generation, 124 s for the old-policy log-probabilities, 7 s for the reference log-probabilities,
155 s for the actor update and 63 s for the checkpoint. Peak actor memory was 28.3 GB allocated
and 29.9 GB reserved per GPU, beside vLLM's share of the same GPUs, so LoRA fits two A100s
without offload.

| Variable | Default | Setting |
|---|---|---|
| `LORA_RANK` | 32 | `actor_rollout_ref.model.lora_rank`; 0 trains every weight |
| `LORA_ALPHA` | 64 | `actor_rollout_ref.model.lora_alpha` |
| `LORA_TARGET_MODULES` | `all-linear` | `actor_rollout_ref.model.target_modules` |
| `LORA_EXCLUDE_MODULES` | `.*visual.*` | `actor_rollout_ref.model.exclude_modules` |
| `LORA_ADAPTER_PATH` | unset | `actor_rollout_ref.model.lora_adapter_path`, a saved adapter to start from |
| `FSDP_MODEL_DTYPE` | `bf16` | `actor_rollout_ref.actor.fsdp_config.model_dtype` |
| `FSDP_OFFLOAD` | `False` | parameter, optimizer and policy offload together |
| `ACTOR_LR` | `1e-5`, or `1e-6` with `LORA_RANK=0` | `actor_rollout_ref.actor.optim.lr` |

Qwen3.5 has a vision tower, which these text tasks never use, so `LORA_EXCLUDE_MODULES` keeps
adapters off it, as verl's vision-language LoRA example does. The launcher also sets
`rollout.load_format=safetensors` and `rollout.layered_summon=True`, which verl's LoRA guide
requires and recommends: vLLM loads the base from disk once, and after each update the actor
gathers the adapters one layer at a time and sends only them. `model.lora.merge` stays at its
default of false, so vLLM serves the adapters beside the base and the weights are never
merged during training. Gradient checkpointing is on. verl scores the reference policy for the
KL term on the actor with the adapters switched off, so a LoRA run loads no reference model.
It still passes the reference log-probability batch settings, which verl 0.9.1's config check
requires even without a reference model. The learning rate is 1e-5, the top of the 3e-6
to 1e-5 range in verl's LoRA examples, because adapters start at zero and need a larger step than
the 1e-6 kept for full fine-tuning.

A two-GPU run on one dual-A100 node:

```bash
ALLOW_DEV_TRAINING=1 GPUS=2 NNODES=1 TRAIN_LIMIT=4 TOTAL_STEPS=1 \
  bash training/grpo/verl.sbatch mini-interact
```

`LORA_RANK=0` restores full fine-tuning as it ran on Nov 12: FP32 master weights, CPU offload
and a separate reference model. It requests four GPUs and needs roughly 120 GB of disk per
checkpoint for the model and optimizer shards. For a Slurm job, request the same four GPUs
and sufficient CPU RAM:

```bash
HPC_STORAGE=home ALLOW_DEV_TRAINING=1 LORA_RANK=0 GPUS=4 bash hpc/submit.sh --account=ACCOUNT \
  --partition=a100-4-std --gres=gpu:4 --mem=300G --cpus-per-task=24 \
  training/grpo/verl.sbatch mini-interact
```

If the account permits only the dual-A100 partition, use two nodes instead. `GPUS` is the
number per node and `NNODES` is the node count; the launcher starts a Ray cluster over the
allocated nodes before training. Node addresses are added to `NO_PROXY` for local rollout RPC.

```bash
HPC_STORAGE=home ALLOW_DEV_TRAINING=1 GPUS=2 NNODES=2 TRAIN_LIMIT=4 TOTAL_STEPS=1 \
  bash hpc/submit.sh --account=ACCOUNT --partition=c24m170-a100-2 \
  --nodes=2 --ntasks=2 --ntasks-per-node=1 --gres=gpu:2 \
  --mem=160G --cpus-per-task=24 training/grpo/verl.sbatch mini-interact
```

Two already-running, idle GPU allocations owned by the current user can also be used. Start
the launcher on the first allocation's first node and list the allocation IDs in that order:

```bash
GPUS=2 NNODES=2 EXISTING_SLURM_JOBS=HEAD_JOB_ID,WORKER_JOB_ID \
  ALLOW_DEV_TRAINING=1 TRAIN_LIMIT=4 TOTAL_STEPS=1 bash training/grpo/verl.sbatch mini-interact
```

Keep both allocations running until training finishes. `cluster.py` checks ownership and
running state before starting Ray through `srun --jobid` in each allocation.
The launcher explicitly forwards the environment with `--export=ALL`, restores compiler
paths and clears conflicting GPU visibility variables. It checks Python/CUDA compilation
and required environment variables on both Slurm nodes and Ray workers before loading the
model. Credential values are never printed by these checks.

`TASKS_PATH`, `TRAIN_OFFSET`, `VAL_TASKS_PATH`, `VAL_LIMIT` and `VAL_OFFSET` control task
selection. The default `VAL_OFFSET=-2` takes the last two tasks. Task files and support files
are validated before training; locked test tasks are refused. Training data are written to
`data/rl-mini-interact/{train,val}.parquet` (override with `DATASET_DIR`). Use separate
`DATASET_DIR` values for concurrent jobs with different selections.

`PATIENCE_BUDGET` (default 6) is the patience p in each task's budget B = 6 + 2m + p, and the
launcher passes it to both the training and the validation `prepare` calls. It takes one value
or a comma list such as `PATIENCE_BUDGET=0,6,14`. With a list, each task gets one value, chosen
from a SHA-256 hash of its `instance_id`, so a task keeps the same patience across runs and
machines and every rollout in its GRPO group has the same budget. `prepare` stores the value in
the row's `extra_info`, which the agent loop reads to build the episode, and prints how many
tasks got each value.

[`simulator.py`](simulator.py) reuses the benchmark's v2 encoder/decoder prompts, including its
schema, ambiguities and reference SQL. GPT-6 users run with reasoning effort `none` and
temperature 0, matching the existing evaluation defaults. Credentials are read from the
environment, and `SIMULATOR_ENV` can name a private shell file to source. The settings travel
in the request body, as the batch runner sends them, so the project's OpenAI library accepts
them. Timeouts, rate limits and server errors are retried up to five times and then stop the
job, as do truncated simulator replies. A request the provider refuses outright, such as one a
policy filter flags, is answered with the official out-of-scope reply instead, so one refused
question cannot end a run, and the episode's `simulator_refusals` metric counts it. Each
successful ask records both simulator calls in the episode ledger. To check the live user
separately:

```bash
verl/.venv/bin/python -m interactive_text2sql.rl.benchmark simulator \
  --tasks data/mini-interact/mini_interact_pilot.jsonl --limit 1
```

Both validation passes use **the same verl agent loop as training**, including prompts,
tools, grading and limits, and verl scores each episode by its last sample. Their results are in `train.log` and `validation/{0,1}.jsonl`;
training trajectories are in `rollouts/1.jsonl`. For longer runs, filenames follow the step
number. Checkpoints are saved at `checkpoints/global_step_<step>/actor`, with the latest two
kept. A LoRA checkpoint holds the BF16 base and the adapters as one shard per GPU, about 18 GB
in all, with the optimizer state for the adapters alone.

Each reply ends at its first finished action, as in the batch runner. Generation stops at the
closing `</action>` tag or the `Observation:` marker, the tag stays in the trained tokens so
the policy learns to close its action, and anything generated after it is dropped. A reply that
uses all 4,096 tokens without an action gets the runner's cut-reply error, and `ask()` and
`submit()` arguments are unquoted by the runner's own rule. The `mini_interact_benchmark` and
`mini_interact_template` entries in `training/grpo/verl_agent_loops.yaml` run in the compact layout, which
the team chose for S2, S3 and S4, and each episode reports `context_overflow` with its other
metrics.

Each sample holds one reply, so `data.max_response_length` is the **4096 per-reply** limit and
`data.max_prompt_length` is **28672**, the 32,768-token context less one reply. The loop rejects
smaller capacities, because verl would otherwise cut a long prompt or reply silently.
`tests/test_rl_episode.py` checks that each rebuilt prompt is the one the batch runner sends, in
the compact and transcript layouts, and `tests/test_rl_agent_loop.py` checks that each sample's
prompt is that text under the chat template.

### Verified run (2026-11-12)

On top of `ca4ba97`, the changes in this directory completed Qwen3.5-9B training with
verl 0.9.1, vLLM 0.24.0 and Torch 2.11.0+cu130 on two nodes, each with two
A100-SXM4-40GB GPUs. The run used FP32 FSDP2, CPU parameter/optimizer offload,
which is now `LORA_RANK=0`, with `GPUS=2 NNODES=2 TRAIN_LIMIT=4 TOTAL_STEPS=1`, patience 6, two samples per task,
thinking off and the API user `gpt-6-luna`. `VAL_BEFORE_TRAIN=False` skipped the
initial validation; use the default `True` for a new before/after run.

| Evidence | Observed result |
|---|---|
| GRPO update | `training/global_step:1`, gradient norm 1.6568177 |
| Training rollouts | 8 trajectories, mean reward -0.12748325, range -0.30714285 to 0.875 |
| Timings | Generation 128.31 s; actor update 186.19 s |
| Post-training validation | 2 tasks, 0 passes, mean reward -0.20876736 |
| Live simulator in validation | 10 API calls across 5 questions |
| Checkpoint | Actor and optimizer shards for all 4 ranks at `global_step_1/actor` |

Local evidence is under
`outputs/verl/mini-interact-qwen35-9b-fsdp2-fp32-20261112-r10/`: `train.log`,
`rollouts/1.jsonl`, `validation/1.jsonl` and `checkpoints/global_step_1/actor/`.
The earlier 0.5B real-task integration run at
`outputs/verl/mini-interact-complete-20261112/` contains both validation steps 0 and 1,
but had zero gradient and no simulator questions. The 9B run confirms a nonzero update
and real simulator calls. Neither small run establishes a policy improvement.
All artifacts stay local and are ignored by Git.

### Export and matching evaluation

Exporting a LoRA checkpoint for serving takes two steps. verl's merger first joins the
per-GPU shards and writes the adapter to `lora_adapter/` in its target folder, beside a copy
of the unchanged base:

```bash
verl/.venv/bin/python -m verl.model_merger merge --backend fsdp \
  --local_dir "$RUN_DIR/checkpoints/global_step_1/actor" \
  --target_dir "$RUN_DIR/merged"
```

[`export_lora.py`](export_lora.py) then merges that adapter into the base model with PEFT and
writes a complete model folder, with the base's tokenizer and chat template, that vLLM or a
GGUF conversion loads like any other model:

```bash
verl/.venv/bin/python -m interactive_text2sql.rl.export_lora \
  --base "$MODEL_PATH" --adapter "$RUN_DIR/merged/lora_adapter" --output "$RUN_DIR/model"
```

The merge runs in FP32 and the weights are saved in BF16 unless `--dtype fp32` or `fp16` is
given. The command refuses an adapter whose weights do not fit the base, and it prints the
size of the saved update relative to the adapter's update. A value far from 1 means the update
was smaller than BF16 can hold on top of the base weights, which a short run at a low learning
rate can produce. In that case the exported model does not behave as the trained policy did,
and the adapter is evaluated unmerged instead.

To evaluate a saved adapter with the matching protocol and no merge, pass it to a
validation-only run in a new output directory. The base model stays the one it was trained on:

```bash
LORA_ADAPTER_PATH="$RUN_DIR/merged/lora_adapter" RUN_DIR="$RUN_DIR/evaluate" VAL_ONLY=True \
  ALLOW_DEV_TRAINING=1 TRAIN_LIMIT=4 bash training/grpo/verl.sbatch mini-interact
```

To evaluate the exported model instead, set `MODEL_PATH="$RUN_DIR/model"` and leave
`LORA_ADAPTER_PATH` unset. The run then adds new adapters, which start at zero and leave the
model unchanged. For evaluation on a dual-A100 node, also set `GPUS=2 NNODES=1`. A checkpoint
from a `LORA_RANK=0` run needs only the merger command, whose target folder is then the
complete model.

The training launcher clears an inherited `VLLM_PORT`: a standalone inference configuration's
fixed port would make the distributed workers of multiple rollout replicas collide.

Compilation caches live on each node under `/tmp/text2sql-verl-$USER`; `NODE_CACHE_ROOT`
can select another node-local directory. Shared NFS kernel caches can produce stale file
handles when multiple nodes compile concurrently. Entropy is computed in chunks for long
trajectories. The standard language-model head preserves FSDP2's CPU offload hooks.

`VAL_BEFORE_TRAIN=False` skips a repeated initial validation when a matching baseline is
already recorded. `VAL_ONLY=True` always enables validation before exiting.

## Supervised fine-tuning for S3

`bash training/grpo/verl.sbatch sft` fine-tunes LoRA adapters on Qwen3.5-9B with verl 0.9.1's own SFT
trainer (`verl/trainer/sft_trainer.py`, started with torchrun as verl's examples do), so the
adapter it saves is the kind GRPO continues from through `LORA_ADAPTER_PATH`. Its input is the
JSON Lines that `interactive_text2sql.sft_data` writes from the teacher's ideal runs, one agent turn
per line: the exact prompt the agent received as the user message and the teacher's reply, cut
after its first action, as the assistant message, with `task_id`, `turn`, `patience`, `hidden`
and `run_dir` beside them. The train and validation files are split by task, so validation loss is
measured on tasks the adapter never saw.

[`sft.py`](sft.py) converts the two files to `train.parquet` and `val.parquet` with a `messages`
column, which verl's `MultiTurnSFTDataset` reads (`verl/utils/dataset/multiturn_sft_dataset.py`).
It checks that every example alternates user and assistant turns and ends with a reply, that no
task is in both files, and that neither file holds a mini-interact or BIRD-Dev-Interactive task
unless `ALLOW_DEV_TRAINING=1`. Given the model's tokenizer it measures each example under the
serving chat template and drops any example longer than 32,768 tokens. verl can only cut a long
sequence at its end, which would remove the very reply being trained, and evaluation ends a call
of that length as a context overflow, so the agent never answers such a prompt. The launcher runs
the conversion on the GPU node before training:

```bash
SFT_TRAIN=$PWD/data/sft/train.jsonl SFT_VAL=$PWD/data/sft/val.jsonl \
  RUN_DIR=$PWD/outputs/verl/sft bash training/grpo/verl.sbatch sft
```

### Chat template and loss

The agent is served with thinking off, so llama.cpp renders each call as the user turn followed by
`<|im_start|>assistant\n<think>\n\n</think>\n\n`, and the reply is generated after the empty think
block. Qwen3.5's template renders an assistant message that follows the last user turn with that
same block, `<think>\n` plus empty reasoning plus `\n</think>\n\n`, before its content, so each
training sequence holds exactly the tokens the agent saw and produced. verl tokenizes each message
on its own (behind an empty user turn, because Qwen3.5's template refuses a conversation with no
user turn), takes the generation prompt from the template with `enable_thinking=False`, and masks
it out of the loss. The loss therefore covers the reply, its `<|im_end|>` and the newline after
it, and not the role header or the think block, which at inference are part of the prompt.
`data.ignore_input_ids_mismatch=False` keeps verl's check that the per-message tokens equal the
whole conversation's. On the 27B comparison runs with the Qwen3.5-9B tokenizer, all 291 per-turn
examples passed that comparison.

The template from Hugging Face, which verl reads, turns thinking on when `enable_thinking` is
unset, where the GGUF's copy turns it off, so the launcher always passes
`data.apply_chat_template_kwargs.enable_thinking=False`. verl 0.9.1's SFT config also sets
`data.enable_thinking_default` to the YAML string `none` (`verl/trainer/config/sft_trainer_engine.yaml`),
which Python reads as true, so the launcher sets it to False as well. The loss is the mean
negative log-likelihood over the reply tokens of the whole batch (`sft_loss` in
`verl/workers/utils/losses.py`).

### Settings

| Variable | Default | Setting |
|---|---|---|
| `SFT_TRAIN`, `SFT_VAL` | `data/sft/train.jsonl`, `data/sft/val.jsonl` | input files for `sft.py prepare` |
| `DATASET_DIR` | `data/sft-parquet` | where the parquet files are written |
| `SFT_EPOCHS` | 2 | `trainer.total_epochs` |
| `SFT_LR` | `1e-4` | `optim.lr`, with 3% warmup and a cosine decay to 10% |
| `SFT_BATCH_SIZE` | 32 | `data.train_batch_size`, examples per optimizer step |
| `SFT_MAX_LENGTH` | 32768 | `data.max_length` and the prepare cut-off |
| `SFT_MAX_TOKENS_PER_GPU` | `SFT_MAX_LENGTH` | `data.max_token_len_per_gpu`, tokens per micro-batch |
| `SFT_SAVE_FREQ` | 100 | `trainer.save_freq` in steps; the last step is always saved |
| `SFT_TEST_FREQ` | 10 | `trainer.test_freq` in steps, so short runs show where validation loss levels off |
| `SFT_KEEP_CHECKPOINTS` | unset, all kept | `trainer.max_ckpt_to_keep` |
| `SFT_FUSED_KERNELS` | `True` | `model.use_fused_kernels` |
| `SP_SIZE` | 1 | `engine.ulysses_sequence_parallel_size` |
| `LORA_RANK`, `LORA_ALPHA` | 32, 64 | `model.lora_rank`, `model.lora_alpha` |
| `LORA_TARGET_MODULES`, `LORA_EXCLUDE_MODULES` | `all-linear`, `.*visual.*` | `model.target_modules`, `model.exclude_modules` |
| `LORA_ADAPTER_PATH` | unset | `model.lora_adapter_path`, an adapter to continue from |
| `TOTAL_STEPS` | unset | `trainer.total_training_steps` |
| `SFT_SMOKE` | unset | 1 takes the 16 longest examples, up to 16 validation examples, two steps of 8 |

The adapters match GRPO's (rank 32, alpha 64, every linear layer outside the vision tower) on a
BF16 base with no offload, and GRPO loading the adapter takes its rank and alpha from the saved
`adapter_config.json`. The model keys are in `verl/trainer/config/model/hf_model.yaml`, the
engine keys in `verl/trainer/config/engine/fsdp.yaml`, the optimizer keys in
`verl/trainer/config/optim/fsdp.yaml`, and the data and trainer keys in
`verl/trainer/config/sft_trainer_engine.yaml`. All 41 overrides were composed against those files
with Hydra.

The learning rate is 1e-4. LoRA SFT usually runs at 1e-4 to 2e-4, and verl's own Qwen3-8B LoRA
example uses 1e-4 at alpha 16 with rank 32 (`examples/sft/gsm8k/run_qwen3_8b_fsdp.sh`). Our alpha of
64 scales the adapters' output four times as much, so 1e-4 is the lower end of the usual range.
GRPO keeps 1e-5 after it. Each example carries only about 140 reply tokens among about 4,300, so a
batch of 32 examples trains on about 4,500 tokens per step, about six teacher runs.

Each GPU packs whole examples into micro-batches of up to 32,768 tokens (`data.use_dynamic_bsz`)
and accumulates gradients over the 16 examples it gets per step, which is about three micro-batches
at the typical example length. verl requires the token budget to be at least the longest example
(`verl/utils/seqlen_balancing.py`). A full-vocabulary logits tensor for 32,768 tokens is 16 GB in
BF16 (vocabulary 248,320) and its gradient as much again, which, beside the 9 GB base shard, would
not fit a 40 GB A100. The same arithmetic gives about 29 GB for the GRPO smoke test's trajectories of about 15,000
tokens, which peaked at 28.3 GB. Fused kernels compute the log-probabilities from the hidden states in chunks
without materializing the logits (`verl/models/transformers/qwen3_5.py`), so the expected peak is
about 20 to 25 GB. The smoke option trains on the longest examples to measure it. If it runs out
of memory, `SP_SIZE=2` splits each sequence across both GPUs, or a lower `SFT_MAX_LENGTH` drops
the longest examples, and prepare prints how many.

### Checkpoints and the adapter

Every `SFT_SAVE_FREQ` steps and at the last step verl writes
`checkpoints/global_step_<step>/` with the BF16 base and adapters as one shard per GPU
(`model_world_size_2_rank_<r>.pt`), the adapters' optimizer state, `huggingface/` with the config,
tokenizer and processor, `lora_train_meta.json` with the rank and alpha, and the data loader's
position, about 18 GB in all. Validation loss (`val/loss` in `train.log`) is computed at the same
steps, so the checkpoint to keep is the one with the lowest validation loss. `trainer.resume_mode=auto`
continues from the newest checkpoint under the same `RUN_DIR`, including the position within the
epoch, so a job that reaches its time limit is resubmitted with the same command.

The adapter is extracted as for GRPO, except that an SFT checkpoint has no `actor/` folder:

```bash
verl/.venv/bin/python -m verl.model_merger merge --backend fsdp \
  --local_dir "$RUN_DIR/checkpoints/global_step_<step>" --target_dir "$RUN_DIR/merged/global_step_<step>"
```

`$RUN_DIR/merged/global_step_<step>/lora_adapter` is then what S4 passes as `LORA_ADAPTER_PATH`,
and what [`export_lora.py`](export_lora.py) merges into the base for vLLM or a GGUF conversion.
Training and GRPO build the model through the same FSDP engine (`verl/workers/engine/fsdp/transformer_impl.py`),
so the adapter's module names are the ones GRPO's PEFT model expects. For the S2 runner on
llama.cpp, the merged model is converted with llama.cpp's `convert_hf_to_gguf.py`. A LoRA GGUF
from `convert_lora_to_gguf.py` is untested here: llama.cpp's Qwen3.5 converter reorders the value
heads of the linear-attention layers, and the adapters on those layers would need the same change.
The merged model's chat template is Hugging Face's, which differs from the current GGUF's only
when `enable_thinking` is unset, and the runner always sends it as false.

### Run time

The 27B teacher's 33 passed comparison runs average 5.4 agent turns and 22,800 tokens summed over
their per-turn examples, measured with the Qwen3.5-9B tokenizer, so 800 runs are about 4,300
examples and 18 million tokens per epoch, and 2,000 runs about 10,800 examples and 46 million. The
GRPO smoke test's actor update, a forward and backward pass with gradient checkpointing over
123,519 tokens on two A100s, took 155 s, or about 800 tokens per second. At that rate an epoch takes
about 6.4 hours for 800 runs and 16 hours for 2,000, with 134 and 337 steps of 32 examples. Validation
on 5% of the tasks is a forward pass of about 0.9 or 2.3 million tokens, about 6 or 16 minutes each.
Two epochs therefore take about 13 hours for 800 runs and 34 hours for 2,000, plus a few minutes of
startup. The SFT step packs several examples per micro-batch and needs no rollout, so it may run
faster than the GRPO update did, and the smoke run's `train.log` gives the measured step time.
