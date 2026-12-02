#!/usr/bin/env bash
# verl on a Burst GPU node: smoke tests and real mini-interact GRPO training.
#
#   bash training/grpo/verl.sbatch setup    # once, on a GPU node that can reach the internet
#   bash training/grpo/verl.sbatch gsm8k    # one update on GSM8K, with Ray, vLLM, FSDP and GRPO together
#   bash training/grpo/verl.sbatch toy      # one update through the mini-interact agent loop
#   bash training/grpo/verl.sbatch mini-interact # real tasks, API user, validation and checkpoints
#   bash training/grpo/verl.sbatch sft      # LoRA supervised fine-tuning on the S3 teacher examples
#
# A run can also be submitted from the login node with your account and GPU partition:
#   sbatch --account=ACCOUNT --partition=PARTITION training/grpo/verl.sbatch gsm8k
# Settings are overridden the same way as in hpc/s0_runs.sh, for example GPUS=1 or MODEL_PATH=...
# The checkout and environment default to this repository's verl/ directory.
# HPC_STORAGE selects the default model and uv cache storage (scratch or home).
# For Slurm logs in the selected directory, submit with bash hpc/submit.sh instead of sbatch.
# DRY_RUN=1 prints a run's training command without starting it.
# mini-interact trains LoRA adapters on a BF16 base. LORA_RANK, LORA_ALPHA, LORA_TARGET_MODULES
# and LORA_EXCLUDE_MODULES change the adapters, and LORA_RANK=0 trains every weight in FP32
# with CPU offload.
# PATIENCE_BUDGET is the patience in each task's budget, one value or a comma list such as
# 0,6,14, from which each task gets one value by a hash of its instance_id.
# sft reads SFT_TRAIN and SFT_VAL (JSON Lines from interactive_text2sql.sft_data), trains LoRA
# adapters with the same LORA_* settings, and SFT_SMOKE=1 runs two steps on the longest examples.
#SBATCH --job-name=verl-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# The submit directory may exist only on the login filesystem.
#SBATCH --chdir=/tmp
#SBATCH --output=/scratch/%u/verl-%j.out
set -euo pipefail

export HPC_STORAGE="${HPC_STORAGE:-scratch}"
case "$HPC_STORAGE" in
    scratch|home) storage_root="/$HPC_STORAGE/$USER" ;;
    *) echo "HPC_STORAGE must be scratch or home (got: $HPC_STORAGE)." >&2; exit 2 ;;
esac

# Resolve the checkout from this script, even when launched from another directory.
# Slurm copies scripts to its spool directory; in that case use the submission root.
if [[ -z "${REPO:-}" ]]; then
    script_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
    if [[ -f "$script_repo/pyproject.toml" ]]; then
        REPO="$script_repo"
    elif [[ -f "${SLURM_SUBMIT_DIR:-}/pyproject.toml" ]]; then
        REPO="$SLURM_SUBMIT_DIR"
    else
        echo "Cannot locate interactive-text2sql. Submit from the repository root or set REPO." >&2
        exit 2
    fi
fi
VERL_ROOT="${VERL_ROOT:-$REPO/verl}"
VERL_TAG="${VERL_TAG:-v0.9.1}"
default_model=Qwen/Qwen2.5-0.5B-Instruct
real_model=False
if [[ "${1:-}" == mini-interact || "${1:-}" == sft ]]; then
    default_model=Qwen/Qwen3.5-9B
    real_model=True
fi
MODEL="${MODEL:-$default_model}"
if [[ "$real_model" == True && -z "${MODEL_PATH:-}" && -d "$REPO/models/${MODEL##*/}" ]]; then
    MODEL_PATH="$REPO/models/${MODEL##*/}"
fi
MODEL_PATH="${MODEL_PATH:-$storage_root/models/${MODEL##*/}}"
if [[ "${1:-}" == mini-interact ]]; then
    GPUS="${GPUS:-4}"
else
    GPUS="${GPUS:-2}"
fi
CPUS="${SLURM_CPUS_PER_TASK:-16}"
PY="$VERL_ROOT/.venv/bin/python"

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$REPO/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$storage_root/.cache/uv}"

setup() {
    command -v uv >/dev/null || { echo "Install uv first, as SETUP.md describes." >&2; exit 1; }
    test -f "$REPO/pyproject.toml" || { echo "No repository at $REPO. Set REPO." >&2; exit 1; }
    # verl's locked packages are built for CUDA 13, which needs driver branch 580 or newer
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
    if [[ "${driver%%.*}" -lt 580 ]]; then
        echo "NVIDIA driver $driver is older than 580, so verl $VERL_TAG's CUDA 13 packages cannot run here." >&2
        exit 1
    fi

    if [[ ! -d "$VERL_ROOT/.git" ]]; then
        git clone --depth 1 --branch "$VERL_TAG" https://github.com/verl-project/verl.git "$VERL_ROOT"
    fi
    # The original wheelhouse release was retired; use the restored build for the same ABI.
    # Bootstrap outside the project's Python 3.10 env, before the first frozen sync downloads it.
    uv run --no-project --python 3.12 python "$REPO/training/grpo/fix_verl_lock.py" "$VERL_ROOT/uv.lock"
    # The first uv run builds .venv from verl's own lock file, as its installation guide describes
    (cd "$VERL_ROOT" && uv run --frozen --all-packages --extra vllm --extra fsdp python -c \
        "import torch, vllm, verl, flash_attn; print('verl', verl.__version__, 'vllm', vllm.__version__, 'torch', torch.__version__, 'flash_attn', flash_attn.__version__, 'GPUs', torch.cuda.device_count())")

    # The project requires Python 3.10 and verl 3.12, so the project is put on verl's path instead
    # of installed. The agent loop needs one package beyond verl's, at the version the grader uses.
    echo "$REPO/src" > "$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/interactive_text2sql.pth"
    uv pip install --python "$PY" "$(grep -o 'sqlglot==[0-9.]*' "$REPO/pyproject.toml")"

    "$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL', local_dir='$MODEL_PATH')"
    "$PY" "$VERL_ROOT/examples/data_preprocess/gsm8k.py" --local_save_dir "$REPO/data/gsm8k"
    "$PY" -m interactive_text2sql.rl.toy "$REPO/data/toy-interact"

    # Check the scripted agent loop, real-task simulator protocol and grader in the
    # training environment. The simulator tests use a fake client, with no API calls.
    (cd "$REPO" && "$PY" -m pytest tests/test_rl_agent_loop.py tests/test_rl_benchmark.py tests/test_sqlite_evaluator.py -q -p no:cacheprovider)
    echo "SQLite in the training environment: $("$PY" -c 'import sqlite3; print(sqlite3.sqlite_version)')"
    if [[ -x "$REPO/.venv/bin/python" ]]; then
        echo "SQLite in the evaluation environment: $("$REPO/.venv/bin/python" -c 'import sqlite3; print(sqlite3.sqlite_version)')"
    fi
    echo "Setup done. Next: HPC_STORAGE=$HPC_STORAGE bash training/grpo/verl.sbatch gsm8k"
}

# Check the environment and model, then set the variables every training run on a node needs.
node_env() {
    test -x "$PY" || { echo "No verl environment at $VERL_ROOT. Run: bash training/grpo/verl.sbatch setup" >&2; exit 1; }
    test -f "$MODEL_PATH/config.json" || { echo "No model at $MODEL_PATH. Run setup or set MODEL_PATH." >&2; exit 1; }

    # Batch jobs download nothing, and local requests must not go through the cluster's HTTP proxy
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
    # Concurrent compilation across nodes must not share NFS cache files.
    local node_cache="${NODE_CACHE_ROOT:-/tmp/text2sql-verl-$USER}"
    export VLLM_CACHE_ROOT="$node_cache/vllm" TRITON_CACHE_DIR="$node_cache/triton"
    export TORCHINDUCTOR_CACHE_DIR="$node_cache/torchinductor"
    export CUDA_CACHE_PATH="$node_cache/cuda"
    # FlashInfer's sampler compiles its kernels at startup, which needs nvcc that Burst nodes lack
    export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
    # Slurm may export AMD visibility variables even on NVIDIA allocations.
    # verl rejects ROCR_VISIBLE_DEVICES together with Ray's CUDA_VISIBLE_DEVICES.
    unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
    # A standalone inference config may set this port. verl launches several vLLM
    # replicas; each needs its own internally allocated distributed-worker port.
    unset VLLM_PORT
    export SLURM_EXPORT_ENV=ALL
    nvidia-smi --query-gpu=name,memory.total --format=csv
}

run() {
    local name="$1"
    shift
    local run_dir="${RUN_DIR:-$REPO/outputs/verl/$name-$(date +%Y%m%d-%H%M%S)}"
    run_dir="$(realpath -m -- "$run_dir")"
    # One training step by default. A step updates the actor once per mini-batch of
    # ppo_mini_batch_size tasks times rollout.n episodes, counted in samples, so a mini-interact
    # step, which returns one sample per turn, makes several updates.
    local command=(
        "$PY" -m verl.trainer.main_ppo
        algorithm.adv_estimator=grpo
        algorithm.use_kl_in_reward=False
        actor_rollout_ref.model.path="$MODEL_PATH"
        actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-1e-6}"
        actor_rollout_ref.actor.use_kl_loss=True
        actor_rollout_ref.actor.kl_loss_coef=0.001
        actor_rollout_ref.actor.kl_loss_type=low_var_kl
        actor_rollout_ref.actor.use_dynamic_bsz=True
        actor_rollout_ref.actor.use_torch_compile=False
        actor_rollout_ref.rollout.name=vllm
        actor_rollout_ref.rollout.tensor_model_parallel_size=1
        actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.4}"
        trainer.logger=console
        trainer.project_name=text2sql_verl
        trainer.experiment_name="$name"
        trainer.n_gpus_per_node="$GPUS"
        trainer.nnodes="${NNODES:-1}"
        trainer.val_before_train=False
        trainer.test_freq=-1
        trainer.save_freq=-1
        trainer.total_epochs="${TOTAL_EPOCHS:-${TOTAL_STEPS:-1}}"
        trainer.total_training_steps="${TOTAL_STEPS:-1}"
        trainer.default_local_dir="$run_dir/checkpoints"
        "$@"
    )
    if [[ -n "${DRY_RUN:-}" ]]; then
        printf '%s\n' "${command[@]}"
        return
    fi
    node_env
    mkdir -p "$run_dir"
    if [[ "${NNODES:-1}" -gt 1 ]]; then
        local cluster_args=(--nodes "$NNODES" --gpus "$GPUS" --cpus "$CPUS" --output "$run_dir")
        if [[ -n "${EXISTING_SLURM_JOBS:-}" ]]; then
            cluster_args+=(--jobs "$EXISTING_SLURM_JOBS")
        fi
        "$PY" -m interactive_text2sql.rl.cluster "${cluster_args[@]}"
        export RAY_ADDRESS="$(<"$run_dir/ray_address")"
        export NO_PROXY="$(<"$run_dir/no_proxy")"
        export no_proxy="$NO_PROXY"
        command+=(+ray_kwargs.ray_init.address="$RAY_ADDRESS")
    else
        command+=(ray_kwargs.ray_init.num_cpus="$CPUS")
    fi
    cd "$run_dir"
    local trained=0
    "${command[@]}" 2>&1 | tee train.log || trained=$?
    echo "Log: $run_dir/train.log"
    if [[ "$name" != mini-interact ]]; then
        "$PY" -m interactive_text2sql.rl.smoke "$name" train.log
    fi
    return "$trained"
}

# Start verl's SFT trainer with one process per GPU on this node and the given Hydra settings.
run_sft() {
    local run_dir="$1"
    shift
    local command=(
        "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS"
        -m verl.trainer.sft_trainer
        "$@"
    )
    if [[ -n "${DRY_RUN:-}" ]]; then
        printf '%s\n' "${command[@]}"
        return
    fi
    node_env
    mkdir -p "$run_dir"
    cd "$run_dir"
    local trained=0
    "${command[@]}" 2>&1 | tee train.log || trained=$?
    echo "Log: $run_dir/train.log"
    return "$trained"
}

case "${1:-}" in
    setup)
        setup
        ;;
    gsm8k)
        run gsm8k \
            data.train_files="$REPO/data/gsm8k/train.parquet" \
            data.val_files="$REPO/data/gsm8k/test.parquet" \
            data.train_batch_size=128 \
            data.max_prompt_length=512 \
            data.max_response_length=1024 \
            actor_rollout_ref.actor.ppo_mini_batch_size=128 \
            actor_rollout_ref.ref.fsdp_config.param_offload=True \
            actor_rollout_ref.rollout.n=8
        ;;
    toy)
        # Each turn is one sample of a rebuilt prompt and one reply of at most 512 tokens, so the
        # prompt capacity is the context minus one reply. The data is loaded in the trainer's own
        # process, as for mini-interact: verl keeps its training iterator open after the last step,
        # so loader worker processes were still alive at shutdown and their kill was reported as a
        # RuntimeError at the end of a passing run (Burst job 37665).
        run toy \
            data.dataloader_num_workers=0 \
            data.train_files="$REPO/data/toy-interact/train.parquet" \
            data.val_files="$REPO/data/toy-interact/train.parquet" \
            data.train_batch_size=16 \
            data.max_prompt_length=7680 \
            data.max_response_length=512 \
            actor_rollout_ref.actor.ppo_mini_batch_size=16 \
            actor_rollout_ref.ref.fsdp_config.param_offload=True \
            actor_rollout_ref.rollout.n=4 \
            actor_rollout_ref.rollout.max_model_len=8192 \
            actor_rollout_ref.rollout.agent.default_agent_loop=mini_interact \
            actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO/training/grpo/verl_agent_loops.yaml"
        ;;
    mini-interact)
        # A config file is optional; credentials stay in the environment, never Hydra's log.
        if [[ -n "${SIMULATOR_ENV:-}" ]]; then
            set -a
            source "$SIMULATOR_ENV"
            set +a
        fi
        # The default is the dev split, which is for evaluation, so preparing training data from
        # it needs ALLOW_DEV_TRAINING=1. A real run sets TASKS_PATH to a file of training tasks.
        TASKS_PATH="${TASKS_PATH:-$REPO/data/mini-interact/mini_interact_dev.jsonl}"
        TASKS_PATH="$(realpath -m -- "$TASKS_PATH")"
        export MINI_INTERACT_DATA_ROOT="$(dirname -- "$TASKS_PATH")"
        export USER_MODEL="${USER_MODEL:-gpt-6-luna}"
        export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
        # Use one directory for all artifacts, including when RUN_DIR is not supplied.
        export RUN_DIR="${RUN_DIR:-$REPO/outputs/verl/mini-interact-$(date +%Y%m%d-%H%M%S)}"
        export RUN_DIR="$(realpath -m -- "$RUN_DIR")"
        dataset_dir="$(realpath -m -- "${DATASET_DIR:-$REPO/data/rl-mini-interact}")"
        validation_before="${VAL_BEFORE_TRAIN:-True}"
        case "${VAL_ONLY:-False}" in
            True|true|1) validation_before=True ;;
        esac
        LORA_RANK="${LORA_RANK:-32}"
        if [[ ! "$LORA_RANK" =~ ^[0-9]+$ ]]; then
            echo "LORA_RANK must be 0 or a positive whole number (got: $LORA_RANK)." >&2
            exit 2
        fi
        if [[ "$LORA_RANK" -gt 0 ]]; then
            # The frozen base needs no FP32 master copy, and the adapters and their optimizer
            # state are small enough to stay on the GPUs beside vLLM.
            model_dtype="${FSDP_MODEL_DTYPE:-bf16}"
            offload="${FSDP_OFFLOAD:-False}"
            # Adapters start at zero and change few weights, so they need a larger step than the
            # 1e-6 used for full fine-tuning, and 1e-5 is the top of verl's LoRA examples.
            ACTOR_LR="${ACTOR_LR:-1e-5}"
            # vLLM loads the base from disk once and then receives only the adapters, which the
            # actor gathers one layer at a time. Qwen3.5's vision tower sees no input here, so
            # it gets no adapters. verl scores the reference policy on the actor with the
            # adapters switched off, so no reference model is loaded, but verl 0.9.1's config
            # check still requires the reference log-probability batch settings.
            tuning=(
                actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
                actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
                actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768
                actor_rollout_ref.model.lora_rank="$LORA_RANK"
                actor_rollout_ref.model.lora_alpha="${LORA_ALPHA:-64}"
                actor_rollout_ref.model.target_modules="${LORA_TARGET_MODULES:-all-linear}"
                actor_rollout_ref.model.exclude_modules="${LORA_EXCLUDE_MODULES:-.*visual.*}"
                actor_rollout_ref.model.enable_gradient_checkpointing=True
                actor_rollout_ref.rollout.load_format=safetensors
                actor_rollout_ref.rollout.layered_summon=True
            )
            # A saved adapter can be evaluated or trained further without merging it first.
            if [[ -n "${LORA_ADAPTER_PATH:-}" ]]; then
                tuning+=(actor_rollout_ref.model.lora_adapter_path="$(realpath -m -- "$LORA_ADAPTER_PATH")")
            fi
        else
            # Full fine-tuning keeps FP32 master weights, which fit only with CPU offload, and a
            # separate frozen reference model.
            model_dtype="${FSDP_MODEL_DTYPE:-fp32}"
            offload="${FSDP_OFFLOAD:-True}"
            tuning=(
                actor_rollout_ref.ref.strategy=fsdp2
                actor_rollout_ref.ref.fsdp_config.param_offload=True
                actor_rollout_ref.ref.fsdp_config.model_dtype="$model_dtype"
                actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
                actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
                actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768
            )
        fi
        # mini_interact_template answers from each task's hidden facts and makes no API call
        AGENT_LOOP="${AGENT_LOOP:-mini_interact_benchmark}"
        if [[ -z "${DRY_RUN:-}" ]]; then
            if [[ "$AGENT_LOOP" != mini_interact_template ]]; then
                : "${OPENAI_API_KEY:?Set OPENAI_API_KEY or SIMULATOR_ENV before training}"
            fi
            "$PY" -m interactive_text2sql.rl.benchmark prepare \
                --tasks "${VAL_TASKS_PATH:-$TASKS_PATH}" --validation \
                --output "$dataset_dir/val.parquet" --limit "${VAL_LIMIT:-2}" \
                --offset "${VAL_OFFSET:--2}" --patience "${PATIENCE_BUDGET:-6}"
            "$PY" -m interactive_text2sql.rl.benchmark prepare --tasks "$TASKS_PATH" \
                --output "$dataset_dir/train.parquet" --limit "${TRAIN_LIMIT:--1}" \
                --offset "${TRAIN_OFFSET:-0}" --patience "${PATIENCE_BUDGET:-6}" \
                --exclude-parquet "$dataset_dir/val.parquet"
        fi
        run mini-interact \
            data.train_files="$dataset_dir/train.parquet" \
            data.val_files="$dataset_dir/val.parquet" \
            data.train_batch_size="${TRAIN_BATCH_SIZE:-4}" \
            data.dataloader_num_workers=0 \
            data.max_prompt_length=28672 \
            data.max_response_length=4096 \
            '+data.apply_chat_template_kwargs.enable_thinking=False' \
            actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE:-4}}" \
            actor_rollout_ref.actor.use_dynamic_bsz=False \
            actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
            actor_rollout_ref.actor.strategy=fsdp2 \
            actor_rollout_ref.model.use_fused_kernels=False \
            actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
            actor_rollout_ref.actor.fsdp_config.param_offload="$offload" \
            actor_rollout_ref.actor.fsdp_config.optimizer_offload="$offload" \
            actor_rollout_ref.actor.fsdp_config.offload_policy="$offload" \
            actor_rollout_ref.actor.fsdp_config.model_dtype="$model_dtype" \
            "${tuning[@]}" \
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
            actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
            actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
            actor_rollout_ref.rollout.n="${ROLLOUT_N:-2}" \
            actor_rollout_ref.rollout.max_num_seqs=8 \
            '+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0,video:0}' \
            actor_rollout_ref.rollout.max_model_len=32768 \
            actor_rollout_ref.rollout.agent.default_agent_loop="$AGENT_LOOP" \
            algorithm.norm_adv_by_std_in_grpo="${NORM_ADV_BY_STD:-True}" \
            actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO/training/grpo/verl_agent_loops.yaml" \
            trainer.val_before_train="$validation_before" \
            trainer.val_only="${VAL_ONLY:-False}" \
            trainer.test_freq="${TEST_FREQ:-1}" \
            actor_rollout_ref.rollout.val_kwargs.n="${VAL_ROLLOUT_N:-1}" \
            actor_rollout_ref.rollout.val_kwargs.do_sample="${VAL_DO_SAMPLE:-False}" \
            actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-0}" \
            trainer.save_freq=1 \
            trainer.max_actor_ckpt_to_keep=2 \
            trainer.rollout_data_dir="$RUN_DIR/rollouts" \
            trainer.validation_data_dir="$RUN_DIR/validation"
        ;;
    sft)
        # The examples come from interactive_text2sql.sft_data, one agent turn per line, and the
        # validation file holds held-out training tasks, so its loss measures generalization.
        SFT_TRAIN="$(realpath -m -- "${SFT_TRAIN:-$REPO/data/sft/train.jsonl}")"
        SFT_VAL="$(realpath -m -- "${SFT_VAL:-$REPO/data/sft/val.jsonl}")"
        RUN_DIR="$(realpath -m -- "${RUN_DIR:-$REPO/outputs/verl/sft-$(date +%Y%m%d-%H%M%S)}")"
        dataset_dir="$(realpath -m -- "${DATASET_DIR:-$REPO/data/sft-parquet}")"
        LORA_RANK="${LORA_RANK:-32}"
        if [[ ! "$LORA_RANK" =~ ^[1-9][0-9]*$ ]]; then
            echo "LORA_RANK must be a positive whole number for sft (got: $LORA_RANK)." >&2
            exit 2
        fi
        # The evaluation context is 32,768 tokens, so no prompt the agent answers is longer, and
        # each micro-batch must hold at least the longest example.
        max_length="${SFT_MAX_LENGTH:-32768}"
        batch="${SFT_BATCH_SIZE:-32}"
        selection=()
        if [[ -n "${SFT_SMOKE:-}" ]]; then
            # Two steps on the longest examples measure the run's peak memory and step time. A
            # batch of 8 leaves each GPU a full validation batch even with a few validation examples.
            selection=(--limit "${SFT_SMOKE_EXAMPLES:-16}" --longest --val-limit 16)
            batch="${SFT_BATCH_SIZE:-8}"
            TOTAL_STEPS="${TOTAL_STEPS:-2}"
        fi
        extra=()
        # A checkpoint is about 18 GB, the BF16 base and adapters with the adapters' optimizer
        # state, and all are kept unless SFT_KEEP_CHECKPOINTS limits them.
        if [[ -n "${SFT_KEEP_CHECKPOINTS:-}" ]]; then
            extra+=(trainer.max_ckpt_to_keep="$SFT_KEEP_CHECKPOINTS")
        fi
        if [[ -n "${TOTAL_STEPS:-}" ]]; then
            extra+=(trainer.total_training_steps="$TOTAL_STEPS")
        fi
        # Training can continue from a saved adapter, whose own rank and alpha then apply.
        if [[ -n "${LORA_ADAPTER_PATH:-}" ]]; then
            extra+=(model.lora_adapter_path="$(realpath -m -- "$LORA_ADAPTER_PATH")")
        fi
        if [[ -z "${DRY_RUN:-}" ]]; then
            test -x "$PY" || { echo "No verl environment at $VERL_ROOT. Run: bash training/grpo/verl.sbatch setup" >&2; exit 1; }
            "$PY" -m interactive_text2sql.rl.sft prepare --train "$SFT_TRAIN" --val "$SFT_VAL" \
                --output-dir "$dataset_dir" --tokenizer "$MODEL_PATH" --max-length "$max_length" \
                "${selection[@]}"
        fi
        # Each GPU packs whole examples into micro-batches of at most SFT_MAX_TOKENS_PER_GPU
        # tokens and accumulates gradients until the batch of SFT_BATCH_SIZE examples is done.
        # The loss covers the assistant replies only, averaged over their tokens in the batch.
        # Validation runs every 10 steps, so a run of a few dozen steps shows when validation loss
        # stops improving. Checkpoints come every 100 steps and at the end, so a job that reaches
        # its time limit loses at most 100 steps, and resubmitting the same RUN_DIR continues.
        # Thinking is off as in serving: verl 0.9.1's enable_thinking_default is the string
        # "none", which counts as true, so it is set to False beside the template setting.
        # Fused kernels compute log-probabilities without holding the full vocabulary's logits.
        run_sft "$RUN_DIR" \
            data.train_files="$dataset_dir/train.parquet" \
            data.val_files="$dataset_dir/val.parquet" \
            data.messages_key=messages \
            data.pad_mode=no_padding \
            data.truncation=error \
            data.max_length="$max_length" \
            data.train_batch_size="$batch" \
            data.use_dynamic_bsz=True \
            data.max_token_len_per_gpu="${SFT_MAX_TOKENS_PER_GPU:-$max_length}" \
            data.micro_batch_size_per_gpu=1 \
            '+data.apply_chat_template_kwargs.enable_thinking=False' \
            data.enable_thinking_default=False \
            data.ignore_input_ids_mismatch=False \
            model.path="$MODEL_PATH" \
            model.use_remove_padding=True \
            model.enable_gradient_checkpointing=True \
            model.use_fused_kernels="${SFT_FUSED_KERNELS:-True}" \
            model.lora_rank="$LORA_RANK" \
            model.lora_alpha="${LORA_ALPHA:-64}" \
            model.target_modules="${LORA_TARGET_MODULES:-all-linear}" \
            model.exclude_modules="${LORA_EXCLUDE_MODULES:-.*visual.*}" \
            engine.strategy=fsdp2 \
            engine.model_dtype=bf16 \
            engine.param_offload=False \
            engine.optimizer_offload=False \
            engine.use_torch_compile=False \
            engine.ulysses_sequence_parallel_size="${SP_SIZE:-1}" \
            optim.lr="${SFT_LR:-1e-4}" \
            optim.lr_scheduler_type=cosine \
            optim.lr_warmup_steps_ratio=0.03 \
            optim.min_lr_ratio=0.1 \
            trainer.logger=[console] \
            trainer.project_name=text2sql_verl \
            trainer.experiment_name=sft \
            trainer.default_local_dir="$RUN_DIR/checkpoints" \
            trainer.total_epochs="${SFT_EPOCHS:-2}" \
            trainer.save_freq="${SFT_SAVE_FREQ:-100}" \
            trainer.test_freq="${SFT_TEST_FREQ:-10}" \
            trainer.resume_mode=auto \
            trainer.nnodes=1 \
            trainer.n_gpus_per_node="$GPUS" \
            "${extra[@]}"
        ;;
    *)
        echo "Usage: bash training/grpo/verl.sbatch setup|gsm8k|toy|mini-interact|sft" >&2
        exit 2
        ;;
esac
