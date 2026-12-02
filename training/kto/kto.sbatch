#!/bin/bash
#SBATCH --job-name=kto
#SBATCH --partition=c24m170-a100-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/scratch/%u/kto-%j.out
#SBATCH --open-mode=append
# Submit from Burst with local model weights and prepared data/kto/{train,val}.jsonl.
#   sbatch --export=NIL --account=ACCOUNT training/kto/kto.sbatch "$PWD"
#   sbatch --export=NIL --account=ACCOUNT --partition=c12m85-a100-1 --gres=gpu:1 training/kto/kto.sbatch "$PWD"
#   bash training/kto/kto.sbatch "$PWD" setup      # prepare packages on a connected Linux node
#   bash training/kto/kto.sbatch "$PWD" --print-python  # locate this recipe's environment
#   bash training/kto/kto.sbatch "$PWD" --dry-run --max-steps 2
# Extra arguments go to train_kto.py. Relative paths resolve from the checkout.
set -euo pipefail
umask 077

repo=$(cd -- "${1:?Pass the compute-visible project checkout path}" && pwd -P)
shift
cd "$repo"

# With Slurm's NIL export the account's login PATH is unavailable.
job_user=${USER:-$(id -un)}
job_home=${HOME:-$(getent passwd "$job_user" | cut -d: -f6)}
export PATH="$job_home/.local/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
case "${HPC_STORAGE:-scratch}" in
    scratch|home) storage="/${HPC_STORAGE:-scratch}/$job_user" ;;
    *) echo "HPC_STORAGE must be scratch or home" >&2; exit 2 ;;
esac

# The CUDA stack matches the S3.1 SFT job. Give each recipe its own
# environment so an update cannot change packages under another running job.
packages=(torch==2.14.1+cu130 transformers==5.23.0 peft==0.21.3
          flash-linear-attention==0.5.2 accelerate==1.16.0 matplotlib==3.11.2)
recipe=$(printf '%s\n' '3.13' "${packages[@]}" | cksum | cut -d' ' -f1)
env_dir="$storage/kto-envs/py313-$recipe"
python=${KTO_PYTHON:-$env_dir/bin/python}
if [[ ${1:-} == --print-python ]]; then
    printf '%s\n' "$python"
    exit 0
fi
mode=train
case "${1:-}" in
    setup|--dry-run) mode=$1; shift ;;
esac

default_model="$repo/models/Qwen3.5-9B"
[[ -f "$default_model/config.json" ]] || default_model="$storage/models/Qwen3.5-9B"
checkout_model="$storage/interactive-text2sql/models/Qwen3.5-9B"
if [[ ! -f "$default_model/config.json" && -f "$checkout_model/config.json" ]]; then
    default_model="$checkout_model"
fi
run_id="${SLURM_JOB_ID:-local-$$}-$(date -u +%Y%m%dT%H%M%SZ)"
trainer=("$repo/training/kto/train_kto.py")
add_default() {
    local flag=$1 value=$2 arg
    shift 2
    for arg in "$@"; do
        [[ "$arg" == "$flag" || "$arg" == "$flag="* ]] && return 0
    done
    trainer+=("$flag" "$value")
}
add_default --model "${MODEL_PATH:-$default_model}" "$@"
add_default --train "${KTO_TRAIN:-$repo/data/kto/train.jsonl}" "$@"
add_default --val "${KTO_VAL:-$repo/data/kto/val.jsonl}" "$@"
add_default --out "${RUN_DIR:-$repo/outputs/kto/$run_id}" "$@"
trainer+=("$@")

launch() {
    # Slurm reports the GPUs assigned to this batch step, including --gres overrides.
    local nproc=${KTO_NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-}}
    if [[ -z "$nproc" ]]; then
        if [[ "$mode" == --dry-run ]]; then
            nproc=2  # match the batch header when previewed on a login node
            if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
                local -a devices
                IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
                nproc=${#devices[@]}
            fi
        else
            nproc=$("$python" -c 'import torch; print(max(1, torch.cuda.device_count()))')
        fi
    fi
    if [[ ! "$nproc" =~ ^[1-9][0-9]*$ ]]; then
        echo "KTO needs a positive worker count, got '$nproc'." >&2
        return 2
    fi
    local -a command=("$python")
    if (( nproc > 1 )); then
        command+=(-m torch.distributed.run --standalone --nnodes=1 --local-addr=127.0.0.1
                  --nproc-per-node="$nproc")
    fi
    command+=("${trainer[@]}")
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$mode" == train ]]; then
        exec "${command[@]}"
    fi
}

if [[ "$mode" == --dry-run || "${DRY_RUN:-0}" == 1 ]]; then
    mode=--dry-run
    launch
    exit 0
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$storage/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$storage/.local/share/uv/python}"
if [[ -z "${KTO_PYTHON:-}" && ! ( -x "$python" && -f "$env_dir/.ready" ) ]]; then
    mkdir -p -- "$(dirname -- "$env_dir")"
    (
        flock 9
        if [[ ! -x "$python" || ! -f "$env_dir/.ready" ]]; then
            command -v uv >/dev/null || { echo "Install uv or set KTO_PYTHON." >&2; exit 1; }
            if [[ ! -x "$python" ]]; then
                uv venv --python 3.13 --allow-existing "$env_dir"
            fi
            uv pip install --python "$python" --torch-backend cu130 "${packages[@]}"
            touch "$env_dir/.ready"
        fi
    ) 9>>"$env_dir.lock"
fi
command -v "$python" >/dev/null || { echo "No KTO Python at $python" >&2; exit 1; }
if [[ "$mode" == setup ]]; then
    "$python" -c 'import torch, transformers, peft, matplotlib; print("KTO environment ready")'
    exit 0
fi

export PYTHONPATH="$repo/harness:$repo/training/sft${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SLURM_TMPDIR:-/tmp}/kto-$job_user-$run_id/triton}"
launch
