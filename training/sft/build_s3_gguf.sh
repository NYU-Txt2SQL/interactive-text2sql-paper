#!/usr/bin/env bash
# Turn a trained S3 LoRA adapter into a BF16 GGUF that llama-server can serve like the base 9B.
# Usage: training/sft/build_s3_gguf.sh ADAPTER_DIR NAME   (writes ~/llm/models/s3-NAME/S3-NAME-BF16.gguf)
#        GGUF_PREFIX=s4 training/sft/build_s3_gguf.sh ADAPTER_DIR NAME   (writes ~/llm/models/s4-NAME/S4-NAME-BF16.gguf)
#        training/sft/build_s3_gguf.sh --base             (converts the base weights alone, as a check)
# --no-mtp leaves out the multi-token-prediction head, matching the 32-block GGUF that S2 serves.
# Both steps run in throwaway CPU-only uv environments, so the ROCm PyTorch stack is not touched.
set -euo pipefail
R="${REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
BASE="${BASE_MODEL:-$HOME/llm/models/qwen3.5-9b-hf}"
CPU_TORCH=(--index pytorch=https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
LLAMA="${LLAMA_CPP:-$HOME/llm/llama.cpp}"

convert() {
  local src=$1 out=$2
  mkdir -p "$(dirname "$out")"
  ~/.local/bin/uv run --no-project --python 3.12 "${CPU_TORCH[@]}" \
    --with-requirements "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt" \
    python "$LLAMA/convert_hf_to_gguf.py" "$src" --outtype bf16 --no-mtp --outfile "$out"
  sha256sum "$out" > "$out.sha256"
}

if [ "${1:-}" = "--base" ]; then
  convert "$BASE" ~/llm/models/s3-basecheck/Base-check-BF16.gguf
  exit 0
fi
ADAPTER=$1
NAME=$2
PREFIX="${GGUF_PREFIX:-s3}"
MERGED=~/llm/models/$PREFIX-$NAME-hf
OUTGGUF=~/llm/models/$PREFIX-$NAME/${PREFIX^^}-$NAME-BF16.gguf
# The merge holds the 9B in FP32, about 36 GB of RAM. SKIP_MERGE=1 converts an existing merge.
[ "${SKIP_MERGE:-0}" = 1 ] || PYTHONPATH=$R/src ~/.local/bin/uv run --no-project --python 3.12 "${CPU_TORCH[@]}" \
  --with torch --with "transformers==5.23.0" --with "peft==0.21.3" --with accelerate --with safetensors --with pillow \
  python -m interactive_text2sql.rl.export_lora --base "$BASE" --adapter "$ADAPTER" --output "$MERGED" --overwrite
convert "$MERGED" "$OUTGGUF"
echo "built $OUTGGUF; the merged folder $MERGED can be deleted once the GGUF is checked"
