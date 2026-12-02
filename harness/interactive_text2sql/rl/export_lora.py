"""Merge a trained LoRA adapter into its base model and write a full model folder.

Training saves adapters, while vLLM and a GGUF conversion load one complete model. Run this in
verl's environment, which has torch, PEFT and transformers:

    verl/.venv/bin/python -m interactive_text2sql.rl.export_lora \
        --base models/Qwen3.5-9B --adapter RUN_DIR/merged/lora_adapter --output RUN_DIR/model
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
DTYPES = ("bf16", "fp16", "fp32")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line and return the base, adapter, output and dtype settings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, required=True, help="base model folder")
    parser.add_argument(
        "--adapter",
        type=Path,
        required=True,
        help="adapter folder, the lora_adapter directory that verl.model_merger writes",
    )
    parser.add_argument("--output", type=Path, required=True, help="folder for the merged model")
    parser.add_argument(
        "--dtype", choices=DTYPES, default="bf16", help="dtype of the saved weights (default bf16)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the files in a non-empty output folder"
    )
    return parser.parse_args(argv)


def check_paths(base: Path, adapter: Path, output: Path, overwrite: bool = False) -> None:
    """Raise ValueError when the base, adapter or output folder cannot be used for a merge."""
    if not (base / "config.json").is_file():
        raise ValueError(f"No base model at {base}: config.json is missing.")
    missing = [name for name in ADAPTER_FILES if not (adapter / name).is_file()]
    if missing:
        raise ValueError(
            f"No adapter at {adapter}: {' and '.join(missing)} missing. Pass the lora_adapter "
            "folder that verl.model_merger writes, not the checkpoint's actor folder."
        )
    # Writing into the base or adapter folder would replace the weights being read.
    resolved = output.resolve()
    if resolved in (base.resolve(), adapter.resolve()):
        raise ValueError(f"The output folder {output} is the base or adapter folder.")
    if output.exists() and not output.is_dir():
        raise ValueError(f"The output path {output} is a file.")
    if output.is_dir() and any(output.iterdir()) and not overwrite:
        raise ValueError(f"The output folder {output} is not empty. Pass --overwrite to replace.")


def merge(base: Path, adapter: Path, output: Path, dtype: str = "bf16") -> float:
    """Write the base model with the adapter merged in and return the size of the saved update.

    The merge runs in FP32. The return value is the change in the saved weights divided by the
    adapter's update, so 1 is a faithful export and a value far from 1 means rounding to the
    saved dtype distorted a small update.
    """
    import torch
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    save_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]

    # verl trains vision-language models such as Qwen3.5 through this class, and the adapter's
    # weight names only match a base loaded the same way.
    config = AutoConfig.from_pretrained(base)
    if type(config) in AutoModelForImageTextToText._model_mapping.keys():
        model_class = AutoModelForImageTextToText
    else:
        model_class = AutoModelForCausalLM
    model = model_class.from_pretrained(base, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter)

    # PEFT skips adapter weights whose names it cannot place, which would export the base alone.
    with safe_open(str(adapter / "adapter_model.safetensors"), framework="pt") as saved:
        saved_names = list(saved.keys())
    loaded_names = set(model.state_dict())
    unplaced = [
        name
        for name in saved_names
        if name.removesuffix(".weight") + ".default.weight" not in loaded_names
    ]
    if unplaced:
        raise ValueError(
            f"{len(unplaced)} of {len(saved_names)} adapter weights do not fit {base}, "
            f"starting with {unplaced[0]}. The adapter was trained on another base."
        )

    # An update smaller than the spacing of BF16 values is rounded away or up when saved.
    update_norm, saved_norm = 0.0, 0.0
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, LoraLayer) and "default" in layer.lora_A:
                weight = layer.get_base_layer().weight
                update = layer.get_delta_weight("default").to(weight.dtype)
                before = weight.to(save_dtype).float()
                after = (weight + update).to(save_dtype).float()
                update_norm += update.float().pow(2).sum().item()
                saved_norm += (after - before).pow(2).sum().item()
    saved = (saved_norm / update_norm) ** 0.5 if update_norm else 0.0

    model = model.merge_and_unload()
    model.to(save_dtype)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)

    # The tokenizer, chat template and processor settings are the base model's own. The base's
    # shard index describes its own weight files, so copying it would point at shards that the
    # merged save does not have.
    for path in base.iterdir():
        target = output / path.name
        weight_index = path.name.endswith((".safetensors.index.json", ".bin.index.json"))
        if (
            path.is_file()
            and path.suffix not in WEIGHT_SUFFIXES
            and not weight_index
            and not target.exists()
        ):
            shutil.copy2(path, target)
    return saved


def main(argv: list[str] | None = None) -> int:
    """Merge the adapter named on the command line and return the process exit code."""
    args = parse_args(argv)
    try:
        check_paths(args.base, args.adapter, args.output, args.overwrite)
        saved = merge(args.base, args.adapter, args.output, args.dtype)
    except ValueError as error:
        print(f"export_lora: {error}", file=sys.stderr)
        return 2
    print(f"Merged model written to {args.output} in {args.dtype}.")
    print(f"Saved update relative to the adapter's update (1 is exact): {saved:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
