"""Repair verl v0.9.1's retired FlashAttention wheel URLs without resolving dependencies."""

import sys
from pathlib import Path

RELEASES = "https://github.com/verl-project/verl-wheelhouse/releases/download"
OLD_TAG = "flash-attention-v2.8.3"
NEW_TAG = "flash-attention-v2.8.3-py3.12-torch2.11.0"
# Digests published on the restored upstream release (Python 3.12, Torch 2.11, CUDA 13).
DIGESTS = {
    "x86_64": "578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c",
    "aarch64": "abbcd54e98fa23f847deb07e9f5195d33a15454219cb8a029033f6b556377f72",
}


def repair_lock(path: Path) -> int:
    original = path.read_text()
    updated = original
    replacements = 0
    for arch, digest in DIGESTS.items():
        wheel = f"flash_attn-2.8.3-cp312-cp312-linux_{arch}.whl"
        old = f'{{ url = "{RELEASES}/{OLD_TAG}/{wheel}" }}'
        new = f'{{ url = "{RELEASES}/{NEW_TAG}/{wheel}", hash = "sha256:{digest}" }}'
        replacements += updated.count(old)
        updated = updated.replace(old, new)
    if f"{RELEASES}/{OLD_TAG}/" in updated:
        raise ValueError("Unrecognized old FlashAttention wheel entry; uv.lock was left unchanged.")
    if updated != original:
        path.write_text(updated)
    return replacements


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python training/grpo/fix_verl_lock.py /path/to/verl/uv.lock")
    changed = repair_lock(Path(sys.argv[1]))
    print(f"FlashAttention lock repair: {changed} wheel URL(s) updated.")
