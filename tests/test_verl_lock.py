"""Exercise the wheel URL repair and setup order without installing CUDA packages."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPAIR = ROOT / "training/grpo/fix_verl_lock.py"
BASE = "https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3"


@pytest.fixture
def lock(tmp_path):
    path = tmp_path / "uv.lock"
    path.write_text(
        'version = 1\n[[package]]\nname = "flash-attn"\nversion = "2.8.3"\nwheels = [\n'
        f'    {{ url = "{BASE}/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl" }},\n'
        f'    {{ url = "{BASE}/flash_attn-2.8.3-cp312-cp312-linux_aarch64.whl" }},\n'
        ']\n[[package]]\nname = "torch"\nversion = "2.11.0+cu130"\n'
    )
    return path


def repair(path):
    return subprocess.run([sys.executable, str(REPAIR), str(path)], capture_output=True, text=True)


def test_repairs_both_architectures_and_keeps_versions(lock):
    assert repair(lock).returncode == 0
    output = lock.read_text()

    assert f"{BASE}/" not in output
    for arch, digest in (
        ("x86_64", "578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c"),
        ("aarch64", "abbcd54e98fa23f847deb07e9f5195d33a15454219cb8a029033f6b556377f72"),
    ):
        assert (
            f'{{ url = "{BASE}-py3.12-torch2.11.0/'
            f'flash_attn-2.8.3-cp312-cp312-linux_{arch}.whl", hash = "sha256:{digest}" }}'
        ) in output
    assert output.startswith('version = 1\n[[package]]\nname = "flash-attn"\nversion = "2.8.3"')
    assert output.endswith('[[package]]\nname = "torch"\nversion = "2.11.0+cu130"\n')


def test_repair_is_idempotent(lock):
    assert repair(lock).returncode == 0
    original = lock.read_bytes()

    result = repair(lock)

    assert result.returncode == 0
    assert "0 wheel URL(s) updated" in result.stdout
    assert lock.read_bytes() == original


def test_other_locks_are_unchanged(lock):
    original = 'version = 1\n[[package]]\nname = "torch"\nversion = "2.11.0+cu130"\n'
    lock.write_text(original)

    assert repair(lock).returncode == 0
    assert lock.read_text() == original


def test_unrecognized_old_entry_fails_without_partial_write(lock):
    original = lock.read_text().replace("linux_aarch64.whl", "linux_unknown.whl")
    lock.write_text(original)

    result = repair(lock)

    assert result.returncode != 0
    assert "uv.lock was left unchanged" in result.stderr
    assert lock.read_text() == original


def test_setup_repairs_lock_before_dependency_download(lock, tmp_path):
    (tmp_path / ".git").mkdir()
    binaries = tmp_path / "bin"
    binaries.mkdir()
    nvidia = binaries / "nvidia-smi"
    nvidia.write_text('#!/bin/sh\nprintf "580.00\\n"\n')
    nvidia.chmod(0o755)
    uv = binaries / "uv"
    uv.write_text(
        "#!/bin/bash\n"
        'if [[ "$2" == "--no-project" ]]; then\n'
        f'    exec {shlex.quote(sys.executable)} "${{@:6}}"\n'
        "fi\n"
        'cat "$VERL_ROOT/uv.lock"\n'
        "exit 73\n"
    )
    uv.chmod(0o755)
    env = os.environ.copy()
    env.update(REPO=str(ROOT), VERL_ROOT=str(tmp_path), PATH=f"{binaries}:{env['PATH']}")
    env.pop("HPC_STORAGE", None)

    result = subprocess.run(
        ["bash", "training/grpo/verl.sbatch", "setup"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    # The fake uv stops before installing anything and shows the lock it would consume.
    assert result.returncode == 73, result.stderr
    assert "2 wheel URL(s) updated" in result.stdout
    assert f"{BASE}/" not in result.stdout
    assert f"{BASE}-py3.12-torch2.11.0/" in result.stdout
