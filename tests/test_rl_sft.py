"""Check the S3 example conversion for verl's SFT trainer and the launcher's sft mode."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from interactive_text2sql.rl import sft

ROOT = Path(__file__).resolve().parents[1]


def example(
    task_id="bird_train_1", turn=1, prompt="Question and schema", reply="<action>x</action>"
):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reply},
        ],
        "task_id": task_id,
        "turn": turn,
        "patience": 6,
        "hidden": True,
        "run_dir": "outputs/teacher_data/p6",
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


class CountingTokenizer:
    """Stand in for a tokenizer, counting one token per character and recording template options."""

    def __init__(self, as_mapping=False):
        self.calls = []
        self.as_mapping = as_mapping

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        ids = list(range(sum(len(message["content"]) for message in messages)))
        return {"input_ids": ids} if self.as_mapping else ids


def test_examples_must_be_conversations_that_end_with_a_reply(tmp_path):
    good = example()
    assert sft.read_examples(write_jsonl(tmp_path / "ok.jsonl", [good])) == [good]

    no_column = {key: value for key, value in good.items() if key != "turn"}
    reversed_roles = {**good, "messages": good["messages"][::-1]}
    empty_reply = example(reply="  ")
    user_only = {**good, "messages": good["messages"][:1]}
    for name, row, message in (
        ("column", no_column, "lacks turn"),
        ("roles", reversed_roles, "expected 'user'"),
        ("empty", empty_reply, "does not end with an assistant reply"),
        ("short", user_only, "at least a user and an assistant"),
    ):
        with pytest.raises(ValueError, match=message):
            sft.read_examples(write_jsonl(tmp_path / f"{name}.jsonl", [row]))


@pytest.mark.parametrize("tag", ["<think>", "</think>"])
def test_reserved_thinking_tags_in_teacher_replies(tmp_path, tag):
    row = example(reply=f"<thought>Check schema.{tag}\n<action>get_schema()</action>")
    with pytest.raises(ValueError, match=f"task bird_train_1 turn 1 .*reserved thinking tag {tag}"):
        sft.read_examples(write_jsonl(tmp_path / "bad.jsonl", [row]))

    row = example(
        prompt=tag, reply="<thought>Check schema.</thought>\n<action>get_schema()</action>"
    )
    assert sft.read_examples(write_jsonl(tmp_path / "ok.jsonl", [row])) == [row]


def test_a_task_is_either_in_training_or_in_validation():
    with pytest.raises(ValueError, match="both the training and the validation file"):
        sft.check_split([example("bird_train_1")], [example("bird_train_1", turn=2)])
    sft.check_split([example("bird_train_1")], [example("bird_train_2")])


@pytest.mark.parametrize("task_id", ["bird_dev_17", "alien_3"])
def test_evaluation_tasks_are_refused_unless_a_smoke_run_allows_them(task_id, monkeypatch):
    monkeypatch.delenv("ALLOW_DEV_TRAINING", raising=False)
    with pytest.raises(PermissionError, match="evaluation task"):
        sft.check_split([example(task_id)], [example("bird_train_2")])
    monkeypatch.setenv("ALLOW_DEV_TRAINING", "1")
    sft.check_split([example(task_id)], [example("bird_train_2")])


def test_examples_are_measured_with_thinking_off():
    tokenizer = CountingTokenizer(as_mapping=True)
    rows = [example(prompt="abc", reply="de"), example(prompt="a", reply="b")]
    assert sft.token_counts(rows, tokenizer) == [5, 2]
    assert all(call["enable_thinking"] is False for call in tokenizer.calls)
    assert all(call["add_generation_prompt"] is False for call in tokenizer.calls)


def test_examples_longer_than_the_context_are_dropped_whole():
    rows = [example(turn=n) for n in range(3)]
    kept, counts = sft.drop_long(rows, [100, 40000, 32768], 32768)
    assert [row["turn"] for row in kept] == [0, 2]
    assert counts == [100, 32768]


def test_a_smoke_selection_takes_the_longest_examples():
    rows = [example(turn=n, prompt="x" * size) for n, size in enumerate([5, 50, 20])]
    chosen, counts = sft.select(rows, [7, 3, 9], 2, longest=True)
    assert [row["turn"] for row in chosen] == [2, 0]
    assert counts == [9, 7]
    chosen, counts = sft.select(rows, None, 2, longest=True)
    assert [row["turn"] for row in chosen] == [1, 2] and counts is None
    chosen, _ = sft.select(rows, None, -1, longest=False)
    assert chosen == rows


def test_prepare_writes_both_files_after_dropping_long_examples(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ALLOW_DEV_TRAINING", raising=False)
    # The project environment has no parquet engine or transformers, so both are stood in for
    pandas = pytest.importorskip("pandas")
    written = {}
    monkeypatch.setattr(
        pandas.DataFrame, "to_parquet", lambda frame, path: written.update({Path(path).name: frame})
    )
    tokenizer = CountingTokenizer()
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda path: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    train = write_jsonl(
        tmp_path / "train.jsonl",
        [example("bird_train_1", 1), example("bird_train_1", 2, prompt="p" * 60)],
    )
    val = write_jsonl(tmp_path / "val.jsonl", [example("bird_train_9")])

    sft.main(
        ["prepare", "--train", str(train), "--val", str(val), "--output-dir", str(tmp_path / "out")]
        + ["--tokenizer", "model", "--max-length", "50"]
    )

    frame = written["train.parquet"]
    assert list(frame.columns) == ["messages", *sft.COLUMNS]
    assert list(frame.turn) == [1]
    assert frame.messages[0][1] == {"role": "assistant", "content": "<action>x</action>"}
    assert list(written["val.parquet"].task_id) == ["bird_train_9"]
    printed = capsys.readouterr().out
    assert "train: dropped 1 examples over 50 tokens" in printed
    assert "1 examples from 1 tasks, tokens per example mean 37" in printed


def sft_dry_run(tmp_path, **settings):
    """Return the training command the launcher prints for sft with these settings."""
    env = {
        **os.environ,
        "REPO": str(ROOT),
        "HPC_STORAGE": "home",
        "DRY_RUN": "1",
        "MODEL_PATH": str(tmp_path / "Qwen3.5-9B"),
        "RUN_DIR": str(tmp_path / "run"),
        "DATASET_DIR": str(tmp_path / "parquet"),
    }
    for name in [key for key in env if key.startswith(("SFT_", "LORA_"))] + [
        "GPUS",
        "SP_SIZE",
        "TOTAL_STEPS",
    ]:
        env.pop(name, None)
    env.update(settings)
    result = subprocess.run(
        ["bash", str(ROOT / "training/grpo/verl.sbatch"), "sft"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_sft_dry_run_runs_verls_trainer_with_lora_and_thinking_off(tmp_path):
    args = sft_dry_run(tmp_path)
    start = args.index("-m")
    assert args[start : start + 5] == [
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=2",
    ]
    assert args[start + 5 : start + 7] == ["-m", "verl.trainer.sft_trainer"]
    for setting in (
        f"data.train_files={tmp_path / 'parquet' / 'train.parquet'}",
        f"data.val_files={tmp_path / 'parquet' / 'val.parquet'}",
        "data.messages_key=messages",
        "data.pad_mode=no_padding",
        "data.truncation=error",
        "data.max_length=32768",
        "data.max_token_len_per_gpu=32768",
        "data.use_dynamic_bsz=True",
        "data.train_batch_size=32",
        "+data.apply_chat_template_kwargs.enable_thinking=False",
        "data.enable_thinking_default=False",
        f"model.path={tmp_path / 'Qwen3.5-9B'}",
        "model.use_remove_padding=True",
        "model.enable_gradient_checkpointing=True",
        "model.use_fused_kernels=True",
        "model.lora_rank=32",
        "model.lora_alpha=64",
        "model.target_modules=all-linear",
        "model.exclude_modules=.*visual.*",
        "engine.strategy=fsdp2",
        "engine.model_dtype=bf16",
        "engine.param_offload=False",
        "engine.optimizer_offload=False",
        "optim.lr=1e-4",
        "optim.lr_scheduler_type=cosine",
        "trainer.logger=[console]",
        f"trainer.default_local_dir={tmp_path / 'run' / 'checkpoints'}",
        "trainer.total_epochs=2",
        "trainer.save_freq=100",
        "trainer.test_freq=10",
        "trainer.resume_mode=auto",
    ):
        assert setting in args
    keys = [arg.split("=")[0] for arg in args]
    assert "trainer.total_training_steps" not in keys
    assert "model.lora_adapter_path" not in keys
    assert "trainer.max_ckpt_to_keep" not in keys


def test_sft_smoke_takes_two_steps_of_eight_examples(tmp_path):
    args = sft_dry_run(tmp_path, SFT_SMOKE="1")
    assert "trainer.total_training_steps=2" in args
    assert "data.train_batch_size=8" in args


def test_sft_settings_follow_the_environment(tmp_path):
    adapter = tmp_path / "lora_adapter"
    args = sft_dry_run(
        tmp_path,
        SFT_LR="2e-4",
        SFT_EPOCHS="3",
        SFT_BATCH_SIZE="64",
        SFT_MAX_LENGTH="16384",
        SFT_KEEP_CHECKPOINTS="3",
        SFT_FUSED_KERNELS="False",
        SP_SIZE="2",
        LORA_RANK="16",
        LORA_ADAPTER_PATH=str(adapter),
        GPUS="1",
    )
    for setting in (
        "optim.lr=2e-4",
        "trainer.total_epochs=3",
        "data.train_batch_size=64",
        "data.max_length=16384",
        "data.max_token_len_per_gpu=16384",
        "trainer.max_ckpt_to_keep=3",
        "model.use_fused_kernels=False",
        "engine.ulysses_sequence_parallel_size=2",
        "model.lora_rank=16",
        f"model.lora_adapter_path={adapter}",
        "--nproc_per_node=1",
        "trainer.n_gpus_per_node=1",
    ):
        assert setting in args


def test_sft_trains_adapters_only(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        sft_dry_run(tmp_path, LORA_RANK="0")
    assert error.value.returncode == 2
    assert "LORA_RANK" in error.value.stderr


def test_sft_prepares_data_with_the_models_tokenizer_before_training(tmp_path):
    """Run the sft launcher with a stand-in Python that records each call."""
    calls = tmp_path / "calls.txt"
    stubs = tmp_path / "stubs"
    python = tmp_path / "verl" / ".venv" / "bin" / "python"
    for stub in (python, stubs / "nvidia-smi"):
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{calls}"\n')
        stub.chmod(0o755)
    model = tmp_path / "Qwen3.5-9B"
    model.mkdir()
    (model / "config.json").write_text("{}")
    env = {key: value for key, value in os.environ.items() if key not in ("DRY_RUN", "TOTAL_STEPS")}
    env.update(
        {
            "PATH": f"{stubs}:{env['PATH']}",
            "REPO": str(ROOT),
            "VERL_ROOT": str(tmp_path / "verl"),
            "HPC_STORAGE": "home",
            "MODEL_PATH": str(model),
            "SFT_TRAIN": str(tmp_path / "train.jsonl"),
            "SFT_VAL": str(tmp_path / "val.jsonl"),
            "DATASET_DIR": str(tmp_path / "parquet"),
            "RUN_DIR": str(tmp_path / "run"),
            "SFT_SMOKE": "1",
        }
    )

    subprocess.run(
        ["bash", str(ROOT / "training/grpo/verl.sbatch"), "sft"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    lines = [line.split() for line in calls.read_text().splitlines()]
    python_calls = [line for line in lines if line[:1] == ["-m"]]
    prepare, train = python_calls
    assert prepare[:4] == ["-m", "interactive_text2sql.rl.sft", "prepare", "--train"]
    assert prepare[prepare.index("--tokenizer") + 1] == str(model)
    assert prepare[prepare.index("--output-dir") + 1] == str(tmp_path / "parquet")
    assert prepare[prepare.index("--limit") + 1] == "16" and "--longest" in prepare
    assert train[:2] == ["-m", "torch.distributed.run"]
    assert (tmp_path / "run" / "train.log").exists()
