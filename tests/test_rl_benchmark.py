"""Check real task preparation and the language-model user's benchmark protocol."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    is_echoed_action,
)
from interactive_text2sql.rl import benchmark, cluster, toy
from interactive_text2sql.rl.episode import Episode
from interactive_text2sql.rl.simulator import LanguageModelUser
from interactive_text2sql.template_simulator import OUT_OF_SCOPE


def fake_client(replies):
    calls = []
    replies = iter(replies)

    def create(**kwargs):
        calls.append(kwargs)
        text, finish = next(replies)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
            model="test-user",
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_user_runs_encoder_then_decoder_and_records_both_calls(tmp_path):
    toy.build(tmp_path)
    client, calls = fake_client([("<s>labeled(loyal)</s>", "stop"), ("Gold tier.", "stop")])
    user = LanguageModelUser(tmp_path, model="gpt-6-luna", client=client)
    episode = Episode.start(toy.TASK, tmp_path, user, patience=6)
    observation = episode.step(toy.reply("Ask.", "User", "ask('What does loyal mean?')"))

    assert observation.startswith("Gold tier.")
    assert len(calls) == 2
    assert "What does loyal mean?" in calls[0]["messages"][0]["content"]
    assert "labeled(loyal)" in calls[1]["messages"][0]["content"]
    settings = {"reasoning_effort": "none", "temperature": 0.0}
    assert all(call["extra_body"] == settings for call in calls)
    assert episode.ledger.simulator.calls == 2
    assert episode.ledger.simulator.input_tokens == 40
    assert episode.ledger.simulator.output_tokens == 20


def test_incomplete_simulator_reply_stops_instead_of_becoming_training_feedback(tmp_path):
    toy.build(tmp_path)
    client, calls = fake_client([("incomplete", "length")])
    user = LanguageModelUser(tmp_path, model="gpt-6-luna", client=client)
    with pytest.raises(RuntimeError, match="incomplete reply"):
        user("What does loyal mean?", toy.TASK)
    assert len(calls) == 1


def test_dataset_prompt_contains_no_answer_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    toy.build(tmp_path)
    rows = benchmark.dataset_rows([toy.TASK], tmp_path, patience=6)
    row = rows[0]
    assert row["prompt"][0]["role"] == "user"
    assert toy.TASK["amb_user_query"] in row["prompt"][0]["content"]
    assert toy.REFERENCE_SQL not in row["prompt"][0]["content"]
    assert json.loads(row["extra_info"]["task"]) == toy.TASK
    assert row["extra_info"]["data_root"] == str(tmp_path.resolve())


def test_patience_is_one_value_or_a_comma_list():
    assert benchmark.parse_patience("6") == [6]
    assert benchmark.parse_patience("0,6,14") == [0, 6, 14]
    for bad in ("", "6,", "six", "0,-6", "6.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            benchmark.parse_patience(bad)


def test_each_task_gets_the_same_patience_on_every_run_and_machine():
    # Fixed values guard against a change to the hash, which would move tasks between budgets
    picks = {
        task_id: benchmark.task_patience(task_id, [0, 6, 14])
        for task_id in ("bird_train_1", "bird_train_2", "bird_train_3", "bird_dev_74")
    }
    assert picks == {"bird_train_1": 0, "bird_train_2": 14, "bird_train_3": 6, "bird_dev_74": 0}
    assert benchmark.task_patience("bird_train_2", [6]) == 6


def test_rows_carry_each_tasks_own_patience_and_budget(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    toy.build(tmp_path)
    tasks = [{**toy.TASK, "instance_id": f"toy_shop_{n}"} for n in range(12)]

    rows = benchmark.dataset_rows(tasks, tmp_path, [0, 6, 14])

    values = [row["extra_info"]["patience"] for row in rows]
    assert values == [benchmark.task_patience(task["instance_id"], [0, 6, 14]) for task in tasks]
    assert set(values) == {0, 6, 14}
    # The toy task hides two facts, so its budget is 6 + 2 * 2 + patience
    for row, value in zip(rows, values, strict=True):
        assert f"total action budget of {10 + value:.1f} units" in row["prompt"][0]["content"]
        episode = Episode.start(
            json.loads(row["extra_info"]["task"]),
            tmp_path,
            toy.answer,
            row["extra_info"]["patience"],
        )
        assert episode.ledger.budget == 10 + value


def test_prepare_prints_the_tasks_per_patience(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # The project environment has no parquet engine, so the frame is kept instead of written
    pandas = pytest.importorskip("pandas")
    written = []
    monkeypatch.setattr(pandas.DataFrame, "to_parquet", lambda frame, path: written.append(frame))
    tasks_file = toy.build(tmp_path)
    tasks = [{**toy.TASK, "instance_id": f"toy_shop_{n}"} for n in range(12)]
    tasks_file.write_text("".join(json.dumps(task) + "\n" for task in tasks))
    output = tmp_path / "val.parquet"
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "prepare", "--tasks", str(tasks_file), "--validation"]
        + ["--output", str(output), "--patience", "0,6,14"],
    )

    benchmark.main()

    counts = Counter(benchmark.task_patience(task["instance_id"], [0, 6, 14]) for task in tasks)
    printed = capsys.readouterr().out
    assert f"Tasks per patience: 0: {counts[0]}, 6: {counts[6]}, 14: {counts[14]}" in printed
    assert Counter(info["patience"] for info in written[0].extra_info) == counts


def test_launcher_passes_mixed_patience_to_both_prepare_calls(tmp_path):
    """Run the mini-interact launcher with a stand-in Python that records each call."""
    root = Path(__file__).resolve().parents[1]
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
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("SIMULATOR_ENV", "DRY_RUN", "NNODES", "VAL_ONLY")
    }
    env.update(
        {
            "PATH": f"{stubs}:{env['PATH']}",
            "REPO": str(root),
            "VERL_ROOT": str(tmp_path / "verl"),
            "HPC_STORAGE": "home",
            "MODEL_PATH": str(model),
            "TASKS_PATH": str(tmp_path / "tasks.jsonl"),
            "DATASET_DIR": str(tmp_path / "dataset"),
            "RUN_DIR": str(tmp_path / "run"),
            "OPENAI_API_KEY": "not-a-key",
            "PATIENCE_BUDGET": "0,6,14",
        }
    )

    subprocess.run(
        ["bash", str(root / "training/grpo/verl.sbatch"), "mini-interact"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    prepares = [line.split() for line in calls.read_text().splitlines() if " prepare " in line]
    assert len(prepares) == 2
    assert "--validation" in prepares[0] and "--validation" not in prepares[1]
    for args in prepares:
        assert args[args.index("--patience") + 1] == "0,6,14"


def test_locked_tasks_are_refused_before_limiting_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_TEST_SPLIT", raising=False)
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"instance_id": "credit_1", "selected_database": "credit"}))
    with pytest.raises(PermissionError, match="test split is locked"):
        benchmark.select_tasks(path, limit=1)


def launcher_dry_run(tmp_path, **settings):
    """Return the training command the launcher prints for mini-interact with these settings."""
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "REPO": str(root),
        "HPC_STORAGE": "home",
        "DRY_RUN": "1",
        "MODEL_PATH": str(tmp_path / "Qwen3.5-9B"),
        "TASKS_PATH": str(tmp_path / "missing" / "tasks.jsonl"),
        "GPUS": "2",
        "NNODES": "2",
    }
    for name in (
        "OPENAI_API_KEY",
        "SIMULATOR_ENV",
        "FSDP_MODEL_DTYPE",
        "FSDP_OFFLOAD",
        "VAL_ONLY",
        "VAL_BEFORE_TRAIN",
        "ACTOR_LR",
        "LORA_RANK",
        "LORA_ALPHA",
        "LORA_TARGET_MODULES",
        "LORA_EXCLUDE_MODULES",
        "LORA_ADAPTER_PATH",
        "AGENT_LOOP",
        "TEST_FREQ",
        "VAL_ROLLOUT_N",
        "VAL_DO_SAMPLE",
        "VAL_TEMPERATURE",
        "PPO_MINI_BATCH_SIZE",
        "NORM_ADV_BY_STD",
        "PATIENCE_BUDGET",
    ):
        env.pop(name, None)
    env.update(settings)
    result = subprocess.run(
        ["bash", str(root / "training/grpo/verl.sbatch"), "mini-interact"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_advantages_can_skip_the_group_standard_deviation(tmp_path):
    # A group whose episodes all pass differs only by cost, and dividing by its small spread
    # would give those cost differences full-size advantages
    args = launcher_dry_run(tmp_path, NORM_ADV_BY_STD="False")
    assert "algorithm.norm_adv_by_std_in_grpo=False" in args


def test_toy_smoke_loads_data_without_worker_processes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "REPO": str(root), "HPC_STORAGE": "home", "DRY_RUN": "1"}
    result = subprocess.run(
        ["bash", str(root / "training/grpo/verl.sbatch"), "toy"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "data.dataloader_num_workers=0" in result.stdout.splitlines()


def test_launcher_defaults_keep_the_luna_user_and_greedy_single_validation(tmp_path):
    args = launcher_dry_run(tmp_path)
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=mini_interact_benchmark" in args
    assert "trainer.test_freq=1" in args
    assert "actor_rollout_ref.rollout.val_kwargs.n=1" in args
    assert "actor_rollout_ref.rollout.val_kwargs.do_sample=False" in args
    assert "actor_rollout_ref.rollout.val_kwargs.temperature=0" in args
    assert "algorithm.norm_adv_by_std_in_grpo=True" in args


def test_launcher_overrides_select_the_user_and_sampled_validation(tmp_path):
    # The GRPO pilot on Colab measured each task with eight sampled episodes before its one update
    args = launcher_dry_run(
        tmp_path,
        AGENT_LOOP="mini_interact_template",
        TEST_FREQ="-1",
        VAL_ROLLOUT_N="8",
        VAL_DO_SAMPLE="True",
        VAL_TEMPERATURE="1.0",
    )
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=mini_interact_template" in args
    assert "trainer.test_freq=-1" in args
    assert "actor_rollout_ref.rollout.val_kwargs.n=8" in args
    assert "actor_rollout_ref.rollout.val_kwargs.do_sample=True" in args
    assert "actor_rollout_ref.rollout.val_kwargs.temperature=1.0" in args


@pytest.mark.parametrize("eval_only", [False, True])
def test_9b_launcher_dry_run_needs_no_data_or_credentials(tmp_path, eval_only):
    settings = {"VAL_ONLY": "True", "VAL_BEFORE_TRAIN": "False"} if eval_only else {}
    args = launcher_dry_run(tmp_path, **settings)
    assert "algorithm.adv_estimator=grpo" in args
    assert "algorithm.use_kl_in_reward=False" in args
    assert f"actor_rollout_ref.model.path={tmp_path / 'Qwen3.5-9B'}" in args
    assert "trainer.nnodes=2" in args
    assert "trainer.n_gpus_per_node=2" in args
    assert "+data.apply_chat_template_kwargs.enable_thinking=False" in args
    assert "data.max_response_length=4096" in args
    assert "data.max_prompt_length=28672" in args
    assert "actor_rollout_ref.rollout.max_model_len=32768" in args
    assert "actor_rollout_ref.actor.strategy=fsdp2" in args
    assert "actor_rollout_ref.model.use_fused_kernels=False" in args
    assert "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True" in args
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768" in args
    assert "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1" in args
    assert "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False" in args
    assert "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1" in args
    dynamic = [arg for arg in args if arg.startswith("actor_rollout_ref.actor.use_dynamic_bsz=")]
    assert dynamic[-1].endswith("=False")
    assert f"trainer.val_only={eval_only}" in args
    assert "trainer.val_before_train=True" in args


def test_9b_launcher_trains_lora_on_a_bf16_base_without_offload(tmp_path):
    args = launcher_dry_run(tmp_path)
    assert "actor_rollout_ref.model.lora_rank=32" in args
    assert "actor_rollout_ref.model.lora_alpha=64" in args
    assert "actor_rollout_ref.model.target_modules=all-linear" in args
    assert "actor_rollout_ref.model.exclude_modules=.*visual.*" in args
    assert "actor_rollout_ref.model.enable_gradient_checkpointing=True" in args
    assert "actor_rollout_ref.rollout.load_format=safetensors" in args
    assert "actor_rollout_ref.rollout.layered_summon=True" in args
    assert "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16" in args
    assert "actor_rollout_ref.actor.fsdp_config.param_offload=False" in args
    assert "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False" in args
    assert "actor_rollout_ref.actor.fsdp_config.offload_policy=False" in args
    assert "actor_rollout_ref.actor.optim.lr=1e-5" in args
    # verl scores the reference policy on the actor, so no reference model is configured, but
    # verl 0.9.1's config check still needs the reference log-probability batch settings
    ref = [arg for arg in args if arg.startswith("actor_rollout_ref.ref.")]
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1" in ref
    assert not [arg for arg in ref if ".strategy=" in arg or ".fsdp_config." in arg]
    # vLLM receives adapters, not a merge.
    keys = [arg.split("=")[0] for arg in args]
    assert not [key for key in keys if "lora.merge" in key or "lora_adapter_path" in key]


def test_9b_launcher_lora_settings_follow_the_environment(tmp_path):
    adapter = tmp_path / "lora_adapter"
    args = launcher_dry_run(
        tmp_path,
        LORA_RANK="8",
        LORA_ALPHA="16",
        LORA_TARGET_MODULES="[q_proj,v_proj]",
        LORA_ADAPTER_PATH=str(adapter),
        FSDP_OFFLOAD="True",
        ACTOR_LR="3e-6",
    )
    assert "actor_rollout_ref.model.lora_rank=8" in args
    assert "actor_rollout_ref.model.lora_alpha=16" in args
    assert "actor_rollout_ref.model.target_modules=[q_proj,v_proj]" in args
    assert f"actor_rollout_ref.model.lora_adapter_path={adapter}" in args
    assert "actor_rollout_ref.actor.fsdp_config.param_offload=True" in args
    assert "actor_rollout_ref.actor.optim.lr=3e-6" in args


def test_9b_launcher_rank_zero_restores_full_fine_tuning(tmp_path):
    args = launcher_dry_run(tmp_path, LORA_RANK="0")
    assert "actor_rollout_ref.actor.fsdp_config.model_dtype=fp32" in args
    assert "actor_rollout_ref.ref.fsdp_config.model_dtype=fp32" in args
    assert "actor_rollout_ref.actor.fsdp_config.param_offload=True" in args
    assert "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True" in args
    assert "actor_rollout_ref.actor.fsdp_config.offload_policy=True" in args
    assert "actor_rollout_ref.ref.strategy=fsdp2" in args
    assert "actor_rollout_ref.ref.fsdp_config.param_offload=True" in args
    assert "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False" in args
    assert "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1" in args
    assert "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768" in args
    assert "actor_rollout_ref.actor.optim.lr=1e-6" in args
    lora_keys = ("model.lora", "model.target_modules", "rollout.load_format", "layered_summon")
    assert not [arg for arg in args if any(key in arg.split("=")[0] for key in lora_keys)]
    assert launcher_dry_run(tmp_path, LORA_RANK="0", FSDP_MODEL_DTYPE="bf16").count(
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16"
    )


def test_9b_launcher_refuses_a_rank_that_is_not_a_number(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        launcher_dry_run(tmp_path, LORA_RANK="high")
    assert error.value.returncode == 2
    assert "LORA_RANK" in error.value.stderr


def test_distributed_launcher_refuses_a_single_node_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node1")
    monkeypatch.setattr(subprocess, "check_output", lambda *_args, **_kwargs: "node1\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["cluster", "--nodes", "2", "--gpus", "2", "--cpus", "24", "--output", str(tmp_path)],
    )
    with pytest.raises(ValueError, match="Slurm allocated 1"):
        cluster.main()


def test_existing_allocations_resolve_to_owned_nodes(tmp_path, monkeypatch):
    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "head")

    def output(command, **_):
        if command[:3] == ["scontrol", "show", "job"]:
            host = "head" if command[-1] == "11" else "worker"
            return f"UserId=user({os.getuid()}) JobState=RUNNING NodeList={host}"
        return command[-1] + "\n"

    monkeypatch.setattr(subprocess, "check_output", output)
    started = []
    monkeypatch.setattr(cluster, "start", lambda *a, **kw: started.append((a, kw)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cluster",
            "--nodes",
            "2",
            "--gpus",
            "2",
            "--cpus",
            "24",
            "--output",
            str(tmp_path),
            "--jobs",
            "11,22",
        ],
    )
    cluster.main()
    assert started == [((["head", "worker"], 2, 24, tmp_path), {"allocations": ["11", "22"]})]


def training_file(tmp_path, tasks):
    toy.build(tmp_path)
    path = tmp_path / "training.jsonl"
    path.write_text("".join(json.dumps(task) + "\n" for task in tasks))
    return path


def test_training_data_may_not_hold_evaluation_tasks(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DEV_TRAINING", raising=False)
    train = dict(toy.TASK, instance_id="bird_train_1")
    dev = dict(toy.TASK, instance_id="alien_1", selected_database="alien")
    bird_dev = dict(toy.TASK, instance_id="bird_dev_7")
    tagged = dict(toy.TASK, instance_id="renamed_7", source={"dataset": "bird_dev", "index": 7})

    path = training_file(tmp_path, [train])
    assert [t["instance_id"] for t in benchmark.select_tasks(path, training=True)] == [
        "bird_train_1"
    ]
    for held_out in (dev, bird_dev, tagged):
        path = training_file(tmp_path, [train, held_out])
        with pytest.raises(PermissionError, match="ALLOW_DEV_TRAINING=1"):
            benchmark.select_tasks(path, training=True)


def test_validation_data_and_smoke_runs_may_use_evaluation_tasks(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DEV_TRAINING", raising=False)
    path = training_file(tmp_path, [dict(toy.TASK, instance_id="bird_dev_7")])

    assert len(benchmark.select_tasks(path)) == 1
    monkeypatch.setenv("ALLOW_DEV_TRAINING", "1")
    assert len(benchmark.select_tasks(path, training=True)) == 1


def test_only_the_selected_training_rows_are_checked(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DEV_TRAINING", raising=False)
    tasks = [dict(toy.TASK, instance_id="bird_dev_7"), dict(toy.TASK, instance_id="bird_train_1")]
    path = training_file(tmp_path, tasks)

    assert len(benchmark.select_tasks(path, offset=1, training=True)) == 1


def test_the_launcher_marks_its_validation_file_and_not_its_training_file():
    script = (Path(__file__).parents[1] / "training" / "grpo" / "verl.sbatch").read_text()
    prepare = script.split("benchmark prepare")
    assert "--validation" in prepare[1] and "val.parquet" in prepare[1]
    assert "--validation" not in prepare[2] and "train.parquet" in prepare[2]


def test_an_echoed_action_is_recognized_and_a_real_reply_is_not():
    assert is_echoed_action('<s>labeled("risky routes")</s>')
    assert is_echoed_action('unlabeled("HAVING COUNT(*) > 5")')
    assert is_echoed_action("<s>unanswerable()</s>")
    assert not is_echoed_action("<s>Use more than five occurrences.</s>")
    assert not is_echoed_action(None)


@pytest.mark.parametrize(
    ("retry", "expected"),
    [("<s>Gold tier.</s>", "<s>Gold tier.</s>"), ("<s>labeled(loyal)</s>", OUT_OF_SCOPE)],
)
def test_user_asks_the_decoder_again_when_it_echoes_the_action(tmp_path, retry, expected):
    toy.build(tmp_path)
    replies = [
        ("<s>labeled(loyal)</s>", "stop"),
        ("<s>labeled(loyal)</s>", "stop"),
        (retry, "stop"),
    ]
    client, calls = fake_client(replies)
    user = LanguageModelUser(tmp_path, model="gpt-6-luna", client=client)

    assert user("What does loyal mean?", toy.TASK) == expected
    assert len(calls) == 3 and len(user.last_calls) == 3
