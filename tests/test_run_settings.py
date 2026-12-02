from argparse import Namespace
from importlib import import_module

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

runner = import_module(f"{mini_interact_agent.__name__}.batch_run_bird_interact.main")


def args(data_path: str) -> Namespace:
    return Namespace(
        agent_model="qwen",
        user_model="gpt-6-luna",
        user_sim_mode="encoder_decoder",
        user_sim_prompt_version="v2",
        user_patience_budget=6,
        user_reasoning_effort=None,
        user_temperature=None,
        agent_reasoning_effort=None,
        agent_temperature=None,
        max_turns=60,
        agent_max_tokens=4096,
        user_max_tokens=4096,
        data_path=data_path,
    )


def test_run_settings_hold_the_limits_thinking_setting_commit_and_task_file(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("LOCAL_CHAT_TEMPLATE_KWARGS", raising=False)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"instance_id": "alien_1"}\n', encoding="utf-8")

    settings = runner.run_settings(args(str(tasks)))

    assert (settings["max_turns"], settings["agent_max_tokens"]) == (60, 4096)
    assert settings["user_sim_prompt_version"] == "v2"
    assert settings["local_chat_template_kwargs"] == {"enable_thinking": False}
    assert settings["user_request"] == {"reasoning_effort": "none", "temperature": 0.0}
    assert settings["data_sha256"] == runner.file_sha256(str(tasks))
    assert len(settings["data_sha256"]) == 64
    assert settings["git_commit"] == runner.git_commit()


def test_thinking_override_shows_in_the_run_settings(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": true}')

    settings = runner.run_settings(args(str(tmp_path / "missing.jsonl")))

    assert settings["local_chat_template_kwargs"] == {"enable_thinking": True}
    assert settings["data_sha256"] is None
