from argparse import Namespace
from importlib import import_module

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

runner = import_module(f"{mini_interact_agent.__name__}.batch_run_bird_interact.main")


def args(user_model: str = "gpt-6-luna", **settings) -> Namespace:
    values = {
        "user_model": user_model,
        "user_reasoning_effort": None,
        "user_temperature": None,
        "agent_reasoning_effort": None,
        "agent_temperature": None,
    }
    return Namespace(**{**values, **settings})


def test_luna_simulator_gets_the_validated_settings_by_default() -> None:
    assert runner.request_options(args(), "user") == {
        "reasoning_effort": "none",
        "temperature": 0.0,
    }


def test_explicit_simulator_settings_are_kept() -> None:
    options = runner.request_options(args(user_reasoning_effort="low"), "user")

    assert options == {"reasoning_effort": "low", "temperature": None}


def test_other_simulator_models_and_the_agent_keep_their_own_defaults() -> None:
    assert runner.request_options(args("gpt-4o-2024-11-20"), "user") == {
        "reasoning_effort": None,
        "temperature": None,
    }
    assert runner.request_options(args(), "agent") == {
        "reasoning_effort": None,
        "temperature": None,
    }
