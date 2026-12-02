import importlib

import interactive_text2sql
from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent


def test_package_imports():
    assert interactive_text2sql.__version__ == "0.1.0"
    module_name = f"{mini_interact_agent.__name__}.batch_run_bird_interact.sample_status"
    sample_status = importlib.import_module(module_name)
    assert sample_status.SampleStatus.__module__.startswith("interactive_text2sql.mini_interact")


def test_runner_and_scorers_import_as_a_package() -> None:
    # The runner starts from the repo root, so a bare "src." import inside it fails at run time
    base = "interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent"
    for module in (
        "batch_run_bird_interact.main",
        "src.envs.bird_interact_env.sql_env",
        "src.envs.bird_interact_env.test_case_utils.test_utils",
        "src.envs.bird_interact_env.test_case_utils_sqlite.test_utils",
    ):
        importlib.import_module(f"{base}.{module}")
