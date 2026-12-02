from interactive_text2sql.ledger import Ledger
from interactive_text2sql.single_shot.run import summarize, task_ledger


def prediction(error: str | None = None) -> dict:
    """Return a prediction record with one model call's numbers."""
    return {
        "prompt_tokens": None if error else 900,
        "completion_tokens": None if error else 120,
        "latency_s": 2.5,
        "error": error,
    }


def test_model_call_and_submission_reach_the_ledger() -> None:
    ledger = task_ledger(prediction(), passed=True, submitted=True)

    assert (ledger.agent.calls, ledger.agent.input_tokens) == (1, 900)
    assert ledger.passed and ledger.first_submission_passed
    assert ledger.cost == 0


def test_gold_run_records_no_model_call() -> None:
    ledger = task_ledger(prediction(), passed=True, submitted=True, gold=True)

    assert ledger.agent.calls == 0


def test_failed_call_is_left_out_of_the_success_rate() -> None:
    ledgers = [
        task_ledger(prediction(), passed=True, submitted=True),
        task_ledger(prediction(), passed=False, submitted=True),
        task_ledger(prediction("APIConnectionError"), passed=False, submitted=False),
    ]
    grades = [
        {"passed": True, "failure": None},
        {"passed": False, "failure": "wrong_result"},
        {"passed": False, "failure": "api_error"},
    ]
    config = {"system": "S0", "model": "test", "split": "pilot"}

    metrics = summarize(config, [prediction()], grades, ledgers, "hash")

    assert (metrics["tasks"], metrics["scored_tasks"]) == (3, 2)
    assert metrics["infrastructure_failures"] == 1
    assert metrics["success_rate"] == 0.5


def test_saved_task_ledger_reloads() -> None:
    ledger = task_ledger(prediction(), passed=False, submitted=True)

    assert Ledger.from_dict(ledger.to_dict()) == ledger
