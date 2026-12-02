import json
from importlib import import_module

import pytest

from interactive_text2sql import reruns
from interactive_text2sql.ledger import CONTEXT_OVERFLOW, Ledger, summarize
from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

runner = import_module(f"{mini_interact_agent.__name__}.batch_run_bird_interact.main")
SampleStatus = import_module(
    f"{mini_interact_agent.__name__}.batch_run_bird_interact.sample_status"
).SampleStatus
VLLM_OVERFLOW = (
    "Error: BadRequestError - Error code: 400 - {'error': {'message': \"This model's maximum "
    'context length is 131072 tokens. However, your prompt contains at least 131073 input tokens"}}'
)


@pytest.mark.parametrize(
    ("response", "overflow"),
    [
        (VLLM_OVERFLOW, True),
        ("Error: {'code': 'context_length_exceeded'}", True),
        ("Error: the request exceeds the available context size", True),
        ("Error: APIConnectionError - Connection error.", False),
        ("Error: RateLimitError - Error code: 429", False),
        (None, False),
    ],
)
def test_context_overflow_is_told_apart_from_other_failures(response, overflow) -> None:
    assert runner.is_context_overflow(response) is overflow


def raw_file(tmp_path, response: str):
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps({"id": 0, "response": response, "error": True}) + "\n")
    return str(path)


def test_overflowing_call_ends_a_scored_task_instead_of_an_infrastructure_failure(tmp_path) -> None:
    task = SampleStatus(idx=0, original_data={}, ledger=Ledger(budget=18.0))

    runner.record_model_calls(raw_file(tmp_path, VLLM_OVERFLOW), [task], "agent")

    assert task.ledger.ended_by == CONTEXT_OVERFLOW
    assert not task.ledger.infrastructure_failure
    assert task.ledger.agent.failed_calls == 1
    assert summarize([task.ledger])["scored_tasks"] == 1


def test_other_failed_calls_stay_infrastructure_failures(tmp_path) -> None:
    task = SampleStatus(idx=0, original_data={}, ledger=Ledger(budget=18.0))

    runner.record_model_calls(raw_file(tmp_path, "Error: Connection error."), [task], "agent")

    assert task.ledger.infrastructure_failure
    assert task.ledger.ended_by is None


def record(task_id: str, infrastructure_failure: bool = False, passed: bool = False) -> dict:
    ledger = Ledger(budget=18.0, passed=passed, infrastructure_failure=infrastructure_failure)
    return {"original_data": {"instance_id": task_id}, "ledger": ledger.to_dict()}


def test_collect_returns_only_tasks_lost_to_infrastructure() -> None:
    results = [record("a"), record("b", infrastructure_failure=True), record("c", passed=True)]

    assert reruns.collect(results) == [{"instance_id": "b"}]


def test_merge_puts_each_rerun_in_place_and_keeps_the_rest() -> None:
    results = [record("a"), record("b", infrastructure_failure=True), record("c", passed=True)]

    merged = reruns.merge(results, [record("b", passed=True)])

    assert [r["original_data"]["instance_id"] for r in merged] == ["a", "b", "c"]
    summary = summarize([Ledger.from_dict(r["ledger"]) for r in merged])
    assert (summary["scored_tasks"], summary["success_rate"]) == (3, pytest.approx(2 / 3))
