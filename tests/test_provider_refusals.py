"""Check that a provider's policy refusal is scored as its own outcome and never rerun."""

import json
import sys
from importlib import import_module

import httpx
import openai
import pytest

from interactive_text2sql import reruns, stats
from interactive_text2sql.ledger import PROVIDER_REFUSAL, Ledger, summarize
from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent
from interactive_text2sql.rl import toy

PACKAGE = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
runner = import_module(f"{PACKAGE}.main")
handler = import_module(f"{PACKAGE}.action_handler_sqlite")
SampleStatus = import_module(f"{PACKAGE}.sample_status").SampleStatus
api = import_module(f"{mini_interact_agent.__name__}.src.llm_utils.call_api_batch")

USAGE = {"prompt_tokens": 100, "completion_tokens": 10}


def api_error(status: int, code: str | None) -> openai.APIStatusError:
    """Build the exception the OpenAI client raises for an error response."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    body = {"message": "rejected", "type": "invalid_request_error", "param": None, "code": code}
    response = httpx.Response(status, request=request, json={"error": body})
    error_class = {400: openai.BadRequestError, 401: openai.AuthenticationError}.get(
        status, openai.InternalServerError
    )
    return error_class(f"Error code: {status} - {body}", response=response, body=body)


REFUSAL = api_error(400, "invalid_prompt")


@pytest.mark.parametrize(
    ("error", "refused"),
    [
        (REFUSAL, True),
        (api_error(400, "context_length_exceeded"), False),
        (api_error(400, None), False),
        (api_error(401, "invalid_api_key"), False),
        (api_error(500, "invalid_prompt"), False),
        (openai.APIConnectionError(request=httpx.Request("POST", "https://x")), False),
    ],
)
def test_only_a_policy_refusal_is_classed_as_one(error, refused) -> None:
    assert api.is_provider_refusal(error) is refused


def test_the_worker_marks_a_refused_call_in_its_raw_row(tmp_path, monkeypatch) -> None:
    def refuse(*_, **__):
        raise REFUSAL

    monkeypatch.setattr(api, "call_api_model", refuse)
    path = tmp_path / "raw.jsonl"

    api.collect_response_from_api(["prompt"], "gpt-6-luna", [{"id": 7}], str(path), num_threads=1)

    row = json.loads(path.read_text())
    assert (row["error"], row["refused"]) == (True, True)
    assert "invalid_prompt" in row["response"]


def test_a_refused_call_ends_a_scored_task_apart_from_infrastructure_failures() -> None:
    ledger = Ledger(budget=18.0)

    ledger.record_call("simulator", None, 0.5, refused=True)

    assert ledger.ended_by == PROVIDER_REFUSAL
    assert not ledger.infrastructure_failure
    assert (ledger.simulator.failed_calls, ledger.simulator.refused_calls) == (1, 1)
    summary = summarize([ledger, Ledger(budget=18.0, passed=True)])
    assert (summary["scored_tasks"], summary["provider_refusals"]) == (2, 1)
    assert summary["success_rate"] == pytest.approx(0.5)
    assert summary["ended_by"] == {PROVIDER_REFUSAL: 1}
    assert summary["simulator"]["refused_calls"] == 1


def test_the_first_of_a_refusal_and_an_infrastructure_failure_decides_the_task() -> None:
    refused_first = Ledger(budget=18.0)
    refused_first.record_call("simulator", None, 0.5, refused=True)
    refused_first.record_call("simulator", None, 0.5, failed=True)
    failed_first = Ledger(budget=18.0)
    failed_first.record_call("simulator", None, 0.5, failed=True)
    failed_first.record_call("simulator", None, 0.5, refused=True)

    assert refused_first.ended_by == PROVIDER_REFUSAL
    assert not refused_first.infrastructure_failure
    assert failed_first.infrastructure_failure
    assert failed_first.ended_by is None


def test_a_ledger_saved_before_refusals_were_counted_still_loads() -> None:
    saved = Ledger(budget=18.0).to_dict()
    for role in ("agent", "simulator"):
        del saved[role]["refused_calls"]

    assert Ledger.from_dict(saved).agent.refused_calls == 0


def test_the_runner_reads_the_refused_flag_from_a_raw_file(tmp_path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text(json.dumps({"id": 0, "response": "Error: 400", "error": True, "refused": True}))
    task = SampleStatus(idx=0, original_data={}, ledger=Ledger(budget=18.0))

    runner.record_model_calls(str(path), [task], "agent")

    assert task.ledger.ended_by == PROVIDER_REFUSAL
    assert task.ledger.agent.refused_calls == 1


@pytest.fixture
def root(tmp_path):
    toy.build(tmp_path)
    yield tmp_path
    handler.close_db_connection(str(tmp_path / toy.DATABASE / f"{toy.DATABASE}.sqlite"))


def run_main(root, monkeypatch, agent_replies, simulator_error) -> dict:
    """Run the batch runner's main() on the one-task toy file with canned model calls."""
    replies = iter(agent_replies)

    def canned_call(messages, model_name, **_):
        if model_name == "canned-agent":
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return None, reply, dict(USAGE)
        raise simulator_error

    # Only the model call is replaced, so the real worker writes the raw rows the runner reads
    monkeypatch.setattr(api, "call_api_model", canned_call)
    out = root / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main", "--mini_interact", "--data_path", str(root / toy.TASKS_FILE),
            "--output_path", str(out / "results.jsonl"), "--log_file", str(out / "run.log"),
            "--agent_model", "canned-agent", "--user_model", "canned-user",
            "--user_sim_mode", "encoder_decoder", "--num_threads", "1", "--user_num_threads", "1",
            "--max_turns", "4", "--user_patience_budget", "6",
        ],
    )  # fmt: skip
    runner.main()
    return {
        "records": reruns.read_jsonl(out / "results.jsonl"),
        "metrics": json.loads((out / "results_metrics.json").read_text()),
        "out": out,
    }


def test_a_refused_agent_prompt_is_scored_as_failed_and_skipped_by_reruns(
    root, monkeypatch, capsys
) -> None:
    run = run_main(root, monkeypatch, [REFUSAL], api_error(500, None))

    [record] = run["records"]
    ledger = record["ledger"]
    assert ledger["ended_by"] == PROVIDER_REFUSAL
    assert not ledger["infrastructure_failure"]
    assert ledger["agent"]["refused_calls"] == 1 and ledger["cost"] == 0
    metrics = run["metrics"]["ledger"]
    assert (metrics["scored_tasks"], metrics["provider_refusals"]) == (1, 1)
    assert "Refused by the model provider: 1 tasks" in capsys.readouterr().out

    rerun_file = run["out"] / "rerun_tasks.jsonl"
    assert reruns.main(["collect", str(run["out"] / "results.jsonl"), str(rerun_file)]) == 0
    assert reruns.read_jsonl(rerun_file) == []
    printed = capsys.readouterr().out
    assert "0 tasks to rerun" in printed
    skipped = "Skipped 1 tasks the provider refused, which a rerun cannot change"
    assert f"{skipped}: {toy.TASK['instance_id']}" in printed
    assert stats.summary(run["out"])["provider_refusals"] == 1


def test_a_refused_simulator_prompt_ends_the_task_after_the_question(root, monkeypatch) -> None:
    ask = toy.reply("Which tier?", "User", "ask('Which tier counts as gold?')")

    run = run_main(root, monkeypatch, [ask], REFUSAL)

    [record] = run["records"]
    ledger = record["ledger"]
    assert ledger["ended_by"] == PROVIDER_REFUSAL
    assert not ledger["infrastructure_failure"]
    # The encoder is refused, and the decoder is still sent and refused as before this change
    assert ledger["simulator"]["refused_calls"] == ledger["simulator"]["calls"] >= 1
    assert ledger["actions"] == {"ask": 1}
    assert len(record["interaction_history"]) == 1


def test_a_server_error_stays_an_infrastructure_failure_for_a_rerun(root, monkeypatch) -> None:
    run = run_main(root, monkeypatch, [api_error(500, None)], REFUSAL)

    [record] = run["records"]
    assert record["ledger"]["infrastructure_failure"]
    assert record["ledger"]["ended_by"] is None
    assert run["metrics"]["ledger"]["provider_refusals"] == 0
    assert reruns.collect(run["records"]) == [record["original_data"]]
