from types import SimpleNamespace

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.src.llm_utils import (
    call_api_batch,
)

cut_at_stop = call_api_batch.cut_at_stop


def test_reply_is_cut_at_the_earliest_stop_sequence() -> None:
    reply = "<action>execute('SELECT 1')</action>\nObservation: invented result\nObservation: more"

    assert (
        cut_at_stop(reply, ["Observation:", "\nObservation:"])
        == "<action>execute('SELECT 1')</action>\n"
    )


def test_reply_without_a_stop_sequence_is_unchanged() -> None:
    assert cut_at_stop("<action>submit('SELECT 1')</action>", ["Observation:"]) == (
        "<action>submit('SELECT 1')</action>"
    )
    assert cut_at_stop("text", None) == "text"


class FakeCompletions:
    """Record the request and answer like an OpenAI reasoning model."""

    def __init__(self) -> None:
        self.request: dict = {}

    def create(self, **request):
        self.request = request
        message = SimpleNamespace(content="<action>ask('Which year?')</action>\nObservation: x")
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=4,
            total_tokens=14,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="gpt-6-luna",
            system_fingerprint="fp_test",
        )


def fake_client() -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))


def test_temperature_is_sent_only_at_reasoning_effort_none() -> None:
    for effort, expected in (
        ("none", {"reasoning_effort": "none", "temperature": 0}),
        ("low", {"reasoning_effort": "low"}),
    ):
        client = fake_client()

        _, content, usage = call_api_batch.api_request(
            [{"role": "user", "content": "q"}],
            "gpt-6-luna",
            client,
            "openai",
            max_tokens=500,
            stop=["Observation:"],
            reasoning_effort=effort,
            request_temperature=0,
        )

        request = client.chat.completions.request
        assert request["extra_body"] == expected
        assert "stop" not in request and "temperature" not in request
        assert content == "<action>ask('Which year?')</action>\n"
        assert (usage["served_model"], usage["system_fingerprint"]) == ("gpt-6-luna", "fp_test")


def test_only_recoverable_errors_are_retried() -> None:
    def failure(status):
        return SimpleNamespace(status_code=status)

    assert call_api_batch.is_retryable_error(failure(429))
    assert call_api_batch.is_retryable_error(failure(503))
    assert call_api_batch.is_retryable_error(ConnectionError("dropped"))
    assert not call_api_batch.is_retryable_error(failure(400))
    assert not call_api_batch.is_retryable_error(failure(404))


def test_a_local_model_gets_the_requested_temperature_and_otherwise_zero() -> None:
    for requested, expected in ((1.0, 1.0), (None, 0)):
        client = fake_client()

        call_api_batch.api_request(
            [{"role": "user", "content": "q"}],
            "qwen3.5-9b",
            client,
            "local",
            temperature=0,
            max_tokens=500,
            request_temperature=requested,
        )

        assert client.chat.completions.request["temperature"] == expected
