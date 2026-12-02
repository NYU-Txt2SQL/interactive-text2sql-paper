"""Check the training loop's stop, quote, cut-reply, layout and simulator handling."""

from importlib import import_module
from pathlib import Path

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent
from interactive_text2sql.rl import toy
from interactive_text2sql.rl.chat import reply_end
from interactive_text2sql.rl.episode import Episode
from interactive_text2sql.rl.simulator import LanguageModelUser
from interactive_text2sql.template_simulator import OUT_OF_SCOPE

PACKAGE = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
handler = import_module(f"{PACKAGE}.action_handler_sqlite")
context = import_module(f"{PACKAGE}.context")


@pytest.fixture
def root(tmp_path):
    toy.build(tmp_path)
    yield tmp_path
    handler.close_db_connection(str(tmp_path / toy.DATABASE / f"{toy.DATABASE}.sqlite"))


def start(root, **kwargs) -> Episode:
    return Episode.start(toy.TASK, root, toy.answer, 14, 60, **kwargs)


def test_a_reply_ends_with_its_first_finished_action() -> None:
    first = toy.reply("Look.", "Environment", "get_schema()")
    assert reply_end(first + toy.reply("Again.", "Environment", "get_schema()")) == len(first)
    assert reply_end("<thought>x</thought>Observation: made up") == len("<thought>x</thought>")
    assert reply_end("<thought>no action yet") == len("<thought>no action yet")


def test_only_the_first_action_of_a_run_on_reply_is_carried_out(root) -> None:
    episode = start(root)
    run_on = toy.reply("Look.", "Environment", "get_schema()") + toy.reply(
        "Now submit.", "User", "submit(SELECT 1)"
    )
    episode.step(run_on)
    history = episode.status.interaction_history
    assert len(history) == 1 and history[0]["action"] == "get_schema()"
    assert episode.ledger.submissions == 0


def test_ask_and_submit_keep_quotes_inside_the_argument(root, monkeypatch) -> None:
    asked, submitted = [], []
    episode = Episode.start(toy.TASK, root, lambda q, task: asked.append(q) or "ok", 14, 60)

    def fake_submit(sql, status, data_root):
        submitted.append(sql)
        return "graded", 0.0, False, None, False

    monkeypatch.setattr(handler, "execute_submit_action", fake_submit)
    episode.step(toy.reply("Ask.", "User", "ask('Does gold mean tier = 'gold'?')"))
    episode.step(
        toy.reply("Submit.", "User", "submit(SELECT name FROM customers WHERE tier = 'gold')")
    )
    assert asked == ["Does gold mean tier = 'gold'?"]
    assert submitted == ["SELECT name FROM customers WHERE tier = 'gold'"]


def test_a_cut_reply_gets_the_token_limit_error(root) -> None:
    episode = start(root, reply_tokens=512)
    observation = episode.step("<thought>" + "thinking " * 50, cut=True)
    assert observation.startswith(context.missing_action_error(True, 512, 0.2))
    assert episode.ledger.malformed == 1


def test_the_compact_layout_is_set_when_the_episode_starts(root) -> None:
    compact = start(root, context_mode="compact")
    transcript = start(root)
    assert compact.status.context_mode == "compact"
    assert compact.prompt() != transcript.prompt()
    schema = compact.step(toy.reply("Look.", "Environment", "get_schema()"))
    assert schema.startswith("Tables as name(column type, ...)")


class FakeClient:
    """Record each request and answer it, or raise the given error."""

    def __init__(self, error=None):
        self.requests, self.error = [], error
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error:
            raise self.error
        usage = type("Usage", (), {"prompt_tokens": 10, "completion_tokens": 2})()
        message = type("Message", (), {"content": "labeled(gold)"})()
        choice = type("Choice", (), {"message": message, "finish_reason": "stop"})()
        return type("Completion", (), {"choices": [choice], "usage": usage, "model": "m"})()


class Refused(Exception):
    status_code = 400


class Unavailable(Exception):
    status_code = 503


def user(root: Path, client: FakeClient) -> LanguageModelUser:
    return LanguageModelUser(data_root=root, model="gpt-6-luna", client=client)


def test_luna_settings_travel_in_the_request_body(root) -> None:
    client = FakeClient()
    user(root, client)("Which tier?", toy.TASK)
    request = client.requests[0]
    assert request["extra_body"] == {"reasoning_effort": "none", "temperature": 0.0}
    assert "reasoning_effort" not in request and "temperature" not in request


def test_a_refused_question_gets_the_out_of_scope_reply_and_is_counted(root) -> None:
    simulator = user(root, FakeClient(Refused("flagged")))
    assert simulator("Which tier?", toy.TASK) == OUT_OF_SCOPE
    assert simulator.refusals == 1


def test_an_outage_still_stops_the_run(root) -> None:
    with pytest.raises(Unavailable):
        user(root, FakeClient(Unavailable("down")))("Which tier?", toy.TASK)


def test_the_training_entries_use_the_compact_layout() -> None:
    text = (Path(__file__).parents[1] / "training" / "grpo" / "verl_agent_loops.yaml").read_text()
    entries = {block.split("\n")[0]: block for block in text.split("- name: ")[1:]}
    for name in ("mini_interact_benchmark", "mini_interact_template"):
        assert "context_mode: compact" in entries[name]
