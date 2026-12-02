"""Check that the runner's rules reach the training episode and the batch runner alike."""

import json
from argparse import Namespace
from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent
from interactive_text2sql.rl import toy
from interactive_text2sql.rl.episode import Episode

PACKAGE = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
runner = import_module(f"{PACKAGE}.main")
rules = import_module(f"{PACKAGE}.action_rules")
context = import_module(f"{PACKAGE}.context")
handler = import_module(f"{PACKAGE}.action_handler_sqlite")
api = import_module(f"{mini_interact_agent.__name__}.src.llm_utils.call_api_batch")

SCHEMA = toy.reply("Look at the tables.", "Environment", "get_schema()")
MISSING = toy.reply("Is it defined?", "Environment", "get_knowledge_definition('No Such Name')")
QUOTED = toy.reply(
    "Count the gold customers.",
    "Environment",
    "execute(SELECT COUNT(*) FROM customers WHERE tier = 'gold')",
)
ESCAPED = toy.reply(
    "Count them again.",
    "Environment",
    "execute('SELECT COUNT(*) FROM customers WHERE tier = \\'gold\\'')",
)
NO_ACTION = "<thought>I think the answer is Ada and Dev.</thought>"
LONG_UNKNOWN = toy.reply("Try.", "Environment", "look_around(" + "x" * 3000 + ")")
REPLIES = [SCHEMA, SCHEMA, MISSING, MISSING, QUOTED, ESCAPED, NO_ACTION, LONG_UNKNOWN]


@pytest.fixture
def root(tmp_path):
    toy.build(tmp_path)
    yield tmp_path
    handler.close_db_connection(str(tmp_path / toy.DATABASE / f"{toy.DATABASE}.sqlite"))


def episode_history(root, context_mode="transcript") -> list[dict]:
    episode = Episode.start(toy.TASK, root, toy.answer, 14, 60)
    episode.status.context_mode = context_mode
    for reply in REPLIES:
        episode.step(reply)
    return episode.status.interaction_history


def batch_history(root, monkeypatch, context_mode="transcript") -> list[dict]:
    replies = iter(REPLIES)

    def scripted_api(prompt_list, model_name, data_list, output_path, stop=None, **_):
        # A model server applies the stop sequences before the runner sees the reply
        response = api.cut_at_stop(next(replies), stop)
        with open(output_path, "w") as file:
            for item in data_list:
                file.write(json.dumps({"id": item["id"], "response": response}) + "\n")

    monkeypatch.setattr(runner, "collect_response_from_api", scripted_api)
    results = root / "run" / "results.jsonl"
    runner.run_batch_evaluation(
        Namespace(
            data_path=str(root / toy.TASKS_FILE), output_path=str(results),
            agent_output_path=None, user_output_path=None, agent_model="scripted",
            user_model="scripted", user_sim_mode="encoder_decoder", user_sim_prompt_version="v2",
            user_patience_budget=14, max_turns=len(REPLIES), agent_max_tokens=512,
            user_max_tokens=512, num_threads=1, user_num_threads=1, fail_on_api_error=True,
            start_index=0, start_actual_index=0, limit=None, resume=False, debug=False,
            mini_interact=True, verbose=False, log_level="WARNING", context_mode=context_mode,
        )
    )  # fmt: skip
    return json.loads(results.read_text().splitlines()[0])["interaction_history"]


def check_rules(history: list[dict]) -> None:
    result = [turn["observation"].split("\n\n[SYSTEM NOTE")[0] for turn in history]
    # The repeat rule: the second identical lookup is not run again and is marked in the log
    assert "CREATE TABLE" in result[0]
    assert result[1] == context.REPEATED_ACTION
    assert history[1]["repeat_of"] == 1 and "repeat_of" not in history[0]
    # The failed-lookup note, and the same note again on a repeat
    assert result[2] == context.no_definition_note("No Such Name", rules.ACTION_COSTS)
    assert result[3] == result[2] and history[3]["repeat_of"] == 3
    # The quote rule: SQL ending in a quoted value runs, wrapped or not, escaped or not
    assert result[4] == "3" or result[4].endswith("3")
    assert result[5] == context.REPEATED_ACTION or result[5].endswith("3")
    # The cut-reply rule: a reply with no action is a format error that says so
    assert result[6].startswith("Error: Your reply had no <action>")
    assert history[6]["action"] == ""
    # The echo cap
    sent = len("look_around(" + "x" * 3000 + ")")
    assert f"({sent} characters in all)" in result[7] and len(result[7]) < 1000


def test_the_training_episode_follows_the_runner_rules(root) -> None:
    check_rules(episode_history(root))


def test_the_batch_runner_follows_the_same_rules_on_canned_replies(root, monkeypatch) -> None:
    check_rules(batch_history(root, monkeypatch))


def test_both_loops_leave_the_same_turns(root, monkeypatch) -> None:
    def kept(history):
        return [(t["action"], t["observation"], t.get("repeat_of")) for t in history]

    assert kept(episode_history(root)) == kept(batch_history(root, monkeypatch))


def test_the_compact_layout_reaches_both_loops_through_the_task_status(root, monkeypatch) -> None:
    for history in (episode_history(root, "compact"), batch_history(root, monkeypatch, "compact")):
        schema = history[0]["observation"]
        assert schema.startswith("Tables as name(column type, ...)")
        assert "CREATE TABLE" not in schema
