from importlib import import_module

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
runner = import_module(f"{package}.main")
prompt_utils = import_module(f"{package}.prompt_utils")
sqlite_handler = import_module(f"{package}.action_handler_sqlite")
SampleStatus = import_module(f"{package}.sample_status").SampleStatus

REPLY = (
    "<thought>Look at the schema.</thought>\n<interaction_object>Environment</interaction_object>\n"
)


def status(remaining: float = 10.0, force: bool = False) -> SampleStatus:
    return SampleStatus(
        idx=0,
        original_data={"selected_database": "alien"},
        remaining_budget=remaining,
        total_budget=18.0,
        force_submit=force,
    )


def test_a_reply_stopped_at_the_action_tag_gets_its_closing_tag_back() -> None:
    stopped = REPLY + "<action>get_schema()"

    closed = prompt_utils.close_stopped_action(stopped, cut=False)

    assert closed == stopped + "</action>"
    assert prompt_utils.parse_agent_response(closed)[2] == "get_schema()"


def test_a_cut_reply_is_never_completed() -> None:
    partial = REPLY + '<action>execute("SELECT a, b FROM'

    assert prompt_utils.close_stopped_action(partial, cut=True) == partial
    assert not prompt_utils.has_action(partial, cut=True)


def test_a_reply_that_already_closed_its_action_is_unchanged() -> None:
    complete = REPLY + "<action>get_schema()</action>"

    assert prompt_utils.close_stopped_action(complete, cut=False) == complete
    assert prompt_utils.close_stopped_action("no tags at all", cut=False) == "no tags at all"


def test_a_complete_action_counts_even_when_the_reply_was_cut_later() -> None:
    runaway = REPLY + "<action>get_schema()</action>\n\n<interaction_object>Environment"

    assert prompt_utils.has_action(runaway, cut=True)
    assert prompt_utils.parse_agent_response(runaway)[2] == "get_schema()"


def test_an_untagged_action_line_counts_only_in_a_reply_that_was_not_cut() -> None:
    untagged = "I will read the schema.\nget_schema()"

    assert prompt_utils.has_action(untagged, cut=False)
    assert not prompt_utils.has_action(untagged, cut=True)
    assert not prompt_utils.has_action("<thought>Let me think about execute(...) first", cut=False)


def test_a_reply_cut_before_its_action_is_a_format_error_that_says_why() -> None:
    task = status()

    runner.handle_missing_action(task, "long thought", "Environment", cut=True, token_limit=4096)

    assert task.remaining_budget == 10.0 - runner.WRONG_FORMAT_COST
    assert task.ledger.malformed == 1
    assert task.ledger.format_error_streak == 1
    assert "4096-token limit before any <action>" in task.last_observation
    assert "shorter thought" in task.last_observation
    assert "Remaining budget: 9.8/18.0" in task.last_observation
    assert task.interaction_history[-1]["action"] == ""
    assert not task.task_finished


def test_a_reply_with_no_action_that_was_not_cut_gets_the_plain_error() -> None:
    task = status()

    runner.handle_missing_action(task, "thought", "Environment", cut=False, token_limit=4096)

    assert "had no <action>...</action>" in task.last_observation
    assert "token limit" not in task.last_observation


def test_a_missing_action_after_the_budget_is_gone_ends_the_task() -> None:
    task = status(remaining=-0.5, force=True)

    runner.handle_missing_action(task, "thought", "User", cut=True, token_limit=4096)

    assert task.task_finished
    assert task.ledger.ended_by == runner.BUDGET_DEPLETED
    assert task.remaining_budget == -0.5
    assert task.ledger.malformed == 0


def test_a_missing_action_that_empties_the_budget_forces_a_submit() -> None:
    task = status(remaining=0.1)

    runner.handle_missing_action(task, "thought", "Environment", cut=False, token_limit=4096)

    assert task.force_submit
    assert task.last_observation.endswith("You MUST submit next.")


def test_generation_stops_at_the_closing_action_tag() -> None:
    assert prompt_utils.ACTION_CLOSE == "</action>"


def test_an_unknown_action_is_echoed_up_to_a_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sqlite_handler, "load_db_data_if_needed", lambda *args: None)
    monkeypatch.setattr(sqlite_handler, "get_db_connection", lambda path: (None, None))
    long_action = "Let me think " * 2000
    short_action = "get_colum_meaning('a', 'b')"

    long_observation, _ = sqlite_handler.execute_env_action(long_action, status(), str(tmp_path))
    short_observation, _ = sqlite_handler.execute_env_action(short_action, status(), str(tmp_path))

    assert len(long_observation) < 1000
    assert long_action[:200] in long_observation
    assert f"({len(long_action)} characters in all)" in long_observation
    assert short_action in short_observation
    assert "characters in all" not in short_observation


def test_an_unclosed_ask_still_reaches_the_unreadable_action_handler() -> None:
    unclosed = (
        "<thought>Ask.</thought>\n<interaction_object>User</interaction_object>\n"
        "<action>ask('Which metric?"
    )

    closed = prompt_utils.close_stopped_action(unclosed, cut=False)
    _, obj, action = prompt_utils.parse_agent_response(closed)

    assert prompt_utils.has_action(closed, cut=False)
    assert runner.is_unreadable_user_action(obj, action)
