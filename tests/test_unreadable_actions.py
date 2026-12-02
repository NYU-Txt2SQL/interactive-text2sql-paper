from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

runner = import_module(f"{mini_interact_agent.__name__}.batch_run_bird_interact.main")
SampleStatus = import_module(
    f"{mini_interact_agent.__name__}.batch_run_bird_interact.sample_status"
).SampleStatus
UNCLOSED_ASK = "ask(Which balance do you mean, the account balance, etc.?"
UNCLOSED_SUBMIT = 'submit("SELECT name FROM signals'


def status(remaining: float = 10.0, force: bool = False) -> SampleStatus:
    return SampleStatus(
        idx=0, original_data={}, remaining_budget=remaining, total_budget=18.0, force_submit=force
    )


@pytest.mark.parametrize(
    ("obj", "action", "unreadable"),
    [
        ("User", UNCLOSED_ASK, True),
        ("User", UNCLOSED_SUBMIT, True),
        ("User", "ask (How many?)", True),
        ("User", "ask('How many?')", False),
        ("User", 'submit("SELECT COUNT(*) FROM signals")', False),
        ("User", "no action at all", False),
        ("Environment", "execute(SELECT 1", False),
        ("Environment", UNCLOSED_ASK, False),
    ],
)
def test_only_an_ask_or_submit_without_a_readable_argument_is_unreadable(
    obj, action, unreadable
) -> None:
    assert runner.is_unreadable_user_action(obj, action) == unreadable


def test_unreadable_ask_costs_a_format_error_and_is_not_counted_as_a_question() -> None:
    task = status()

    handled = runner.handle_unreadable_action(task, "thought", "User", UNCLOSED_ASK)

    assert handled
    assert task.remaining_budget == pytest.approx(9.8)
    assert (task.ledger.malformed, task.ledger.questions, task.ledger.actions) == (1, 0, {})
    assert task.ledger.format_error_streak == 1
    assert "ask() could not be read" in task.last_observation
    assert "Remaining budget: 9.8/18.0" in task.last_observation
    assert not task.task_finished
    assert task.interaction_history[-1]["action"] == UNCLOSED_ASK


def test_three_unreadable_asks_in_a_row_reach_the_format_error_cap() -> None:
    task = status()

    for _ in range(3):
        runner.handle_unreadable_action(task, "thought", "User", UNCLOSED_ASK)

    assert task.ledger.format_errors_exhausted()
    assert task.remaining_budget == pytest.approx(9.4)


def test_unreadable_action_that_empties_the_budget_forces_a_submission_next() -> None:
    task = status(remaining=0.1)

    runner.handle_unreadable_action(task, "thought", "User", UNCLOSED_ASK)

    assert task.force_submit
    assert "You MUST submit next" in task.last_observation
    assert not task.task_finished


def test_unreadable_submit_after_the_budget_is_gone_ends_the_task() -> None:
    task = status(remaining=-1.0, force=True)

    runner.handle_unreadable_action(task, "thought", "User", UNCLOSED_SUBMIT)

    assert task.task_finished
    assert task.ledger.ended_by == runner.BUDGET_DEPLETED
    assert task.remaining_budget == -1.0
    assert (task.ledger.malformed, task.ledger.submissions) == (0, 0)


def test_readable_action_is_left_to_the_runner() -> None:
    task = status()

    assert not runner.handle_unreadable_action(task, "thought", "User", "ask('How many?')")
    assert task.remaining_budget == 10.0
    assert task.interaction_history == []
