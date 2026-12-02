from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

runner = import_module(f"{mini_interact_agent.__name__}.batch_run_bird_interact.main")
SampleStatus = import_module(
    f"{mini_interact_agent.__name__}.batch_run_bird_interact.sample_status"
).SampleStatus
SUBMIT = 'submit("SELECT 1")'


def status(remaining: float = 10.0, force: bool = False) -> SampleStatus:
    return SampleStatus(
        idx=0, original_data={}, remaining_budget=remaining, total_budget=18.0, force_submit=force
    )


@pytest.mark.parametrize(
    ("obj", "action", "owner"),
    [
        ("Environment", SUBMIT, "User"),
        ("Environment", "ask('How many?')", "User"),
        ("User", "get_schema()", "Environment"),
        ("User", SUBMIT, None),
        ("Environment", "get_schema()", None),
        ("Somewhere", SUBMIT, None),
        ("Environment", "no action at all", None),
    ],
)
def test_owning_object_names_the_right_object_only_when_misrouted(obj, action, owner) -> None:
    assert runner.owning_object(obj, action) == owner


def test_misrouted_submit_costs_a_format_error_and_says_where_it_belongs() -> None:
    task = status()

    handled = runner.handle_misrouted_action(task, "thought", "Environment", SUBMIT)

    assert handled
    assert task.remaining_budget == pytest.approx(9.8)
    assert (task.ledger.malformed, task.ledger.submissions, task.ledger.actions) == (1, 0, {})
    assert task.ledger.misrouted == 1
    assert "submit() belongs to User" in task.last_observation
    assert "<interaction_object>User</interaction_object>" in task.last_observation
    assert not task.task_finished
    assert task.interaction_history[-1]["action"] == SUBMIT


def test_misrouted_action_that_empties_the_budget_forces_a_submission_next() -> None:
    task = status(remaining=0.1)

    runner.handle_misrouted_action(task, "thought", "Environment", SUBMIT)

    assert task.force_submit
    assert "You MUST submit next" in task.last_observation
    assert not task.task_finished


def test_misrouted_submit_after_the_budget_is_gone_ends_the_task() -> None:
    task = status(remaining=-1.0, force=True)

    runner.handle_misrouted_action(task, "thought", "Environment", SUBMIT)

    assert task.task_finished
    assert task.ledger.ended_by == runner.BUDGET_DEPLETED
    assert task.remaining_budget == -1.0
    assert task.ledger.malformed == 0


def test_correctly_routed_action_is_left_to_the_runner() -> None:
    task = status()

    assert not runner.handle_misrouted_action(task, "thought", "User", SUBMIT)
    assert task.remaining_budget == 10.0
    assert task.interaction_history == []


def test_run_summary_reports_misrouted_actions_and_why_tasks_ended() -> None:
    from interactive_text2sql.ledger import summarize

    first, second = status(), status(remaining=-1.0, force=True)
    runner.handle_misrouted_action(first, "thought", "Environment", SUBMIT)
    runner.handle_misrouted_action(second, "thought", "Environment", SUBMIT)

    summary = summarize([first.ledger, second.ledger])

    assert summary["misrouted_actions"] == 2
    assert summary["tasks_with_misrouted_actions"] == 2
    assert summary["ended_by"] == {runner.BUDGET_DEPLETED: 1}
