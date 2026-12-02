import pytest

from interactive_text2sql.ledger import MAX_SUBMISSIONS, Ledger, summarize


def test_overspent_final_action_leaves_negative_remaining_budget() -> None:
    ledger = Ledger(budget=6.0)
    ledger.charge("ask", 2)
    ledger.charge("execute", 1)
    ledger.charge("submit", 3)
    ledger.charge("submit", 3)

    assert ledger.cost == 9
    assert ledger.remaining == -3
    assert (ledger.questions, ledger.executions) == (1, 1)


def test_malformed_action_is_counted_apart_from_priced_actions() -> None:
    ledger = Ledger(budget=10.0)
    ledger.charge(None, 0.2)

    assert ledger.malformed == 1
    assert ledger.actions == {}
    assert ledger.cost == pytest.approx(0.2)


def test_third_submission_is_refused_after_two_failures() -> None:
    ledger = Ledger(budget=20.0)
    ledger.record_submission(passed=False)
    ledger.record_submission(passed=False)

    assert MAX_SUBMISSIONS == 2
    assert not ledger.can_submit()
    with pytest.raises(RuntimeError, match="refused"):
        ledger.record_submission(passed=True)
    assert ledger.first_submission_passed is False
    assert not ledger.passed


def test_pass_on_second_submission_counts_as_success_but_not_first_try() -> None:
    ledger = Ledger(budget=20.0)
    ledger.record_submission(passed=False)
    ledger.record_submission(passed=True)

    assert ledger.passed
    assert ledger.first_submission_passed is False


def test_reward_charges_a_quarter_point_per_full_budget_spent() -> None:
    passed = Ledger(budget=20.0, cost=10.0, passed=True)
    exhausted = Ledger(budget=20.0, cost=23.0)

    assert passed.reward() == pytest.approx(1 - 0.25 * 0.5)
    assert exhausted.reward() == pytest.approx(-0.25 * 23 / 20)


def test_model_calls_are_split_between_agent_and_simulator() -> None:
    ledger = Ledger(budget=20.0)
    ledger.record_call("agent", {"prompt_tokens": 900, "completion_tokens": 120}, 2.5)
    ledger.record_call("agent", {}, None)
    ledger.record_call("simulator", {"prompt_tokens": 400, "completion_tokens": 30}, 1.0)
    ledger.action_seconds = 0.5

    assert (ledger.agent.calls, ledger.agent.input_tokens, ledger.agent.output_tokens) == (
        2,
        900,
        120,
    )
    assert ledger.simulator.calls == 1
    assert ledger.wall_seconds == pytest.approx(4.0)
    with pytest.raises(ValueError, match="Unknown role"):
        ledger.record_call("judge", {}, 1.0)


def test_saved_ledger_reloads_with_the_same_figures() -> None:
    ledger = Ledger(budget=18.0)
    ledger.charge("ask", 2)
    ledger.record_call("agent", {"prompt_tokens": 10, "completion_tokens": 5}, 1.5)
    ledger.record_submission(passed=True)

    saved = ledger.to_dict()
    restored = Ledger.from_dict(saved)

    assert restored == ledger
    assert saved["remaining"] == 16
    assert saved["reward"] == pytest.approx(1 - 0.25 * 2 / 18)


def test_summary_reports_rates_cost_and_compute() -> None:
    first = Ledger(budget=20.0, cost=8.0)
    first.record_submission(passed=True)
    second = Ledger(budget=20.0, cost=22.0)
    second.record_submission(passed=False)
    second.record_call("agent", {"prompt_tokens": 100, "completion_tokens": 10}, 3.0)

    summary = summarize([first, second])

    assert summary["success_rate"] == 0.5
    assert summary["first_submission_success_rate"] == 0.5
    assert summary["mean_cost"] == 15
    assert summary["overspent_tasks"] == 1
    assert summary["agent"]["input_tokens"] == 100
    assert summarize([]) == {"tasks": 0, "scored_tasks": 0, "infrastructure_failures": 0}


def test_failed_call_marks_an_infrastructure_failure_left_out_of_scores() -> None:
    clean = Ledger(budget=20.0, cost=5.0)
    clean.record_call("agent", {"prompt_tokens": 50, "served_model": "gpt-6-luna"}, 1.0)
    clean.record_submission(passed=True)
    broken = Ledger(budget=20.0, cost=1.0)
    broken.record_call("simulator", None, 120.0, failed=True)

    summary = summarize([clean, broken])

    assert broken.infrastructure_failure and not clean.infrastructure_failure
    assert (summary["scored_tasks"], summary["infrastructure_failures"]) == (1, 1)
    assert summary["success_rate"] == 1.0
    assert summary["simulator"]["failed_calls"] == 1
    assert summary["agent"]["served_models"] == ["gpt-6-luna"]


def test_three_format_errors_in_a_row_exhaust_the_agent() -> None:
    ledger = Ledger(budget=18.0)
    for _ in range(2):
        ledger.charge(None, 0.2)
    assert not ledger.format_errors_exhausted()

    ledger.charge(None, 0.2)

    assert ledger.format_errors_exhausted()


def test_a_valid_action_resets_the_format_error_streak() -> None:
    ledger = Ledger(budget=18.0)
    ledger.charge(None, 0.2)
    ledger.charge(None, 0.2)
    ledger.charge("get_schema", 1)
    ledger.charge(None, 0.2)

    assert ledger.format_error_streak == 1
    assert ledger.malformed == 3
    assert Ledger.from_dict(ledger.to_dict()).format_error_streak == 1


def test_largest_prompt_is_kept_per_role_and_reported_for_the_run() -> None:
    first, second = Ledger(budget=18), Ledger(budget=18)
    for tokens in (2500, 9000, 4000):
        first.record_call("agent", {"prompt_tokens": tokens, "completion_tokens": 10}, 1.0)
    second.record_call("agent", {"prompt_tokens": 23000, "completion_tokens": 10}, 1.0)
    second.record_call("simulator", {"prompt_tokens": 3000, "completion_tokens": 10}, 1.0)

    assert (first.agent.peak_input_tokens, first.agent.input_tokens) == (9000, 15500)
    summary = summarize([first, second])
    assert summary["agent"]["peak_input_tokens"] == 23000
    assert summary["simulator"]["peak_input_tokens"] == 3000


def test_ledger_saved_before_the_largest_prompt_was_recorded_still_loads() -> None:
    saved = Ledger(budget=18).to_dict()
    del saved["agent"]["peak_input_tokens"]

    assert Ledger.from_dict(saved).agent.peak_input_tokens == 0
