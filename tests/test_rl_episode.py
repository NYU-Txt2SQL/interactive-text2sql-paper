"""Check the training episode on the toy task and against the batch runner, turn by turn."""

import json
import re
import subprocess
import sys
from argparse import Namespace
from importlib import import_module

import pytest

from interactive_text2sql.ledger import CONTEXT_OVERFLOW
from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent
from interactive_text2sql.rl import toy
from interactive_text2sql.rl.episode import Episode

PACKAGE = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
runner = import_module(f"{PACKAGE}.main")
rules = import_module(f"{PACKAGE}.action_rules")
handler = import_module(f"{PACKAGE}.action_handler_sqlite")
api = import_module(f"{mini_interact_agent.__name__}.src.llm_utils.call_api_batch")

WRONG_SQL = "SELECT name FROM customers WHERE customer_id < 0"
SCHEMA = toy.reply("Look at the tables.", "Environment", "get_schema()")
ASK = toy.reply("Loyal is undefined.", "User", "ask('What makes someone a loyal customer?')")
SUBMIT = toy.reply("Submit it.", "User", f'submit("{toy.REFERENCE_SQL}")')
WRONG = toy.reply("Submit it.", "User", f'submit("{WRONG_SQL}")')
MISROUTED = toy.reply("Submit it.", "Environment", f'submit("{toy.REFERENCE_SQL}")')
UNCLOSED_ASK = toy.reply("Ask.", "User", "ask(What makes someone a loyal customer?")
UNCLOSED_SUBMIT = toy.reply("Submit it.", "User", 'submit("SELECT 1')
NO_ACTION = "I think the answer is Ada and Dev."
# Each case is the agent's replies, the patience budget and the turn limit
RUNS = {
    "nine_actions": (toy.NINE_ACTION_REPLIES, 0, 60),
    "format_errors_then_a_second_submission": (
        [
            MISROUTED,
            SCHEMA,
            UNCLOSED_ASK,
            toy.reply("Think.", "User", "think()"),
            toy.reply("Ties?", "User", "ask('How should ties be ordered?')"),
            SCHEMA + "\n\nObservation: CREATE TABLE made_up (x INTEGER);",
            WRONG,
            SUBMIT,
        ],
        6,
        60,
    ),
    "three_format_errors_in_a_row": ([NO_ACTION] * 3 + [SUBMIT], 0, 60),
    "two_failed_submissions": ([WRONG, WRONG, SUBMIT], 6, 60),
    "budget_gone_without_a_submission": ([ASK] * 5 + [SCHEMA, SUBMIT], 0, 60),
    "submission_forced_by_an_empty_budget": ([ASK] * 5 + [SUBMIT], 0, 60),
    "misrouted_submission_after_the_budget_is_gone": ([ASK] * 5 + [MISROUTED], 0, 60),
    "unreadable_submission_after_the_budget_is_gone": ([ASK] * 5 + [UNCLOSED_SUBMIT], 0, 60),
    "turn_limit": ([SCHEMA] * 3, 0, 2),
}
# What a run leaves behind, apart from timings and model usage, which the two loops measure apart
RECORDED = (
    "current_prompt",
    "interaction_history",
    "current_turn",
    "remaining_budget",
    "total_budget",
    "force_submit",
    "task_finished",
    "phase1_completed",
    "last_agent_response",
    "parsed_thought",
    "parsed_action_object",
    "parsed_action",
    "last_observation",
    "last_user_response",
)
MEASURED = ("agent", "simulator", "action_seconds", "wall_seconds")


@pytest.fixture
def root(tmp_path):
    """Write the toy task's files, and close its database connection afterwards."""
    toy.build(tmp_path)
    yield tmp_path
    handler.close_db_connection(str(tmp_path / toy.DATABASE / f"{toy.DATABASE}.sqlite"))


def play(root, replies, patience=0, max_turns=60) -> Episode:
    """Return the episode after it has taken the replies, stopping when the task ends."""
    episode = Episode.start(toy.TASK, root, toy.answer, patience, max_turns)
    for reply in replies:
        if episode.done:
            break
        episode.step(reply)
    return episode


def record(status: dict, ledger: dict) -> dict:
    """Return the fields of a finished task that both loops must agree on."""
    kept = {name: status[name] for name in RECORDED}
    kept["ledger"] = {name: value for name, value in ledger.items() if name not in MEASURED}
    return json.loads(json.dumps(kept))


def batch_runner_record(
    root,
    replies,
    patience,
    max_turns,
    monkeypatch,
    decoder=None,
    context_mode="transcript",
    prompts=None,
) -> dict:
    """Run the real batch runner on the toy task with scripted model replies.

    `decoder` replaces the simulated user's answer, given the output path and the question, and
    with it the whole saved record is returned. A `prompts` list receives each prompt the runner
    sends the agent.
    """
    replies = iter(replies)
    questions = []

    def scripted_api(prompt_list, model_name, data_list, output_path, stop=None, **_):
        if "user_encoder" in output_path:
            response = "<s>unlabeled</s>"
        elif "user_decoder" in output_path:
            response = (decoder or (lambda _, q: toy.answer(q, toy.TASK)))(
                output_path, questions[-1]
            )
        else:
            if prompts is not None:
                prompts.extend(prompt_list)
            # A model server applies the stop sequences before the runner sees the reply
            response = api.cut_at_stop(next(replies), stop)
            asked = re.search(r"ask\((.*)\)", runner.parse_agent_response(response)[2], re.DOTALL)
            if asked:
                questions.append(asked.group(1).strip().strip("'\""))
        with open(output_path, "w") as file:
            for item in data_list:
                file.write(json.dumps({"id": item["id"], "response": response}) + "\n")

    monkeypatch.setattr(runner, "collect_response_from_api", scripted_api)
    results = root / "run" / "results.jsonl"
    runner.run_batch_evaluation(
        Namespace(
            data_path=str(root / toy.TASKS_FILE),
            output_path=str(results),
            agent_output_path=None,
            user_output_path=None,
            agent_model="scripted",
            user_model="scripted",
            user_sim_mode="encoder_decoder",
            user_sim_prompt_version="v2",
            user_patience_budget=patience,
            max_turns=max_turns,
            agent_max_tokens=512,
            user_max_tokens=512,
            num_threads=1,
            user_num_threads=1,
            fail_on_api_error=True,
            start_index=0,
            start_actual_index=0,
            limit=None,
            resume=False,
            debug=False,
            mini_interact=True,
            verbose=False,
            log_level="WARNING",
            context_mode=context_mode,
        )
    )
    saved = json.loads(results.read_text().splitlines()[0])
    return saved if decoder else record(saved, saved["ledger"])


def test_scripted_agent_calls_all_nine_actions_and_the_reward_keeps_every_charge(root) -> None:
    episode = play(root, toy.NINE_ACTION_REPLIES)
    ledger = episode.ledger
    spent = sum(rules.ACTION_COSTS.values()) + rules.ACTION_COSTS["ask"] + rules.WRONG_FORMAT_COST

    assert len(rules.ACTION_COSTS) == 9
    assert set(ledger.actions) == set(rules.ACTION_COSTS)
    assert (ledger.questions, ledger.malformed, ledger.submissions) == (2, 1, 1)
    assert episode.done and ledger.passed
    # The final submission overspends the budget of 10, and the reply with no action costs 0.2
    assert ledger.cost == pytest.approx(spent) == pytest.approx(12.7)
    assert (ledger.budget, ledger.remaining) == (10, pytest.approx(-2.7))
    assert episode.reward() == ledger.reward() == pytest.approx(1 - 0.25 * 12.7 / 10)


@pytest.mark.parametrize("name", RUNS)
def test_episode_and_batch_runner_leave_the_same_record(name, root, monkeypatch) -> None:
    replies, patience, max_turns = RUNS[name]

    episode = play(root, replies, patience, max_turns)
    trained = record(vars(episode.status), episode.ledger.to_dict())
    evaluated = batch_runner_record(root, replies, patience, max_turns, monkeypatch)

    assert trained == evaluated
    assert episode.done


@pytest.mark.parametrize(
    ("name", "ended_by", "passed", "cost"),
    [
        # Three format errors at 0.2, two lookups, one question and two submissions
        ("format_errors_then_a_second_submission", None, True, 10.6),
        ("three_format_errors_in_a_row", rules.FORMAT_ERRORS, False, 0.6),
        ("two_failed_submissions", None, False, 6),
        ("budget_gone_without_a_submission", rules.BUDGET_DEPLETED, False, 10),
        ("submission_forced_by_an_empty_budget", None, True, 13),
        ("misrouted_submission_after_the_budget_is_gone", rules.BUDGET_DEPLETED, False, 10),
        ("unreadable_submission_after_the_budget_is_gone", rules.BUDGET_DEPLETED, False, 10),
        ("turn_limit", rules.TURN_LIMIT, False, 2),
    ],
)
def test_each_way_a_task_ends_is_charged_and_rewarded(name, ended_by, passed, cost, root) -> None:
    replies, patience, max_turns = RUNS[name]

    ledger = play(root, replies, patience, max_turns).ledger

    assert (ledger.ended_by, ledger.passed) == (ended_by, passed)
    assert ledger.cost == pytest.approx(cost)
    assert ledger.reward() == pytest.approx(float(passed) - 0.25 * cost / ledger.budget)


@pytest.mark.parametrize("context_mode", ["compact", "transcript"])
def test_each_turn_prompt_is_the_one_the_batch_runner_sends(context_mode, root, monkeypatch):
    replies = [SCHEMA, ASK, WRONG, SUBMIT]
    sent: list[str] = []
    batch_runner_record(root, replies, 6, 60, monkeypatch, context_mode=context_mode, prompts=sent)

    episode = Episode.start(toy.TASK, root, toy.answer, 6, context_mode=context_mode)
    rebuilt = []
    for reply in replies:
        rebuilt.append(episode.prompt())
        episode.step(reply)

    # GRPO sends each of these prompts as the turn's only user message (tests/test_rl_agent_loop.py)
    assert len(sent) == len(replies)
    assert rebuilt == sent
    assert "Remaining budget: 15.0/16.0" in rebuilt[1]


def test_reply_is_cut_where_the_batch_runner_stops_generation(root) -> None:
    episode = play(root, [SCHEMA + "\n\nObservation: CREATE TABLE made_up (x INTEGER);"])

    assert "made_up" not in episode.status.last_agent_response
    assert "made_up" not in episode.prompt()
    assert "CREATE TABLE customers" in episode.status.last_observation


def test_context_overflow_ends_the_task_as_a_scored_failure(root) -> None:
    episode = play(root, [SCHEMA])

    episode.overflow()

    assert episode.done
    assert episode.ledger.ended_by == CONTEXT_OVERFLOW
    assert not episode.ledger.infrastructure_failure
    assert episode.reward() == pytest.approx(-0.25 * 1 / 10)


def test_scripted_user_answers_only_the_fact_a_question_names() -> None:
    assert toy.answer("What makes someone a loyal customer?", toy.TASK).endswith("gold tier.")
    assert toy.answer("Which orders count as placed RECENTLY?", toy.TASK).endswith("in 2025.")
    assert toy.answer("How should ties be ordered?", toy.TASK) == toy.UNKNOWN_QUESTION


def test_dataset_rows_start_the_episode_they_show_as_the_prompt(root) -> None:
    row = toy.dataset_rows(root, rows=2, patience=4)[1]
    info = row["extra_info"]

    episode = Episode.start(json.loads(info["task"]), info["data_root"], toy.answer, 4)

    assert row["prompt"] == [{"role": "user", "content": episode.prompt()}]
    assert (info["index"], info["patience"], episode.ledger.budget) == (1, 4, 14)
    assert toy.TASK["amb_user_query"] in episode.prompt()


def test_toy_command_writes_a_task_file_the_harness_can_read(tmp_path) -> None:
    assert toy.main([str(tmp_path)]) == 0

    assert json.loads((tmp_path / toy.TASKS_FILE).read_text()) == toy.TASK
    for suffix in (".sqlite", "_schema.txt", "_column_meaning_base.json", "_kb.jsonl"):
        assert (tmp_path / toy.DATABASE / f"{toy.DATABASE}{suffix}").is_file()


def test_episode_needs_only_sqlglot_beyond_the_standard_library() -> None:
    # The training environment has verl's packages and sqlglot, not the project's model clients
    # Modules present before the import are left out, because the environment preloads some
    listing = (
        "import sys; before = set(sys.modules);"
        "import interactive_text2sql.rl.episode, interactive_text2sql.rl.toy;"
        "names = {name.split('.')[0] for name in set(sys.modules) - before};"
        "print(sorted(n for n in names - set(sys.stdlib_module_names) if not n.startswith('_')))"
    )

    result = subprocess.run([sys.executable, "-c", listing], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['interactive_text2sql', 'sqlglot']"


ASK_THEN_SUBMIT = [
    toy.reply("Ask.", "User", "ask('What does loyal mean?')"),
    toy.reply("Submit.", "User", "submit('SELECT 1')"),
    toy.reply("Submit again.", "User", "submit('SELECT 2')"),
]


@pytest.mark.parametrize(
    ("retry_reply", "expected"),
    [
        ("<s>Gold tier members.</s>", "Gold tier members."),
        ('<s>labeled("loyal")</s>', "out of scope"),
    ],
)
def test_runner_asks_again_when_the_simulator_echoes_its_action(
    retry_reply, expected, root, monkeypatch
) -> None:
    def decoder(output_path, question):
        return retry_reply if "retry" in output_path else '<s>labeled("loyal")</s>'

    saved = batch_runner_record(root, ASK_THEN_SUBMIT, 6, 60, monkeypatch, decoder=decoder)
    answer = next(t for t in saved["interaction_history"] if t["action"].startswith("ask("))

    assert expected in answer["observation"]
    assert "labeled(" not in answer["observation"]
