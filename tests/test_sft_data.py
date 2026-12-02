import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from interactive_text2sql import sft_data
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.context import (  # noqa: E501
    build_prompt,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    build_initial_agent_prompt,
    guidance_block,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E501
    SampleStatus,
)

GUIDANCE = sft_data.GUIDANCE_FILE.read_text(encoding="utf-8")


def task(instance_id="toy_1", terms=("big orders",)):
    return {
        "instance_id": instance_id,
        "selected_database": "toy",
        "amb_user_query": "How many big orders are there?",
        "user_query_ambiguity": {"critical_ambiguity": [], "non_critical_ambiguity": []},
        "knowledge_ambiguity": [
            {"term": t, "fact": f"{t} refers to amount > 100", "sql_snippet": "amount > 100"}
            for t in terms
        ],
    }


def turn(number, action, obj="Environment", observation="ok"):
    return {
        "turn": number,
        "phase": 1,
        "thought": f"Step {number}.",
        "interaction_object": obj,
        "action": action,
        "observation": observation,
    }


def record(actions, passed=True, idx=0, ended_by=None, terms=("big orders",), instance_id=None):
    history = [
        turn(i + 1, a, "User" if a.startswith(("ask(", "submit(")) else "Environment")
        for i, a in enumerate(actions)
    ]
    data = task(instance_id or f"toy_{idx}", terms)
    return {
        "idx": idx,
        "original_data": data,
        "interaction_history": history,
        "total_budget": 6 + 2 * len(terms) + 6,
        "task_finished": True,
        "context_mode": "compact",
        "reply_token_limit": 4096,
        "ledger": {
            "passed": passed,
            "ended_by": ended_by,
            "infrastructure_failure": False,
            "malformed": 0,
        },
    }


def raw_rows(rec, guidance=""):
    """Return the agent rows the runner would have written for a record, turn by turn."""
    status = SampleStatus(
        idx=rec["idx"],
        original_data=rec["original_data"],
        remaining_budget=rec["total_budget"],
        total_budget=rec["total_budget"],
    )
    budget = {"total_budget": rec["total_budget"]}
    first = build_initial_agent_prompt(
        status, budget, "mini_interact", "compact", guidance=guidance
    )
    rec["current_prompt"] = first
    rows = {}
    for number, step in enumerate(rec["interaction_history"], start=1):
        reply = (
            f"<thought>\n{step['thought']}\n</thought>\n"
            f"<interaction_object>{step['interaction_object']}</interaction_object>\n"
            f"<action>{step['action']}"
        )
        rows[number] = {
            "id": rec["idx"],
            "prompt": build_prompt(first, rec["interaction_history"][: number - 1], "compact"),
            "response": reply,
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "error": False,
        }
    return rows


@pytest.mark.parametrize(
    "action",
    [
        "submit('SELECT * FROM t WHERE name = '\"'\"'x'\"'\"'')",
        "submit('SELECT * FROM t WHERE name = '\\''x'\\''')",
        "submit('SELECT * FROM t WHERE name = \\'x\\'')",
        "submit('SELECT * FROM t WHERE name = ''x''')",
        "submit('SELECT * FROM t WHERE name = '\"x\"'')",
    ],
)
def test_escaped_quote_forms_are_found_in_submit(action):
    assert sft_data.escaped_submit(action)


def test_plain_quotes_and_other_actions_are_not_escaped():
    assert not sft_data.escaped_submit("submit(\"SELECT * FROM t WHERE name = 'x'\")")
    assert not sft_data.escaped_submit("execute('SELECT * FROM t WHERE name = \\'x\\'')")


def test_hidden_task_that_asked_before_submitting_is_ideal():
    rec = record(["get_schema()", "ask('What are big orders?')", "submit('SELECT 1')"])
    assert sft_data.check_run(rec).tiers == ["plain", "ideal"]


def test_hidden_task_that_looked_the_term_up_by_name_is_ideal():
    rec = record(["get_knowledge_definition('Big Orders')", "submit('SELECT 1')"])
    check = sft_data.check_run(rec)
    assert check.looked_up_hidden and "ideal" in check.tiers


def test_hidden_task_without_asking_or_lookup_is_only_plain():
    rec = record(["get_schema()", "get_knowledge_definition('orders')", "submit('SELECT 1')"])
    assert sft_data.check_run(rec).tiers == ["plain"]


def test_asking_after_the_first_submission_does_not_count_on_a_hidden_task():
    rec = record(["submit('SELECT 0')", "ask('What are big orders?')", "submit('SELECT 1')"])
    assert sft_data.check_run(rec).tiers == ["plain"]


def test_control_task_is_ideal_only_without_any_question():
    quiet = record(["get_schema()", "submit('SELECT 1')"], terms=())
    asked = record(["submit('SELECT 0')", "ask('Which year?')", "submit('SELECT 1')"], terms=())
    assert sft_data.check_run(quiet).tiers == ["plain", "ideal"]
    assert sft_data.check_run(asked).tiers == ["plain"]


@pytest.mark.parametrize(
    "rec",
    [
        record(["ask('What are big orders?')", "submit('SELECT ''x''')"]),
        record(["ask('What are big orders?')", "submit('SELECT 1')"], passed=False),
        record(["ask('What are big orders?')", "submit('SELECT 1')"], ended_by="format_errors"),
    ],
)
def test_escapes_failures_and_format_error_endings_are_in_no_tier(rec):
    assert sft_data.check_run(rec).tiers == []


def test_guidance_is_found_whether_it_is_the_package_text_or_another():
    rec = record(["submit('SELECT 1')"])
    student = sft_data.student_first_prompt(rec)
    raw_rows(rec, GUIDANCE)
    found_package = sft_data.guidance_in(rec["current_prompt"], student)
    for text in (GUIDANCE, "Ask before you guess."):
        raw_rows(rec, text)
        teacher = rec["current_prompt"]
        found = sft_data.guidance_in(teacher, student)
        assert teacher.replace(found, "", 1) == student
    # The package's own guidance is matched exactly, not through the generic comparison
    assert found_package == guidance_block(GUIDANCE)
    assert sft_data.guidance_in(student, student) == ""
    assert sft_data.guidance_in(student.replace("SQLite", "Postgres"), student) is None


def test_reply_gets_its_closing_tag_and_loses_run_on_text():
    row = {
        "response": "<thought>x</thought>\n<action>get_schema()</action>\nObservation: made up",
        "token_usage": {"completion_tokens": 30},
    }
    assert sft_data.target_reply(row, 4096).endswith("<action>get_schema()</action>")
    row = {"response": "<thought>x</thought>\n<action>get_schema()", "token_usage": {}}
    assert sft_data.target_reply(row, 4096).endswith("get_schema()</action>")
    # A reply cut at the token limit is left as it is, as the runner leaves it
    cut = {
        "response": "<thought>x</thought>\n<action>exec",
        "token_usage": {"completion_tokens": 9},
    }
    assert sft_data.target_reply(cut, 9).endswith("<action>exec")


def test_examples_reproduce_the_student_prompts_without_guidance():
    rec = record(["get_schema()", "ask('What are big orders?')", "submit('SELECT 1')"])
    rows = raw_rows(rec, GUIDANCE)
    made = sft_data.run_examples(rec, rows, Path("run"), 6)
    assert made.problem is None and made.guidance_removed
    assert [e["turn"] for e in made.examples] == [1, 2, 3]
    student = sft_data.student_first_prompt(rec)
    for number, example in enumerate(made.examples, start=1):
        user, assistant = example["messages"]
        assert user["role"] == "user" and assistant["role"] == "assistant"
        assert user["content"] == build_prompt(
            student, rec["interaction_history"][: number - 1], "compact"
        )
        assert "Working habits" not in user["content"]
        assert assistant["content"].endswith("</action>")
    assert made.examples[0]["hidden"] and made.examples[0]["patience"] == 6


def test_a_prompt_that_differs_from_the_rebuild_drops_the_run():
    rec = record(["get_schema()", "submit('SELECT 1')"])
    rows = raw_rows(rec)
    rows[2]["prompt"] += "extra"
    assert sft_data.run_examples(rec, rows, Path("run"), 6).problem is not None
    del rows[2]
    assert sft_data.run_examples(rec, rows, Path("run"), 6).problem is not None


def test_turn_without_a_finished_action_is_left_out():
    rec = record(["get_schema()", "submit('SELECT 1')"])
    rows = raw_rows(rec)
    rows[1]["response"] = "<thought>I am not sure.</thought>"
    made = sft_data.run_examples(rec, rows, Path("run"), 6)
    assert [e["turn"] for e in made.examples] == [2] and made.skipped_turns == 1


def test_split_keeps_tasks_whole_and_is_reproducible():
    tasks = {f"t{i}" for i in range(100)}
    first = sft_data.split_tasks(tasks)
    assert len(first) == 5 and first == sft_data.split_tasks(set(sorted(tasks, reverse=True)))
    assert len(sft_data.split_tasks({"a", "b"})) == 1
    assert sft_data.split_tasks({"a"}) == set()


class FakeClient:
    """Answer every judge request with one fixed verdict and count the requests."""

    def __init__(self, verdict):
        self.calls = 0
        reply = json.dumps({"targets_hidden_fact": verdict, "evidence": "", "reason": "r"})
        message = SimpleNamespace(content=f"Here: {reply}")
        completion = SimpleNamespace(choices=[SimpleNamespace(message=message)], model="m")
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.completion = completion

    def create(self, **kwargs):
        self.calls += 1
        assert kwargs["extra_body"] == {"reasoning_effort": "none", "temperature": 0.0}
        return self.completion


def test_judge_caches_verdicts_and_skips_runs_with_nothing_to_judge(tmp_path):
    asked = record(["ask('What are big orders?')", "submit('SELECT 1')"], idx=1)
    silent = record(["submit('SELECT 1')"], idx=2)
    client = FakeClient(True)
    judge = sft_data.Judge(tmp_path / "cache.jsonl", client=client)
    verdicts = judge.judge_all([asked, silent])
    assert verdicts["toy_1"]["targets_hidden_fact"] is True
    assert verdicts["toy_2"] is sft_data.NO_ACTIONS and client.calls == 1
    again = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient(False))
    assert again.judge_all([asked])["toy_1"]["targets_hidden_fact"] is True
    assert again.client.calls == 0


def test_judge_prompt_names_the_fact_and_the_actions_before_submission():
    rec = record(["ask('What are big orders?')", "submit('SELECT 1')", "ask('Later?')"])
    prompt = sft_data.judge_prompt(rec)
    assert "big orders -> big orders refers to amount > 100" in prompt
    assert "ask('What are big orders?')" in prompt and "Later?" not in prompt


def test_unreadable_verdict_is_none():
    assert sft_data.parse_verdict("no json here")["targets_hidden_fact"] is None


def write_run(folder, records, guidance=""):
    folder.mkdir()
    turns = {}
    for rec in records:
        for number, row in raw_rows(rec, guidance).items():
            turns.setdefault(number, []).append(row)
    with open(folder / "results.jsonl", "w") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
        handle.write('{"broken')
    for number, rows in turns.items():
        with open(folder / f"results.jsonl.agent_raw_turn_{number}.jsonl", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    (folder / "experiment.log").write_text("... - WARNING - User patience budget: 14\n")


def test_build_judges_drops_rejected_runs_and_writes_split_and_report(tmp_path):
    asked = record(["ask('Which rows?')", "submit('SELECT 1')"], idx=0)
    looked = record(["get_knowledge_definition('big orders')", "submit('SELECT 1')"], idx=1)
    control = record(["get_schema()", "submit('SELECT 1')"], idx=2, terms=())
    guessed = record(["submit('SELECT 1')"], idx=3)
    unfinished = record(["get_schema()"], idx=4)
    unfinished["task_finished"] = False
    write_run(tmp_path / "p14", [asked, looked, control, guessed, unfinished], GUIDANCE)

    judge = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient(False))
    result = sft_data.build([tmp_path / "p14"], "ideal", judge)
    # The judge rejects both, but a lookup by name keeps its run
    assert {c.task_id for _, c, _, _ in result.kept} == {"toy_1", "toy_2"}
    assert result.unfinished == 1 and result.broken_lines == 1 and result.guidance_runs == 2
    assert {e["patience"] for e in result.examples} == {14}
    assert all(e["judge"] is None for e in result.examples if not e["hidden"])

    out = tmp_path / "sft" / "ideal.jsonl"
    train, validation = sft_data.write_outputs(result, out)
    train_path, val_path = sft_data.split_paths(out)
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(written) == len(result.examples)
    assert set(written[0]) >= {"messages", "task_id", "turn", "patience", "hidden", "run_dir"}
    split = [
        json.loads(line) for p in (train_path, val_path) for line in p.read_text().splitlines()
    ]
    assert len(split) == len(written) and len(validation) == 1
    text = sft_data.report(result, train, validation)
    assert "## Judge" in text and "| 14 | hidden fact | 3 |" in text


def test_command_line_writes_examples_and_report(tmp_path):
    write_run(tmp_path / "run", [record(["ask('What are big orders?')", "submit('SELECT 1')"])])
    out = tmp_path / "out" / "ideal.jsonl"
    code = sft_data.main(
        ["build", str(tmp_path / "run"), "--out", str(out), "--report", str(tmp_path / "r.md")]
    )
    assert code == 0 and out.exists() and (tmp_path / "r.md").exists()
    assert sft_data.split_paths(out)[0].exists()


def test_patience_comes_from_the_budget_when_the_log_is_missing(tmp_path):
    assert sft_data.budget_patience(record(["submit('SELECT 1')"], terms=("a", "b"))) == 6
    assert sft_data.logged_patience(tmp_path) is None


def test_unreadable_verdict_is_retried_and_keeps_the_run_out(tmp_path):
    asked = record(["ask('Which rows?')", "submit('SELECT 1')"], idx=0)
    write_run(tmp_path / "p14", [asked], GUIDANCE)
    judge = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient("maybe"))
    result = sft_data.build([tmp_path / "p14"], "ideal", judge)
    assert result.kept == [] and result.problems["judge verdict unreadable"] == 1
    assert not (tmp_path / "cache.jsonl").exists()
    retry = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient(True))
    assert len(sft_data.build([tmp_path / "p14"], "ideal", retry).kept) == 1
    assert retry.client.calls == 1


def test_same_task_in_two_folders_keeps_its_own_verdict(tmp_path):
    asked = record(["ask('Which rows?')", "submit('SELECT 1')"], idx=0)
    silent = record(["submit('SELECT 1')"], idx=0)
    write_run(tmp_path / "p6", [asked], GUIDANCE)
    write_run(tmp_path / "p14", [silent], GUIDANCE)
    judge = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient(True))
    result = sft_data.build([tmp_path / "p6", tmp_path / "p14"], "plain", judge)
    by_folder = {Path(run_dir).name: v for (run_dir, _), v in result.verdicts.items()}
    assert by_folder["p6"]["targets_hidden_fact"] is True
    assert by_folder["p14"] is sft_data.NO_ACTIONS


def test_same_task_asked_differently_in_two_folders_gets_two_verdicts(tmp_path):
    a = record(["ask('Which rows?')", "submit('SELECT 1')"], idx=0)
    b = record(["ask('What does it mean?')", "submit('SELECT 1')"], idx=0)
    write_run(tmp_path / "p6", [a], GUIDANCE)
    write_run(tmp_path / "p14", [b], GUIDANCE)
    judge = sft_data.Judge(tmp_path / "cache.jsonl", client=FakeClient(True))
    result = sft_data.build([tmp_path / "p6", tmp_path / "p14"], "ideal", judge)
    assert len(result.kept) == 2 and judge.client.calls == 2
