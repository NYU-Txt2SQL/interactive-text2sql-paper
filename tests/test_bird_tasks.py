"""Check the BIRD task generator on small made-up examples, with no benchmark data."""

import json
import sqlite3

import pytest

from interactive_text2sql import template_simulator
from interactive_text2sql.bird_tasks import (
    build_task,
    build_tasks,
    fact_entry,
    is_control,
    knowledge_bases,
    main,
    prune,
    sample,
    split_facts,
    subset_indices,
    summary,
    write_knowledge,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact import (  # noqa: E501
    action_handler_sqlite,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.action_rules import (  # noqa: E501
    calculate_initial_budget,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E501
    SampleStatus,
)

KNOWLEDGE_VISIBLE_FIELDS = action_handler_sqlite.KNOWLEDGE_VISIBLE_FIELDS

EXAMPLE = {
    "db_id": "school",
    "question": "How many adults study  math?",
    "evidence": "adults refers to age > 18; math refers to subject = 'math; algebra';",
    "SQL": "SELECT COUNT(*) FROM students WHERE age > 18 AND subject = 'math; algebra'",
}


def test_split_facts_splits_bundled_hints_and_keeps_quoted_semicolons():
    assert split_facts(EXAMPLE["evidence"]) == [
        "adults refers to age > 18",
        "math refers to subject = 'math; algebra'",
    ]


def test_split_facts_drops_empty_and_duplicate_hints():
    assert split_facts("") == []
    assert split_facts("a refers to b;; A refers to b ;\n") == ["a refers to b"]


def test_split_facts_handles_full_width_semicolons_and_stray_apostrophes():
    assert split_facts("a refers to b；c refers to d") == ["a refers to b", "c refers to d"]
    assert split_facts("horror' is a category; x refers to y") == [
        "horror' is a category",
        "x refers to y",
    ]


def test_fact_entry_puts_plain_language_first_when_a_hint_is_backwards():
    entry = fact_entry("stars = 5 means great experience", "Which shops gave a great experience?")
    assert entry["term"] == "great experience"
    assert entry["sql_snippet"] == "stars = 5"
    assert entry["term_in_question"] is True


def test_fact_entry_reads_is_the_hints_and_flags_unused_terms():
    entry = fact_entry("'Zurich, ETH' is the Affiliation", "Which papers came from Zurich, ETH?")
    assert entry["term"] == "'Zurich, ETH'"
    assert entry["term_in_question"] is True
    assert fact_entry("short tip refers to x = 1", "How many tips?")["term_in_question"] is False


def test_fact_entry_names_the_term_the_user_would_use():
    entry = fact_entry("adults refers to age > 18")
    assert entry["term"] == "adults"
    assert entry["sql_snippet"] == "age > 18"
    unnamed = fact_entry("use the latest year")
    assert unnamed["term"] == unnamed["sql_snippet"] == "use the latest year"


def test_task_holds_evidence_back_from_the_question():
    task = build_task(0, EXAMPLE, control=False)
    assert task["amb_user_query"] == "How many adults study math?"
    facts = task["knowledge_ambiguity"]
    # The question names both hints, and the hash picks "adults" to hide; "math" stays visible
    assert [f["term"] for f in facts] == ["adults"]
    assert [f["deleted_knowledge"] for f in facts] == [0]
    assert task["visible_knowledge"] == [1]
    assert task["user_query_ambiguity"]["critical_ambiguity"] == []
    assert "age > 18" not in task["amb_user_query"]
    assert task["sol_sql"] == [EXAMPLE["SQL"]]
    assert task["control"] is False


def test_control_states_its_evidence_and_has_nothing_to_ask():
    task = build_task(0, EXAMPLE, control=True)
    assert task["knowledge_ambiguity"] == []
    assert task["visible_knowledge"] == [0, 1]
    assert "adults refers to age > 18" in task["amb_user_query"]
    assert task["control"] is True


SCHOOL = [
    {
        "db_id": "school",
        "question": "How many adults study math?",
        "evidence": "adults refers to age > 18; math refers to subject = 'math'; "
        "class refers to class_name",
        "SQL": "SELECT 1",
    },
    {
        "db_id": "school",
        "question": "List the grown-ups.",
        "evidence": "grown-ups refers to age > 18; adults refers to age >= 18",
        "SQL": "SELECT 2",
    },
    {
        "db_id": "school",
        "question": "Which adult students joined the math club?",
        "evidence": "adult students refers to age > 18; Adults refers to age > 18.",
        "SQL": "SELECT 3",
    },
    {
        "db_id": "school",
        "question": "Name each club.",
        "evidence": "club refers to class_name; adults refers to age > 18; "
        "adult share = DIVIDE(SUM(age>18), COUNT(id))",
        "SQL": "SELECT 4",
    },
    {"db_id": "shop", "question": "How many shops?", "evidence": "", "SQL": "SELECT 5"},
]


def test_each_database_gets_one_entry_per_distinct_hint_in_mini_interact_s_format():
    bases = knowledge_bases(SCHOOL)

    assert set(bases) == {"school", "shop"} and bases["shop"].entries == []
    entries = bases["school"].entries
    assert [e["description"] for e in entries] == [
        "adults refers to age > 18",
        "math refers to subject = 'math'",
        "class refers to class_name",
        "grown-ups refers to age > 18",
        "adults refers to age >= 18",
        "adult students refers to age > 18",
        "club refers to class_name",
        "adult share = DIVIDE(SUM(age>18), COUNT(id))",
    ]
    assert [e["id"] for e in entries] == list(range(8))
    assert entries[0] == {
        "id": 0,
        "knowledge": "adults",
        "description": "adults refers to age > 18",
        "definition": "age > 18",
        "type": "evidence_hint",
        "children_knowledge": -1,
    }
    # The runner keys entries by name, so a second hint for one term needs its own name
    assert entries[4]["knowledge"] == "adults (2)"
    assert all(set(KNOWLEDGE_VISIBLE_FIELDS) <= set(e) for e in entries)


def test_one_named_hint_is_hidden_and_the_others_stay_visible():
    tasks = build_tasks(SCHOOL, share=0.0)
    first = tasks[0]

    assert [a["term"] for a in first["knowledge_ambiguity"]] == ["adults"]
    # "math" is named but not picked, and "class" is not in the question, so both stay visible
    assert first["visible_knowledge"] == [1, 2]
    assert tasks[4]["knowledge_ambiguity"] == [] and tasks[4]["control"]


def test_a_hidden_hint_is_hidden_in_every_wording_another_question_used():
    tasks = build_tasks(SCHOOL, share=0.0)
    (adults,) = tasks[0]["knowledge_ambiguity"]

    assert adults["deleted_knowledge"] == 0
    # Same term (4), the same condition (3, 5), the whole text (5) and a formula on the condition
    # written without spaces (7)
    assert adults["deleted_related"] == [3, 4, 5, 7]
    # A different value for one column, and a column mapping, state other facts
    assert 1 not in adults["deleted_related"] and 2 not in adults["deleted_related"]
    # "Adults" is not named in the third question, but it states the hidden fact, so hiding
    # "adult students" deletes it, and the user holds it so the agent can still ask for it
    third = tasks[2]
    assert [a["term"] for a in third["knowledge_ambiguity"]] == ["adult students", "Adults"]
    assert third["visible_knowledge"] == []


def test_budget_counts_only_the_named_hints():
    named, controls = build_tasks(SCHOOL, share=0.0)[0], build_tasks(SCHOOL, share=1.0)[0]

    assert calculate_initial_budget(named, 6)[0] == 3 + 3 + 2 * 1 + 6
    assert calculate_initial_budget(controls, 6)[0] == 3 + 3 + 6


def test_template_simulator_answers_a_hidden_hint_with_its_text():
    task = build_tasks(SCHOOL, share=0.0)[0]

    reply = template_simulator.answer("Which age counts as adults?", task)

    assert reply == 'About "adults": Adults refers to age > 18.'


def make_layout(root, tasks, bases):
    for db in bases:
        folder = root / db
        folder.mkdir(parents=True)
        sqlite3.connect(folder / f"{db}.sqlite").close()
        (folder / f"{db}_schema.txt").write_text("CREATE TABLE t (x INTEGER);")
        (folder / f"{db}_column_meaning_base.json").write_text("{}")
    write_knowledge(bases, root)


def test_the_runner_hides_every_wording_of_a_task_s_hidden_hint(tmp_path):
    # The runner caches knowledge by database name, so this test uses a name no other test does
    examples = [dict(e, db_id="kb_hiding_school") for e in SCHOOL[:4]]
    bases = knowledge_bases(examples)
    tasks = build_tasks(examples, share=0.0, bases=bases)
    make_layout(tmp_path, tasks, bases)

    def look(action, task):
        status = SampleStatus(idx=0, original_data=task)
        return action_handler_sqlite.execute_env_action(action, status, str(tmp_path))[0]

    seen = json.loads(look("get_all_knowledge_definitions()", tasks[0]))
    assert [e["id"] for e in seen] == [1, 2, 6]
    assert {"id", "knowledge", "description", "definition"} == set(seen[0])
    hidden = "No definition is available to you"
    assert look("get_knowledge_definition('adults')", tasks[0]).startswith(hidden)
    assert look("get_knowledge_definition('adults (2)')", tasks[0]).startswith(hidden)
    names = look("get_all_external_knowledge_names()", tasks[0])
    assert "grown-ups" not in names and "club" in names
    # Another task that does not name the term can look the same hint up
    assert "age > 18" in look("get_knowledge_definition('adults')", tasks[3])


def test_questions_without_evidence_are_always_controls():
    assert is_control(5, [])
    assert not is_control(5, ["a refers to b"], share=0.0)
    assert is_control(5, ["a refers to b"], share=1.0)


def test_control_share_is_close_to_the_target_and_stable():
    examples = [dict(EXAMPLE, question=f"q{i}") for i in range(2000)]
    first, second = build_tasks(examples), build_tasks(examples)
    assert [t["control"] for t in first] == [t["control"] for t in second]
    assert 0.17 < summary(first)["control_share"] < 0.23


def test_questions_without_evidence_count_toward_the_control_share():
    no_evidence = [dict(EXAMPLE, question=f"e{i}", evidence="") for i in range(200)]
    with_evidence = [dict(EXAMPLE, question=f"q{i}") for i in range(1800)]
    tasks = build_tasks(no_evidence + with_evidence)
    assert all(t["control"] for t in tasks[:200])
    assert 0.17 < summary(tasks)["control_share"] < 0.23


def test_sample_holds_twenty_tasks_with_some_controls():
    tasks = build_tasks([dict(EXAMPLE, question=f"q{i}") for i in range(500)])
    picked = sample(tasks)
    assert len(picked) == 20
    assert 1 <= sum(t["control"] for t in picked) <= 6


FULL = [
    dict(EXAMPLE, question="q0"),
    dict(EXAMPLE, question="q1"),
    dict(EXAMPLE, question="q1"),
    dict(EXAMPLE, question="q1", SQL="SELECT 2"),
    dict(EXAMPLE, question="q4"),
]


def test_a_subset_keeps_each_question_s_number_in_the_full_file():
    subset = [FULL[4], dict(FULL[3]), dict(FULL[1]), dict(FULL[1])]

    assert subset_indices(FULL, subset) == [4, 3, 1, 2]


def test_a_subset_question_missing_from_the_full_file_stops_the_build():
    with pytest.raises(ValueError, match="Line 1"):
        subset_indices(FULL, [dict(EXAMPLE, question="unknown")])


def test_a_subset_build_keeps_numbers_controls_and_the_subset_text(tmp_path):
    full = [dict(EXAMPLE, question=f"q{i}") for i in range(400)]
    subset = [dict(full[i], evidence="minors refers to age < 18") for i in range(399, 0, -3)]
    (tmp_path / "full.json").write_text(json.dumps(full))
    (tmp_path / "subset.jsonl").write_text("".join(json.dumps(e) + "\n" for e in subset))
    out = tmp_path / "tasks.jsonl"

    main(
        ["build", str(tmp_path / "full.json"), str(out), "--subset", str(tmp_path / "subset.jsonl")]
    )
    tasks = [json.loads(line) for line in out.read_text().splitlines()]
    whole = {t["instance_id"]: t for t in build_tasks(full)}

    assert [t["source"]["index"] for t in tasks] == sorted(range(399, 0, -3))
    assert all(t["source"]["evidence"] == "minors refers to age < 18" for t in tasks)
    controls = [t["control"] == whole[t["instance_id"]]["control"] for t in tasks]
    assert sum(controls) > 0.9 * len(tasks)


def test_build_writes_each_knowledge_base_beside_the_task_file(tmp_path):
    (tmp_path / "train.json").write_text(json.dumps(SCHOOL))
    out = tmp_path / "set" / "tasks.jsonl"

    assert main(["build", str(tmp_path / "train.json"), str(out)]) == 0

    lines = (tmp_path / "set" / "school" / "school_kb.jsonl").read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == list(range(8))
    assert (tmp_path / "set" / "shop" / "shop_kb.jsonl").read_text() == ""
    counts = summary([json.loads(line) for line in out.read_text().splitlines()])
    assert counts["nothing_hidden"] == counts["controls"] + sum(
        not t["control"] and not t["knowledge_ambiguity"]
        for t in map(json.loads, out.read_text().splitlines())
    )


def test_every_hint_a_task_uses_is_visible_or_held_by_the_user():
    bases = knowledge_bases(SCHOOL)
    for task, example in zip(build_tasks(SCHOOL, share=0.0, bases=bases), SCHOOL, strict=True):
        base = bases[example["db_id"]]
        held = {entry["fact"] for entry in task["knowledge_ambiguity"]}
        for fact in split_facts(example["evidence"]):
            assert base.id_of(fact) in task["visible_knowledge"] or fact in held, fact


def test_prune_drops_slow_references_and_oversized_databases_only_for_training():
    tasks = [
        {"instance_id": "bird_train_6759", "selected_database": "retails"},
        {"instance_id": "bird_train_1", "selected_database": "works_cycles"},
        {"instance_id": "bird_train_2", "selected_database": "movie_3"},
        {"instance_id": "bird_train_3", "selected_database": "retails"},
    ]

    assert [t["instance_id"] for t in prune(tasks, training=True)] == ["bird_train_3"]
    assert [t["instance_id"] for t in prune(tasks)] == [
        "bird_train_1",
        "bird_train_2",
        "bird_train_3",
    ]
