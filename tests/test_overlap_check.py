"""Check the overlap check on small made-up tasks, with no benchmark data."""

import json

from interactive_text2sql.overlap_check import (
    Item,
    bird_items,
    check,
    jaccard,
    normalize,
    sql_tokens,
    words,
)

MINI = [
    Item("mini_1", "observatory", "Which telescopes saw the most signals?", "SELECT t FROM s"),
    Item("mini_2", "museum", "List artifacts in poor condition.", "SELECT a FROM art WHERE c = 1"),
]
BIRD = [
    Item("bird_0", "movies", "How many movies came out in 1945?", "SELECT COUNT(*) FROM movies"),
    Item("bird_1", "books", "Who wrote the longest book?", "SELECT author FROM book LIMIT 1"),
]
MINI_TABLES = {"observatory": frozenset({"telescopes", "signals"}), "museum": frozenset({"art"})}
BIRD_TABLES = {"movies": frozenset({"movies", "ratings"}), "books": frozenset({"book"})}


def test_disjoint_sets_pass():
    report = check(MINI, BIRD, MINI_TABLES, BIRD_TABLES)
    assert report["passed"]
    assert not any(report["overlaps"].values())


def test_same_question_with_different_spacing_and_case_fails():
    bird = BIRD + [Item("bird_2", "x", "which telescopes  SAW the most signals?", "SELECT 1")]
    report = check(MINI, bird, MINI_TABLES, BIRD_TABLES)
    assert not report["passed"]
    assert report["overlaps"]["same_question"] == [("mini_1", "bird_2")]


def test_same_sql_and_same_database_name_fail():
    bird = BIRD + [Item("bird_2", "museum", "Something else?", "select a from art where c = 1;")]
    report = check(MINI, bird, MINI_TABLES, BIRD_TABLES)
    assert report["overlaps"]["same_sql"] == [("mini_2", "bird_2")]
    assert report["overlaps"]["same_database_name"] == ["museum"]


def test_reworded_question_is_caught_as_near_duplicate():
    near = "Which telescopes saw the most signals overall?"
    bird = BIRD + [Item("bird_2", "x", near, "SELECT 2")]
    report = check(MINI, bird, MINI_TABLES, BIRD_TABLES)
    assert report["overlaps"]["near_question"][0][1:] == ("mini_1", "bird_2")


def test_databases_with_mostly_the_same_tables_fail():
    tables = dict(BIRD_TABLES, stars=frozenset({"telescopes", "signals"}))
    assert check(MINI, BIRD, MINI_TABLES, tables)["overlaps"]["similar_tables"][0][1:] == (
        "observatory",
        "stars",
    )


def test_sql_tokens_ignore_literal_values():
    assert sql_tokens("SELECT a FROM t WHERE x = 'Mars' AND y > 3") == sql_tokens(
        "select a from t where x = 'Venus' and y > 10"
    )


def test_helpers():
    assert normalize("  SELECT 1; ") == "select 1"
    assert words("Hello, World!") == {"hello", "world"}
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == 1 / 3


def test_a_task_file_is_checked_under_its_own_task_names(tmp_path):
    task = {
        "instance_id": "bird_train_41",
        "selected_database": "movies",
        "amb_user_query": "How many movies came out in 1945?",
        "sol_sql": ["SELECT COUNT(*) FROM movies"],
    }
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(task) + "\n")

    assert bird_items(path) == [
        Item("bird_train_41", "movies", "How many movies came out in 1945?", task["sol_sql"][0])
    ]
