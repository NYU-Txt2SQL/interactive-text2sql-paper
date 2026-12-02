"""Check the withheld-ambiguity and sampled single-shot runs on a small database."""

import json
import sqlite3
from pathlib import Path

from interactive_text2sql.single_shot.prompts import hidden_facts, priced_ambiguities
from interactive_text2sql.single_shot.run import (
    run_units,
    task_id,
    task_ledger,
    vote,
    withheld_label,
)

TASK = {
    "instance_id": "shop_1",
    "selected_database": "shop",
    "user_query_ambiguity": {
        "critical_ambiguity": [{"term": "big order", "sql_snippet": "total > 100"}],
        "non_critical_ambiguity": [{"term": "names", "sql_snippet": "SELECT name"}],
    },
    "knowledge_ambiguity": [
        {"term": "loyal customer", "sql_snippet": "visits >= 5", "deleted_knowledge": 7}
    ],
}


def make_database(root: Path) -> Path:
    """Write a one-table database and the knowledge files the prompt builder checks for."""
    folder = root / "shop"
    folder.mkdir()
    conn = sqlite3.connect(folder / "shop.sqlite")
    conn.execute("CREATE TABLE orders (name TEXT, total REAL)")
    conn.executemany("INSERT INTO orders VALUES (?, ?)", [("a", 50.0), ("b", 150.0)])
    conn.commit()
    conn.close()
    (folder / "shop_schema.txt").write_text("CREATE TABLE orders (name TEXT, total REAL)")
    entry = {"id": 7, "knowledge": "loyal customer", "definition": "five or more visits"}
    (folder / "shop_kb.jsonl").write_text(json.dumps(entry) + "\n")
    return root


def test_each_priced_ambiguity_becomes_one_unit() -> None:
    units = run_units([TASK], withhold_each=True)

    assert [unit_id for _, _, unit_id in units] == ["shop_1#withheld-0", "shop_1#withheld-1"]
    assert all(task_id(unit_id) == "shop_1" for _, _, unit_id in units)
    assert run_units([TASK], withhold_each=False)[0][2] == "shop_1"


def test_withheld_fact_leaves_the_prompt_and_the_rest_stay(tmp_path: Path) -> None:
    data_dir = make_database(tmp_path)
    critical, knowledge = priced_ambiguities(TASK)

    without_critical = hidden_facts(TASK, data_dir, critical)
    without_knowledge = hidden_facts(TASK, data_dir, knowledge)

    assert "total > 100" not in without_critical and "visits >= 5" in without_critical
    assert "five or more visits" in without_critical
    assert "visits >= 5" not in without_knowledge and "five or more visits" not in without_knowledge
    assert "total > 100" in without_knowledge and "SELECT name" in without_knowledge


def test_withheld_label_names_the_kind_and_term() -> None:
    critical, knowledge = priced_ambiguities(TASK)

    assert withheld_label(TASK, critical, "shop_1#withheld-0")["kind"] == "critical"
    label = withheld_label(TASK, knowledge, "shop_1#withheld-1")
    assert (label["index"], label["kind"], label["term"]) == (1, "knowledge", "loyal customer")


def test_vote_picks_the_most_common_result(tmp_path: Path) -> None:
    data_dir = make_database(tmp_path)
    sqls = [
        "SELECT name FROM orders WHERE total > 10",
        "SELECT name FROM orders WHERE total > 100",
        "SELECT name FROM orders WHERE total >= 100 ORDER BY name",
        "SELECT broken FROM nowhere",
        None,
    ]

    chosen, keys = vote(sqls, TASK, data_dir)

    assert chosen == 1
    assert keys[1] == keys[2] and keys[3] is None and keys[4] is None


def test_vote_without_runnable_sql_submits_the_first_query(tmp_path: Path) -> None:
    data_dir = make_database(tmp_path)

    chosen, _ = vote([None, "SELECT broken FROM nowhere"], TASK, data_dir)

    assert chosen == 1


def test_every_sample_is_charged_to_the_ledger() -> None:
    call = {"prompt_tokens": 900, "completion_tokens": 100, "latency_s": 2.0, "error": None}
    record = {**call, "samples": [call, call, call]}

    ledger = task_ledger(record, passed=True, submitted=True)

    assert (ledger.agent.calls, ledger.agent.input_tokens) == (3, 2700)
