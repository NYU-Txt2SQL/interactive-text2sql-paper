import json

from interactive_text2sql import value_of_information as voi


def task(instance_id: str, critical: int, knowledge: int) -> dict:
    """Return a task with the given numbers of critical and knowledge ambiguities."""
    return {
        "instance_id": instance_id,
        "user_query_ambiguity": {"critical_ambiguity": [{}] * critical},
        "knowledge_ambiguity": [{}] * knowledge,
    }


def withheld(instance_id: str, index: int, kind: str, passed: bool) -> dict:
    """Return one withheld-run grade."""
    term = f"term {index}"
    return {
        "instance_id": f"{instance_id}#withheld-{index}",
        "withheld": {"index": index, "kind": kind, "term": term},
        "passed": passed,
    }


TASKS = {"db_1": task("db_1", 1, 1), "db_2": task("db_2", 2, 0)}
BASELINE = [{"instance_id": "db_1", "passed": True}, {"instance_id": "db_2", "passed": False}]
WITHHELD = [
    withheld("db_1", 0, "critical", False),
    withheld("db_1", 1, "knowledge", True),
    withheld("db_2", 0, "critical", True),
    withheld("db_2", 1, "critical", False),
]


def test_a_needed_ambiguity_is_worth_a_pass_minus_one_question():
    rows = voi.values(BASELINE, WITHHELD, TASKS, patience=6)
    top = rows[0]
    budget = 3 + 3 + 2 * 2 + 6

    assert (top["instance_id"], top["index"], top["drop"]) == ("db_1", 0, 1)
    assert top["budget"] == budget
    assert top["value"] == round(1 - 0.25 * 2 / budget, 4)


def test_values_are_ranked_and_a_pass_only_when_withheld_counts_against():
    rows = voi.values(BASELINE, WITHHELD, TASKS, patience=6)

    assert [row["drop"] for row in rows] == [1, 0, 0, -1]
    assert [row["value"] for row in rows] == sorted((row["value"] for row in rows), reverse=True)


def test_the_summary_counts_needed_ambiguities_only_on_tasks_the_baseline_passes():
    report = voi.summary(voi.values(BASELINE, WITHHELD, TASKS, patience=6))

    assert report["all"]["on_tasks_the_baseline_passes"] == 2
    assert report["all"]["needed"] == 1
    assert report["all"]["passed_only_when_withheld"] == 1
    assert report["kind"]["knowledge"]["needed"] == 0


def test_runs_with_different_settings_are_refused(tmp_path, capsys):
    for name, model in (("base", "a"), ("held", "b")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({"model": model}))

    code = voi.main(["--baseline", str(tmp_path / "base"), "--withheld", str(tmp_path / "held")])

    assert code == 1
    assert "differ in model" in capsys.readouterr().out
