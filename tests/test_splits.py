import json
from pathlib import Path

import pytest

from interactive_text2sql.splits import (
    DEV_DATABASES,
    TEST_DATABASES,
    load_tasks,
    pilot_tasks,
    read_tasks,
    split_of,
    write_tasks,
)


def task_file(tmp_path: Path, tasks: list[dict] | None = None) -> Path:
    """Write a task file, by default one dev task and two test tasks, and return its path."""
    if tasks is None:
        tasks = [
            {"instance_id": "alien_1", "selected_database": "alien"},
            {"instance_id": "solar_1", "selected_database": "solar"},
            {"instance_id": "polar_1", "selected_database": "polar"},
        ]
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(task) + "\n" for task in tasks))
    return path


def test_splits_cover_26_databases_with_alien_in_dev() -> None:
    assert len(DEV_DATABASES) == 8
    assert len(TEST_DATABASES) == 18
    assert not DEV_DATABASES & TEST_DATABASES
    assert split_of("alien") == "dev"
    assert split_of("solar") == "test"


def test_unknown_database_is_rejected() -> None:
    with pytest.raises(ValueError, match="neither split"):
        split_of("sports_events")


def test_loads_only_the_dev_tasks(tmp_path: Path) -> None:
    tasks = load_tasks("dev", task_file(tmp_path))

    assert [task["instance_id"] for task in tasks] == ["alien_1"]


def test_test_split_stays_locked_without_the_unlock_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALLOW_TEST_SPLIT", raising=False)

    with pytest.raises(PermissionError):
        load_tasks("test", task_file(tmp_path))


def test_test_split_loads_once_unlocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOW_TEST_SPLIT", "1")

    tasks = load_tasks("test", task_file(tmp_path))

    assert [task["instance_id"] for task in tasks] == ["solar_1", "polar_1"]


def test_repeated_task_is_rejected(tmp_path: Path) -> None:
    task = {"instance_id": "alien_1", "selected_database": "alien"}

    with pytest.raises(ValueError, match="repeats task alien_1"):
        read_tasks(task_file(tmp_path, [task, task]))


def test_broken_line_is_named_without_its_content(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"instance_id": "alien_1", "selected_database": "alien"}\n{"sol_sql": \n')

    with pytest.raises(ValueError, match="Line 2") as error:
        read_tasks(path)
    assert "sol_sql" not in str(error.value)


def test_missing_file_explains_the_merge_step(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Merge the public tasks"):
        read_tasks(tmp_path / "missing.jsonl")


def test_pilot_takes_turns_across_databases() -> None:
    dev = [
        {"instance_id": f"{name}_{n}", "selected_database": name}
        for name in sorted(DEV_DATABASES)
        for n in range(1, 11)
    ]

    pilot = pilot_tasks(dev)

    per_database = {name: 0 for name in DEV_DATABASES}
    for task in pilot:
        per_database[task["selected_database"]] += 1
    assert len(pilot) == 20
    assert sorted(per_database.values()) == [2, 2, 2, 2, 3, 3, 3, 3]


def test_writes_the_task_file_beside_the_databases(tmp_path: Path) -> None:
    path = write_tasks("dev", task_file(tmp_path), tmp_path / "out")

    assert path == tmp_path / "out" / "mini_interact_dev.jsonl"
    assert json.loads(path.read_text())["instance_id"] == "alien_1"


def test_only_the_test_databases_are_locked() -> None:
    from interactive_text2sql.splits import is_locked_test

    assert is_locked_test("solar")
    assert not is_locked_test("alien")
    assert not is_locked_test("california_schools")
