import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "data_builds" / "data_digests.py"


def test_explicit_database_path_cannot_produce_a_freeze_digest(tmp_path: Path) -> None:
    db = tmp_path / "example"
    db.mkdir()
    for suffix in ("_schema.txt", "_column_meaning_base.json", "_kb.jsonl", ".sqlite"):
        (db / f"example{suffix}").write_text("default fixture")
    task_file = tmp_path / "tasks.jsonl"
    other_database = tmp_path / "alternate.sqlite"
    other_database.write_text("different fixture")
    task = {"selected_database": "example", "db_file_path": str(other_database)}
    task_file.write_text("\n" + json.dumps(task) + "\n")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(task_file)], capture_output=True, text=True
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert f"{task_file}:2 sets db_file_path" in result.stderr
