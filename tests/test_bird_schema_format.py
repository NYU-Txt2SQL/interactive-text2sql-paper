import os
import sqlite3
from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
context = import_module(f"{package}.context")
runner = import_module(f"{package}.main")

# CREATE statements as BIRD's databases store them: lowercase keywords, backquoted and spaced names,
# the closing parenthesis on the last column's line, and a statement on one line
BIRD_DDL = [
    """CREATE TABLE frpm
(
    CDSCode TEXT not null
        primary key,
    `Academic Year` TEXT null,
    "County Name" TEXT null,
    `Enrollment (K-12)` REAL null,
    foreign key (CDSCode) references schools (CDSCode)
)""",
    "CREATE TABLE schools (CDSCode TEXT not null primary key, NCESDist TEXT null, Photo BLOB)",
    """CREATE TABLE "order details" (
    orderId INTEGER,
    lineNo INTEGER,
    note TEXT,
    primary key (orderId, lineNo))""",
]


def bird_database(path) -> str:
    connection = sqlite3.connect(path)
    for statement in BIRD_DDL:
        connection.execute(statement)
    connection.execute("INSERT INTO schools VALUES ('0110', 'D1', x'00ff')")
    connection.execute("INSERT INTO frpm VALUES ('0110', '2014-2015', 'Alameda', 1087.0)")
    connection.execute('INSERT INTO "order details" VALUES (1, 2, NULL)')
    connection.commit()
    connection.close()
    return str(path)


def bird_schema_text(db_path: str) -> str:
    """Write the schema file as bird_layout.schema_text does, from the database."""
    connection = sqlite3.connect(db_path)
    blocks = []
    for name, sql in connection.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY rowid"
    ):
        cursor = connection.execute(f'SELECT * FROM "{name}" LIMIT 3')
        header = "  ".join(d[0] for d in cursor.description)
        rows = "\n".join("  ".join(str(v) for v in row) for row in cursor.fetchall())
        blocks.append(f"{sql.strip().rstrip(';')};\nFirst 3 rows:\n{header}\n{rows}\n...")
    connection.close()
    return "\n\n".join(blocks) + "\n"


def test_the_text_parser_leaves_a_schema_it_does_not_fully_understand_unchanged(tmp_path) -> None:
    schema = bird_schema_text(bird_database(tmp_path / "bird.sqlite"))

    assert context.compact_schema(schema) == schema


def test_a_bird_format_schema_is_listed_from_the_database_with_no_table_missing(tmp_path) -> None:
    db_path = bird_database(tmp_path / "bird.sqlite")
    schema = bird_schema_text(db_path)

    listing = context.present_observation("get_schema()", schema, "compact", db_path)

    assert (
        "frpm(CDSCode text PK, Academic Year text, County Name text, Enrollment (K-12) real)"
        in (listing)
    )
    assert "  row: 0110 | 2014-2015 | Alameda | 1087.0" in listing
    assert "schools(CDSCode text PK, NCESDist text, Photo blob)" in listing
    assert "  row: 0110 | D1 | <2 bytes>" in listing
    assert "order details(orderId integer PK, lineNo integer PK, note text)" in listing
    assert "  row: 1 | 2 | NULL" in listing
    assert "frpm.CDSCode -> schools.CDSCode" in listing
    assert "CREATE TABLE" not in listing
    assert context.present_observation("get_schema()", schema, "transcript", db_path) == schema


def test_without_a_database_a_bird_format_schema_is_shown_as_written(tmp_path) -> None:
    schema = bird_schema_text(bird_database(tmp_path / "bird.sqlite"))

    assert context.present_observation("get_schema()", schema, "compact") == schema


def test_bird_column_meanings_and_an_empty_knowledge_base_are_compacted() -> None:
    meanings = '{\n  "california_schools|frpm|Academic Year": "Full name: Academic Year."\n}'

    assert context.compact_json(meanings) == "frpm.Academic Year: Full name: Academic Year."
    assert context.compact_json("{}") == ""
    assert context.compact_json("[]") == ""
    assert context.present_observation("get_all_knowledge_definitions()", "[]", "compact") == ""


def test_a_wal_mode_database_in_a_folder_that_cannot_be_written_is_still_read(tmp_path) -> None:
    folder = tmp_path / "card_games"
    folder.mkdir()
    db_path = folder / "card_games.sqlite"
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("CREATE TABLE cards (id INTEGER primary key, name TEXT)")
    connection.execute("INSERT INTO cards VALUES (1, 'Ancestral Recall')")
    connection.commit()
    connection.close()
    assert not list(folder.glob("*-wal")) and not list(folder.glob("*-shm"))
    context._sample_rows.clear()
    os.chmod(folder, 0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("the folder cannot be made read-only for this user")
        rows = context.sample_rows(str(db_path))
        listing = context.schema_from_database(str(db_path))
        left_behind = [p.name for p in folder.iterdir() if p.name != "card_games.sqlite"]
    finally:
        os.chmod(folder, 0o755)

    assert rows == {"cards": (1, "Ancestral Recall")}
    assert "cards(id integer PK, name text)" in listing
    assert left_behind == []


def test_shared_rules_run_without_the_batch_runner() -> None:
    """A loop that keeps its own history can apply the lookup rules through the context module."""
    history, calls = [], []

    def execute(action: str) -> str:
        calls.append(action)
        return context.KNOWLEDGE_NOT_FOUND if "Missing" in action else "result"

    def step(action: str) -> str:
        observation, repeat_of = context.environment_observation(
            history, action, execute, runner.ACTION_COSTS, "compact"
        )
        turn = {
            "turn": len(history) + 1,
            "interaction_object": "Environment",
            "action": action,
            "observation": observation,
        }
        if repeat_of is not None:
            turn["repeat_of"] = repeat_of
        history.append(turn)
        return observation

    first = step("get_knowledge_definition('Missing')")
    again = step("get_knowledge_definition('Missing')")
    lookup = step("get_column_meaning('t', 'c')")
    repeat = step("get_column_meaning('t', 'c')")

    assert first == context.no_definition_note("Missing", runner.ACTION_COSTS) == again
    assert lookup == "result"
    assert repeat == context.REPEATED_ACTION
    assert calls == ["get_knowledge_definition('Missing')", "get_column_meaning('t', 'c')"]
    assert context.ENVIRONMENT_ACTION_NAMES == runner.ENVIRONMENT_ACTIONS
    assert "4096-token limit" in context.missing_action_error(True, 4096, 0.2)
    assert len(context.echo_action("x" * 5000)) < 300


def test_the_runner_reads_a_wal_mode_database_from_a_folder_that_cannot_be_written(
    tmp_path,
) -> None:
    handler = import_module(f"{package}.action_handler_sqlite")
    folder = tmp_path / "card_games"
    folder.mkdir()
    db_path = folder / "card_games.sqlite"
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("CREATE TABLE cards (id INTEGER primary key, name TEXT)")
    connection.execute("INSERT INTO cards VALUES (1, 'Ancestral Recall')")
    connection.commit()
    connection.close()
    before = db_path.read_bytes()
    os.chmod(folder, 0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("the folder cannot be made read-only for this user")
        conn, _ = handler.get_db_connection(str(db_path))
        rows, error, timeout, _ = handler.execute_queries(
            "SELECT name FROM cards", str(db_path), conn, return_error=True
        )
        _, write_error, _, message = handler.execute_queries(
            "DELETE FROM cards", str(db_path), conn, return_error=True
        )
        handler.close_db_connection(str(db_path))
        left_behind = [p.name for p in folder.iterdir() if p.name != "card_games.sqlite"]
    finally:
        os.chmod(folder, 0o755)

    assert rows == [("Ancestral Recall",)] and not error and not timeout
    assert write_error and "readonly" in message
    assert left_behind == []
    assert db_path.read_bytes() == before
