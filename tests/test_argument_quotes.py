from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
context = import_module(f"{package}.context")
sqlite_handler = import_module(f"{package}.action_handler_sqlite")
SampleStatus = import_module(f"{package}.sample_status").SampleStatus

FULL = "SELECT id FROM obs WHERE stage = 'Full'"


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        # SQL ending in a quoted literal keeps the literal's quote, wrapped or not
        (f'"{FULL}"', FULL),
        (f"'{FULL}'", FULL),
        (FULL, FULL),
        (f'"""{FULL}"""', FULL),
        (f"'''{FULL}'''", FULL),
        (f'  """\n{FULL}\n"""  ', FULL),
        # A literal in double quotes inside a double-quoted wrapper
        ('"SELECT id FROM obs WHERE stage = "Full""', 'SELECT id FROM obs WHERE stage = "Full"'),
        # An empty string literal at the end
        ("'SELECT id FROM obs WHERE note = '''", "SELECT id FROM obs WHERE note = ''"),
        # Unquoted SQL is unchanged
        ("SELECT COUNT(*) FROM obs", "SELECT COUNT(*) FROM obs"),
        # Quotes escaped to keep the wrapped string whole
        ("'SELECT id FROM obs WHERE stage = \\'Full\\''", FULL),
        (
            '"SELECT id FROM obs WHERE stage = \\"Full\\""',
            'SELECT id FROM obs WHERE stage = "Full"',
        ),
        # A backslash before the other kind of quote is the agent's own text
        ("'SELECT \\\"a\\\" FROM obs'", 'SELECT \\"a\\" FROM obs'),
        # A wrapper with only its opening or only its closing quote
        ('"SELECT COUNT(*) FROM obs', "SELECT COUNT(*) FROM obs"),
        ("SELECT COUNT(*) FROM obs'", "SELECT COUNT(*) FROM obs"),
        (f"{FULL}'", FULL),
    ],
)
def test_sql_arguments_lose_only_their_wrapper(argument, expected) -> None:
    assert context.unquote(argument, sql=True) == expected


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("'Which metric?'", "Which metric?"),
        ("'What does \"top few\" mean?'", 'What does "top few" mean?'),
        ("'Is the stage 'Full'?'", "Is the stage 'Full'?"),
        ("'Do you mean 'Full''", "Do you mean 'Full'"),
        ("'What does \\'usable\\' mean?'", "What does 'usable' mean?"),
        ("Signal Quality (SNQI)", "Signal Quality (SNQI)"),
        ("'Hooke's law'", "Hooke's law"),
        ('"WeathProfile: Clear"', "WeathProfile: Clear"),
        ("''", ""),
        ("", ""),
    ],
)
def test_questions_and_names_lose_only_a_matching_pair(argument, expected) -> None:
    assert context.unquote(argument) == expected


def test_a_question_keeps_a_quote_at_one_end() -> None:
    assert context.unquote("What does 'usable' mean, as in 'usable signals'") == (
        "What does 'usable' mean, as in 'usable signals'"
    )
    assert context.unquote("'Full' or 'New'?") == "'Full' or 'New'?"


def test_execute_runs_sql_that_ends_in_a_quoted_literal(tmp_path, monkeypatch) -> None:
    seen = []

    def fake_execute(sql, db_path, conn, return_error=False):
        seen.append(sql)
        return [("ok",)], False, False, ""

    monkeypatch.setattr(sqlite_handler, "load_db_data_if_needed", lambda *args: None)
    monkeypatch.setattr(sqlite_handler, "get_db_connection", lambda path: (None, None))
    monkeypatch.setattr(sqlite_handler, "reset_and_reconnect_db", lambda path: (None, None))
    monkeypatch.setattr(sqlite_handler, "execute_queries", fake_execute)
    status = SampleStatus(idx=0, original_data={"selected_database": "alien"})

    for action in (f"execute({FULL})", f'execute("{FULL}")', f'execute("""{FULL}""")'):
        sqlite_handler.execute_env_action(action, status, str(tmp_path))

    assert seen == [FULL, FULL, FULL]


def test_lookup_names_are_read_without_their_wrapper(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sqlite_handler, "load_db_data_if_needed", lambda *args: None)
    monkeypatch.setattr(sqlite_handler, "get_db_connection", lambda path: (None, None))
    monkeypatch.setitem(
        sqlite_handler._column_meanings_cache, "alien", {"alien|signals|snr": "Signal to noise."}
    )
    monkeypatch.setitem(
        sqlite_handler._external_knowledge_cache,
        "alien",
        {"Hooke's law": {"id": 1, "knowledge": "Hooke's law", "definition": "F = kx"}},
    )
    status = SampleStatus(
        idx=0, original_data={"selected_database": "alien", "instance_id": "quotes_1"}
    )

    meaning, _ = sqlite_handler.execute_env_action(
        "get_column_meaning('signals', \"snr\")", status, str(tmp_path)
    )
    definition, _ = sqlite_handler.execute_env_action(
        "get_knowledge_definition('Hooke's law')", status, str(tmp_path)
    )

    assert meaning == "Signal to noise."
    assert "F = kx" in definition
