import importlib
import sqlite3

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

MODULE = mini_interact_agent.__name__
db_utils = importlib.import_module(
    f"{MODULE}.src.envs.bird_interact_env.test_case_utils_sqlite.db_utils"
)
test_utils = importlib.import_module(
    f"{MODULE}.src.envs.bird_interact_env.test_case_utils_sqlite.test_utils"
)
handler = importlib.import_module(f"{MODULE}.batch_run_bird_interact.action_handler_sqlite")
SampleStatus = importlib.import_module(
    f"{MODULE}.batch_run_bird_interact.sample_status"
).SampleStatus
division_compat = importlib.import_module(
    f"{MODULE}.src.envs.bird_interact_env.test_case_utils_sqlite.division_compat"
)


@pytest.mark.parametrize("conditions", [{}, {"order": True}])
@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("SELECT 1 WHERE 0", "SELECT 2 WHERE 0", 1),
        ("SELECT 1 WHERE 0", "SELECT 1", 0),
        ("SELECT 1", "SELECT 1 WHERE 0", 0),
        ("SELECT 1 WHERE 0", "SELECT 1, 2 WHERE 0", 0),
        ("SELECT missing FROM absent", "SELECT 1 WHERE 0", 0),
        ("SELECT 1 WHERE 0", "SELECT missing FROM absent", 0),
    ],
)
def test_empty_result_comparison(prediction, reference, expected, conditions):
    with sqlite3.connect(":memory:") as conn:
        assert (
            test_utils.ex_base([prediction], [reference], ":memory:", conn, conditions) == expected
        )


def test_no_result_set_is_not_an_empty_select():
    with sqlite3.connect(":memory:") as conn:
        assert (
            test_utils.ex_base(["CREATE TABLE t(x)"], ["SELECT 1 WHERE 0"], ":memory:", conn) == 0
        )


def test_execution_return_values_remain_compatible():
    with sqlite3.connect(":memory:") as conn:
        assert db_utils.execute_queries("SELECT 1", ":memory:", conn) == ([(1,)], False, False)
        assert db_utils.execute_queries("SELECT 1", ":memory:", conn, return_error=True) == (
            [(1,)],
            False,
            False,
            "",
        )
        assert db_utils.execute_queries(
            "SELECT 1, 2 WHERE 0", ":memory:", conn, return_column_count=True
        ) == ([], False, False, 2)


def test_regexp_available_in_execution_helper(tmp_path):
    rows, conn = db_utils.perform_query_on_sqlite_databases(
        "SELECT 'abc' REGEXP 'b', 'ABC' REGEXP '^a', "
        "NULL REGEXP 'a', 'abc' REGEXP NULL, 'abc' NOT REGEXP '^z'",
        str(tmp_path / "helper.sqlite"),
    )
    try:
        assert rows == [(1, 0, None, None, 1)]
    finally:
        conn.close()


@pytest.mark.parametrize("sql", ["SELECT 1 WHERE 0", "SELECT 'abc' REGEXP '^a'"])
def test_ground_truth_self_submission_after_reconnect(tmp_path, monkeypatch, sql):
    db_name = "synthetic"
    db_path = str(tmp_path / "synthetic.sqlite")
    sqlite3.connect(db_path).close()
    monkeypatch.setattr(handler, "load_db_data_if_needed", lambda *args: None)
    status = SampleStatus(
        idx=0,
        original_data={
            "selected_database": db_name,
            "db_file_path": db_path,
            "category": "Query",
            "sol_sql": [sql],
        },
    )
    try:
        # Verify the cached connection and the connection recreated during submit.
        conn, _ = handler.get_db_connection(db_path)
        assert conn.execute("SELECT 'abc' REGEXP '^a'").fetchone() == (1,)
        _, reward, phase1_completed, _, finished = handler.execute_submit_action(
            sql, status, str(tmp_path)
        )
        assert (reward, phase1_completed, finished) == (1, True, True)
    finally:
        handler.close_db_connection(db_path)


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("SELECT 7 / 10", 1),
        ("SELECT 7 / 10.0", 1),
        ("SELECT CAST(7 AS REAL) / 10", 1),
        ("SELECT 7 / 100.0", 0),
        ("SELECT 0.5", 0),
        ("SELECT 7 / 10.0, 1", 0),
        ("SELECT 7 / 10.0 WHERE 0", 0),
        ("SELECT missing FROM absent", 0),
    ],
)
def test_division_compatibility_accepts_either_reference(prediction, expected):
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([prediction], ["SELECT 7 / 10"], ":memory:", conn) == expected


@pytest.mark.parametrize(
    ("reference", "prediction"),
    [
        ("SELECT 7 / -10", "SELECT -0.7"),
        ("SELECT 7 / ((10))", "SELECT 0.7"),
        ("SELECT 7 / ((-10))", "SELECT -0.7"),
        ("SELECT 7 / 10, 9 / 10", "SELECT 0.7, 0.9"),
        ("SELECT 7 / (9 / 10)", "SELECT 7 / (9 / 10.0)"),
    ],
)
def test_signed_parenthesized_and_multiple_divisors(reference, prediction):
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([prediction], [reference], ":memory:", conn) == 1


def test_compatibility_preserves_order_condition():
    prediction = "SELECT 0.9 UNION ALL SELECT 0.7"
    reference = "SELECT 7 / 10 UNION ALL SELECT 9 / 10"
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([prediction], [reference], ":memory:", conn) == 1
        assert test_utils.ex_base([prediction], [reference], ":memory:", conn, {"order": True}) == 0


def test_compatibility_does_not_mix_integer_and_real_results_per_column():
    with sqlite3.connect(":memory:") as conn:
        assert (
            test_utils.ex_base(["SELECT 0, 0.9"], ["SELECT 7 / 10, 9 / 10"], ":memory:", conn) == 0
        )


def test_reference_variant_preserves_other_sql_text_and_values():
    reference = (
        "SELECT 7 / /* divisor */ ((-10)), 0xAB, "
        "json_extract('{\"x\":1}', '$.x'), 'text / 10', 10 -- keep / 20\nLIMIT 10"
    )
    expected = reference.replace("((-10))", "((-10.0))")
    assert division_compat.real_division_reference([reference]) == [expected]
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([expected], [reference], ":memory:", conn) == 1
        assert conn.execute(expected).fetchone() == (-0.7, 171, 1, "text / 10", 10)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 7 / 10.0",
        "SELECT 7 / 1e1",
        "SELECT 7 / 0",
        "SELECT '7 / 10' LIMIT 10",
        "SELECT FROM",
        "SELECT 7 / 10; SELECT 9 / 10",
        "DELETE FROM t WHERE x / 10 > 0",
    ],
)
def test_reference_variant_skips_unchanged_or_unsupported_sql(sql):
    assert division_compat.real_division_reference([sql]) is None


@pytest.mark.parametrize(
    ("reference", "prediction"),
    [
        ("SELECT 7 / (1 + 9)", "SELECT 0.7"),
        ("SELECT 7 / CAST(10 AS INTEGER)", "SELECT 0.7"),
        ("SELECT 7 / n FROM (SELECT 10 AS n)", "SELECT 0.7"),
        ("SELECT 7 / -n FROM (SELECT 10 AS n)", "SELECT -0.7"),
        ("SELECT 7 / COUNT(*) FROM (SELECT 1 UNION ALL SELECT 2)", "SELECT 3.5"),
        ("SELECT 600 / (illumelux + 100) FROM (SELECT 122 AS illumelux)", "SELECT 600.0 / 222"),
        ("SELECT 7 / (9 / n) FROM (SELECT 10 AS n)", "SELECT 7.0 / (9.0 / 10)"),
        ("SELECT 7 / (SELECT 10)", "SELECT 0.7"),
        ("SELECT 7 / n FROM (SELECT 0 AS n)", "SELECT NULL"),
        ("SELECT 7 / n FROM (SELECT NULL AS n)", "SELECT NULL"),
    ],
)
def test_expression_division_compatibility(reference, prediction):
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([prediction], [reference], ":memory:", conn) == 1


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("SELECT 2", 1),
        ("SELECT 600.0 / 222", 1),
        ("SELECT 600.0 / 223", 0),
        ("SELECT 600.0 / 222, 1", 0),
    ],
)
def test_expression_division_accepts_original_or_real_result_only(prediction, expected):
    reference = "SELECT 600 / (illumelux + 100) FROM (SELECT 122 AS illumelux)"
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([prediction], [reference], ":memory:", conn) == expected


def test_expression_reference_preserves_sql_text_and_nested_divisions():
    reference = (
        "SELECT 7 / /* outer */ (9 / n), 0xAB, "
        "json_extract('{\"x\":1}', '$.x'), 'text / (n + 100)' "
        "FROM (SELECT 10 AS n) -- keep / (n + 20)\nLIMIT 10"
    )
    expected = reference.replace("(9 / n)", "CAST((9 / CAST(n AS REAL)) AS REAL)")
    assert division_compat.real_division_reference([reference]) == [expected]
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base([expected], [reference], ":memory:", conn) == 1


def test_expression_compatibility_does_not_mix_integer_and_real_results():
    reference = "SELECT 7 / n, 9 / (n + 0) FROM (SELECT 10 AS n)"
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base(["SELECT 0, 0.9"], [reference], ":memory:", conn) == 0


def test_original_match_does_not_build_fallback(monkeypatch):
    def unexpected_fallback(sqls):
        pytest.fail("Original match should return before parsing a fallback")

    monkeypatch.setattr(test_utils, "real_division_reference", unexpected_fallback)
    with sqlite3.connect(":memory:") as conn:
        assert test_utils.ex_base(["SELECT 7 / 10"], ["SELECT 7 / 10"], ":memory:", conn) == 1


def test_fallback_does_not_reexecute_or_transform_prediction():
    calls = []
    with sqlite3.connect(":memory:") as conn:
        conn.create_function("prediction", 0, lambda: calls.append(True) or 0.7)
        assert test_utils.ex_base(["SELECT prediction()"], ["SELECT 7 / 10"], ":memory:", conn) == 1
    assert calls == [True]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("date('now')", "2025-04-01"),
        ("date('NOW', '-1 year')", "2024-04-01"),
        ("datetime('now')", "2025-04-01 00:00:00"),
        ("strftime('%Y-%m', 'now')", "2025-04"),
        ("julianday('now') - julianday('2025-03-31')", 1.0),
        ("date('2024-02-29', '+1 year')", "2025-03-01"),
        ("date()", "2025-04-01"),
        ("datetime()", "2025-04-01 00:00:00"),
        ("strftime('%Y')", "2025"),
        ("julianday() - julianday('2025-03-31')", 1.0),
    ],
)
def test_date_functions_read_now_as_the_frozen_date(expression, expected) -> None:
    with sqlite3.connect(":memory:") as conn:
        db_utils.register_sqlite_functions(conn)

        assert conn.execute(f"SELECT {expression}").fetchone()[0] == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT CURRENT_DATE", [("2025-04-01",)]),
        ("SELECT current_timestamp", [("2025-04-01 00:00:00",)]),
        ("SELECT CURRENT_TIME", [("00:00:00",)]),
        ("SELECT date(CURRENT_DATE, '-1 year')", [("2024-04-01",)]),
        (
            'SELECT \'CURRENT_DATE\', "x".current_date_n FROM (SELECT 1 AS current_date_n) AS "x"',
            [("CURRENT_DATE", 1)],
        ),
        ("SELECT 1 -- CURRENT_DATE", [(1,)]),
        ("SELECT 'it''s CURRENT_DATE' /* CURRENT_TIME */", [("it's CURRENT_DATE",)]),
    ],
)
def test_clock_keywords_read_the_frozen_date_outside_strings_and_comments(query, expected) -> None:
    with sqlite3.connect(":memory:") as conn:
        result, _ = db_utils.perform_query_on_sqlite_databases(query, ":memory:", conn=conn)

    assert result == expected


def test_a_column_named_like_a_clock_keyword_is_left_alone() -> None:
    query = "SELECT current_reading FROM t WHERE note = 'x'"

    assert db_utils.freeze_clock_keywords(query) == query


def test_a_query_past_the_time_limit_is_stopped_and_reported_as_a_timeout(monkeypatch) -> None:
    monkeypatch.setattr(db_utils, "QUERY_TIME_LIMIT", 0.05)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i) FROM n"
    with sqlite3.connect(":memory:") as conn:
        result = db_utils.execute_queries(endless, ":memory:", conn, return_error=True)

    assert result[2] is True
    assert "interrupted" in result[3]


COUNT_TO = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < {}) "


@pytest.mark.parametrize("prefix", ["", "-- leading comment\n"])
def test_a_large_result_keeps_only_the_first_ten_thousand_rows(prefix) -> None:
    query = prefix + COUNT_TO.format(25_000) + "SELECT i FROM n"
    with sqlite3.connect(":memory:") as conn:
        rows, _ = db_utils.perform_query_on_sqlite_databases(query, ":memory:", conn=conn)

    assert rows == [(i,) for i in range(1, 10_001)]


def test_a_timeout_after_the_first_ten_thousand_rows_is_still_a_timeout(monkeypatch) -> None:
    monkeypatch.setattr(db_utils, "QUERY_TIME_LIMIT", 0.2)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT i FROM n"
    with sqlite3.connect(":memory:") as conn:
        result = db_utils.execute_queries(endless, ":memory:", conn, return_error=True)

    assert result[2] is True
    assert "interrupted" in result[3]


def test_an_error_in_a_row_past_the_cap_is_still_an_error() -> None:
    overflow_after_15000 = "CASE WHEN i < 15000 THEN i ELSE abs(-9223372036854775807 - 1) END"
    query = COUNT_TO.format(20_000) + f"SELECT {overflow_after_15000} FROM n"
    with sqlite3.connect(":memory:") as conn:
        result = db_utils.execute_queries(query, ":memory:", conn, return_error=True)

    assert result[1] is True
    assert "overflow" in result[3]


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE readings",
        "DELETE FROM readings",
        "CREATE VIEW v AS SELECT 1",
        "PRAGMA query_only = OFF",
    ],
)
def test_a_write_is_refused_and_leaves_the_database_as_it_was(tmp_path, statement) -> None:
    path = str(tmp_path / "task.sqlite")
    with sqlite3.connect(path) as setup:
        setup.execute("CREATE TABLE readings (value INTEGER)")
        setup.execute("INSERT INTO readings VALUES (7)")
    conn = sqlite3.connect(path)

    db_utils.execute_queries(statement, path, conn)
    rows, failed, timed_out = db_utils.execute_queries("DELETE FROM readings", path, conn)
    conn.close()

    assert failed and not timed_out
    with sqlite3.connect(path) as check:
        assert check.execute("SELECT value FROM readings").fetchall() == [(7,)]
        assert check.execute("SELECT name FROM sqlite_master").fetchall() == [("readings",)]


def test_read_only_lookups_still_work(tmp_path) -> None:
    path = str(tmp_path / "task.sqlite")
    with sqlite3.connect(path) as setup:
        setup.execute("CREATE TABLE readings (value INTEGER)")
    conn = sqlite3.connect(path)

    rows, failed, _ = db_utils.execute_queries("PRAGMA table_info(readings)", path, conn)
    conn.close()

    assert not failed
    assert rows[0][1] == "value"


def synthetic_task(tmp_path, monkeypatch) -> SampleStatus:
    db_path = str(tmp_path / "synthetic.sqlite")
    with sqlite3.connect(db_path) as setup:
        setup.execute("CREATE TABLE readings (value INTEGER)")
    monkeypatch.setattr(handler, "load_db_data_if_needed", lambda *args: None)
    return SampleStatus(
        idx=0,
        original_data={
            "selected_database": "synthetic",
            "db_file_path": db_path,
            "category": "Query",
            "sol_sql": ["SELECT value FROM readings"],
        },
    )


def test_failed_execute_tells_the_agent_why_the_sql_failed(tmp_path, monkeypatch) -> None:
    status = synthetic_task(tmp_path, monkeypatch)
    try:
        observation, success = handler.execute_env_action(
            'execute("SELECT missing FROM readings")', status, str(tmp_path)
        )
    finally:
        handler.close_db_connection(status.original_data["db_file_path"])

    assert not success
    assert observation.startswith("SQL execution error: ")
    assert "no such column: missing" in observation
    assert "True" not in observation


def test_failed_submit_tells_the_agent_why_the_sql_failed(tmp_path, monkeypatch) -> None:
    status = synthetic_task(tmp_path, monkeypatch)
    try:
        observation, reward, passed, _, finished = handler.execute_submit_action(
            "SELECT value FROM nowhere", status, str(tmp_path)
        )
    finally:
        handler.close_db_connection(status.original_data["db_file_path"])

    assert (reward, passed, finished) == (0, False, False)
    assert "Error executing submitted SQL: " in observation
    assert "no such table: nowhere" in observation


def test_a_task_leaves_the_database_file_byte_for_byte_as_it_was(tmp_path, monkeypatch) -> None:
    status = synthetic_task(tmp_path, monkeypatch)
    path = tmp_path / "synthetic.sqlite"
    before = path.read_bytes()
    try:
        handler.execute_env_action('execute("SELECT value FROM readings")', status, str(tmp_path))
        handler.execute_env_action('execute("DROP TABLE readings")', status, str(tmp_path))
        handler.execute_submit_action("SELECT value FROM readings", status, str(tmp_path))
    finally:
        handler.close_db_connection(str(path))

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["synthetic.sqlite"]
