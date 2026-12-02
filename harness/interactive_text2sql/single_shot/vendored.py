"""Load the parts of the vendored Mini-Interact baseline that S0 shares with the S2 agent.

S0 reads the schema and knowledge base through the agent's own lookup actions and grades through
its submit action, so every system sees the same text and is scored by the same code.
"""

import sqlite3
import warnings
from pathlib import Path

# The baseline imports Google client libraries that warn about Python 3.10 on every run
warnings.filterwarnings("ignore", category=FutureWarning, module=r"google\.")

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact import (  # noqa: E402, E501
    action_handler_sqlite,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E402, E501
    SampleStatus,
)

KNOWLEDGE_VISIBLE_FIELDS = action_handler_sqlite.KNOWLEDGE_VISIBLE_FIELDS


def env_action(action: str, task: dict, data_dir: Path) -> str:
    """Return the observation the S2 agent would get for an environment action on this task."""
    observation, _ = action_handler_sqlite.execute_env_action(
        action, SampleStatus(idx=0, original_data=task), str(data_dir)
    )
    return observation


def submit(sql: str | list[str], task: dict, data_dir: Path) -> tuple[bool, str]:
    """Grade SQL exactly as an S2 submit is graded and return whether it passed and the message."""
    observation, _, passed, _, _ = action_handler_sqlite.execute_submit_action(
        sql, SampleStatus(idx=0, original_data=task), str(data_dir)
    )
    return bool(passed), observation


def sql_error(sql: str | list[str], task: dict, data_dir: Path) -> str:
    """Return SQLite's error message for SQL that fails to run, or an empty string.

    The submit message only says that execution failed, while failure analysis needs the reason,
    such as a missing column or an unsupported function.
    """
    name = task["selected_database"]
    path = (data_dir / name / f"{name}.sqlite").resolve()
    # Immutable, so diagnosing a prediction can never change the benchmark database
    conn = sqlite3.connect(f"{path.as_uri()}?immutable=1", uri=True)
    try:
        _, _, _, message = action_handler_sqlite.execute_queries(
            sql, str(path), conn, return_error=True
        )
    finally:
        conn.close()
    return message.strip()


def result_key(sql: str, task: dict, data_dir: Path) -> str | None:
    """Return a canonical form of the rows SQL returns, or None when it fails to run.

    Rows are compared as a set with floats rounded, so two queries that differ only in row
    order or float noise count as the same answer, as S0-sample's vote needs.
    """
    name = task["selected_database"]
    path = (data_dir / name / f"{name}.sqlite").resolve()
    # Immutable, so the vote can never change the benchmark database
    conn = sqlite3.connect(f"{path.as_uri()}?immutable=1", uri=True)
    try:
        rows, failed, timed_out, _ = action_handler_sqlite.execute_queries(
            sql, str(path), conn, return_error=True
        )
    finally:
        conn.close()
    if failed or timed_out:
        return None
    rounded = [
        tuple(round(value, 4) if isinstance(value, float) else value for value in row)
        for row in rows or []
    ]
    return repr(sorted(rounded, key=repr))
