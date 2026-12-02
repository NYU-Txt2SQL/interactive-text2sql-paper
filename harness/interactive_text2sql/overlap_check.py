"""Check that no BIRD training question, SQL query or database duplicates a mini-interact task.

Training on BIRD while testing on mini-interact is only fair if the two share nothing a model
could memorize. The check compares database names and their tables, question text and gold SQL,
exactly and by word overlap, against all 300 mini-interact tasks, including the locked test set.
It prints only ids and similarity scores, never mini-interact SQL, and exits with 1 if anything
crosses a threshold, so it can gate the training data.

Usage, from the repo root:
    uv run python -m interactive_text2sql.overlap_check
    uv run python -m interactive_text2sql.overlap_check --prefix bird_dev \\
        --questions data/bird/dev/source/dev_20251106/dev_20251106.json \\
        --tables data/bird/dev/source/dev_20251106/dev_tables.json
"""

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

# The filtered training tasks, which are what training uses
BIRD_QUESTIONS = Path("data/bird/train/bird_train_tasks.jsonl")
BIRD_TABLES = Path("data/bird/train/train_tables.json")
MINI_TASKS = Path("data/mini-interact/mini_interact_with_gt.jsonl")
MINI_DIR = Path("data/mini-interact")

# Word-overlap (Jaccard) at or above these counts as a duplicate
QUESTION_THRESHOLD = 0.8
SQL_THRESHOLD = 0.9
TABLE_THRESHOLD = 0.5
CLOSEST = 5

WORD = re.compile(r"[a-z0-9_]+")
STRING = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def words(text: str) -> frozenset[str]:
    """Return the lowercase words in a question."""
    return frozenset(WORD.findall(text.lower()))


def sql_tokens(sql: str) -> frozenset[str]:
    """Return a query's keywords and identifiers, with literals replaced so values don't count."""
    masked = NUMBER.sub(" num ", STRING.sub(" str ", sql.lower()))
    return frozenset(WORD.findall(masked))


def normalize(text: str) -> str:
    """Return text in one canonical spacing and case, for exact comparison."""
    return " ".join(text.lower().split()).rstrip(";").strip()


def jaccard(left: frozenset, right: frozenset) -> float:
    """Return the share of words two sets have in common."""
    return len(left & right) / len(left | right) if left or right else 0.0


@dataclass
class Item:
    """One task or training example, reduced to what the check compares."""

    id: str
    database: str
    question: str
    sql: str

    @property
    def question_words(self) -> frozenset[str]:
        return words(self.question)

    @property
    def sql_words(self) -> frozenset[str]:
        return sql_tokens(self.sql)


def bird_items(path: Path = BIRD_QUESTIONS, prefix: str = "bird_train") -> list[Item]:
    """Return BIRD's examples, named as the task generator names them.

    A JSON Lines file is read as a generated task file, so a subset such as the filtered training
    set is checked under its own task names and with the SQL it is graded against.
    """
    if path.suffix == ".jsonl":
        tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [
            Item(t["instance_id"], t["selected_database"], t["amb_user_query"], t["sol_sql"][0])
            for t in tasks
        ]
    examples = json.loads(path.read_text())
    return [
        Item(f"{prefix}_{i}", e["db_id"], e["question"], e["SQL"]) for i, e in enumerate(examples)
    ]


def mini_items(path: Path = MINI_TASKS) -> list[Item]:
    """Return mini-interact's tasks, using the final statement of each gold SQL sequence."""
    items = []
    with path.open() as file:
        for line in file:
            if line.strip():
                task = json.loads(line)
                sql = (task.get("sol_sql") or [""])[-1]
                items.append(
                    Item(
                        task["instance_id"], task["selected_database"], task["amb_user_query"], sql
                    )
                )
    return items


def bird_tables(path: Path = BIRD_TABLES) -> dict[str, frozenset[str]]:
    """Return each BIRD training database's table names."""
    return {
        db["db_id"]: frozenset(t.lower() for t in db["table_names_original"])
        for db in json.loads(path.read_text())
    }


def mini_tables(databases: set[str], root: Path = MINI_DIR) -> dict[str, frozenset[str]]:
    """Return each mini-interact database's table names, read from its SQLite file."""
    tables = {}
    for name in sorted(databases):
        path = (root / name / f"{name}.sqlite").resolve()
        if not path.is_file():
            continue
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as conn:
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            tables[name] = frozenset(row[0].lower() for row in rows if row[0] != "sqlite_sequence")
    return tables


def closest(
    mini: list[Item], bird: list[Item], field: str, limit: int = CLOSEST
) -> list[tuple[float, str, str]]:
    """Return the most similar mini-interact and BIRD pairs by word overlap on one field."""
    bird_sets = [(b.id, getattr(b, field)) for b in bird]
    best = []
    for m in mini:
        mine = getattr(m, field)
        score, bird_id = max((jaccard(mine, other), bid) for bid, other in bird_sets)
        best.append((round(score, 3), m.id, bird_id))
    return sorted(best, reverse=True)[:limit]


def check(
    mini: list[Item],
    bird: list[Item],
    mini_db_tables: dict[str, frozenset[str]],
    bird_db_tables: dict[str, frozenset[str]],
) -> dict:
    """Return every overlap found and the closest pairs, with a pass or fail verdict."""
    bird_questions = {normalize(b.question): b.id for b in bird}
    bird_sql = {normalize(b.sql): b.id for b in bird}
    exact_questions = [
        (m.id, bird_questions[normalize(m.question)])
        for m in mini
        if normalize(m.question) in bird_questions
    ]
    exact_sql = [(m.id, bird_sql[normalize(m.sql)]) for m in mini if normalize(m.sql) in bird_sql]
    shared_names = sorted({m.database for m in mini} & {b.database for b in bird})
    table_pairs = sorted(
        (
            (round(jaccard(mt, bt), 3), m_db, b_db)
            for m_db, mt in mini_db_tables.items()
            for b_db, bt in bird_db_tables.items()
        ),
        reverse=True,
    )
    questions = closest(mini, bird, "question_words")
    sql = closest(mini, bird, "sql_words")
    near_questions = [p for p in questions if p[0] >= QUESTION_THRESHOLD]
    near_sql = [p for p in sql if p[0] >= SQL_THRESHOLD]
    near_tables = [p for p in table_pairs if p[0] >= TABLE_THRESHOLD]
    failures = {
        "same_database_name": shared_names,
        "same_question": exact_questions,
        "same_sql": exact_sql,
        "near_question": near_questions,
        "near_sql": near_sql,
        "similar_tables": near_tables,
    }
    return {
        "passed": not any(failures.values()),
        "compared": {
            "mini_interact_tasks": len(mini),
            "mini_interact_databases": len(mini_db_tables),
            "bird_train_examples": len(bird),
            "bird_train_databases": len(bird_db_tables),
        },
        "thresholds": {
            "question_jaccard": QUESTION_THRESHOLD,
            "sql_jaccard": SQL_THRESHOLD,
            "table_jaccard": TABLE_THRESHOLD,
        },
        "overlaps": failures,
        "closest": {
            "questions": questions,
            "sql": sql,
            "databases_by_tables": table_pairs[:CLOSEST],
        },
    }


def main(argv: list[str]) -> int:
    """Run the check on the local data and return 0 if nothing overlaps."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=BIRD_QUESTIONS,
        help="BIRD's questions, or a generated task file",
    )
    parser.add_argument("--tables", type=Path, default=BIRD_TABLES, help="BIRD's table file")
    parser.add_argument("--prefix", default="bird_train", help="Task id prefix in the report")
    args = parser.parse_args(argv)
    mini = mini_items()
    bird = bird_items(args.questions, args.prefix)
    report = check(mini, bird, mini_tables({m.database for m in mini}), bird_tables(args.tables))
    print(json.dumps(report, indent=2))
    print("PASSED: no overlap" if report["passed"] else "FAILED: overlap found, see 'overlaps'")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
