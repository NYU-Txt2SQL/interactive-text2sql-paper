"""Write the files the runner reads beside each BIRD database, in mini-interact's layout.

BIRD's databases are already SQLite, but the runner's schema, column-meaning and knowledge tools
read three text files that mini-interact ships and BIRD does not. For each database this writes
`<db>_schema.txt` with each table's CREATE statement and its first three rows, as mini-interact's
files have, `<db>_column_meaning_base.json` from BIRD's column descriptions, keyed
`db|table|column` and leaving out the columns BIRD gives no text for, and an empty
`<db>_kb.jsonl` when the folder has none. The knowledge base depends on the task set, so
`bird_tasks build` writes it from the hints of the questions it builds, and converting again keeps
it. The database is hard-linked into the output folder when the file system allows it, so the data
is not stored twice, and the SQLite runner never needs a `_template.sqlite` copy.

Usage, from the repo root:
    uv run python -m interactive_text2sql.bird_layout convert \\
        data/bird/dev/source/dev_databases data/bird/dev
    uv run python -m interactive_text2sql.bird_tasks build \\
        data/bird/dev/source/dev_20251106/dev_20251106.json data/bird/dev/bird_dev_tasks.jsonl \\
        --prefix bird_dev
"""

import csv
import io
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

SAMPLE_ROWS = 3
# Long text cells would crowd the agent's context, as BIRD has free-text columns
MAX_CELL = 40
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_text(path: Path) -> str:
    """Return a file's text, since some of BIRD's description files are not UTF-8."""
    data = path.read_bytes()
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def clean(value: object) -> str:
    """Return a value as one line of text with runs of whitespace collapsed."""
    return " ".join(str(value).split()) if value is not None else ""


def cell(value: object) -> str:
    """Return a sample-row value as display text, cut to MAX_CELL characters."""
    if value is None:
        return "None"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    text = clean(value)
    return text if len(text) <= MAX_CELL else text[: MAX_CELL - 3] + "..."


def format_rows(columns: list[str], rows: list[tuple]) -> str:
    """Return rows as an aligned text table, numbers right-aligned and text left-aligned."""
    shown = [[cell(v) for v in row] for row in rows]
    numeric = [
        all(isinstance(row[i], int | float) for row in rows if row[i] is not None)
        for i in range(len(columns))
    ]
    widths = [max([len(c)] + [len(row[i]) for row in shown]) for i, c in enumerate(columns)]

    def line(values: list[str]) -> str:
        parts = [
            v.rjust(widths[i]) if numeric[i] else v.ljust(widths[i]) for i, v in enumerate(values)
        ]
        return "  ".join(parts).rstrip()

    return "\n".join([line(columns)] + [line(row) for row in shown])


def tables(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return each user table's name and CREATE statement, in the database's own order."""
    return conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        " ORDER BY rowid"
    ).fetchall()


def schema_text(conn: sqlite3.Connection) -> str:
    """Return every table's CREATE statement and first rows, in mini-interact's schema format."""
    blocks = []
    for name, sql in tables(conn):
        statement = sql.strip().rstrip(";") + ";"
        cursor = conn.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}')
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        blocks.append(f"{statement}\nFirst {SAMPLE_ROWS} rows:\n{format_rows(columns, rows)}\n...")
    return "\n\n".join(blocks) + "\n"


def meaning(row: dict) -> str:
    """Return one column's description in the style of mini-interact's column meanings."""
    parts = [
        ("Full name", clean(row.get("column_name"))),
        ("Explanation", clean(row.get("column_description"))),
        ("Data format", clean(row.get("data_format"))),
        ("Values", clean(row.get("value_description"))),
    ]
    return " ".join(f"{label}: {text.rstrip('.')}." for label, text in parts if text)


def column_meanings(db: str, folder: Path, conn: sqlite3.Connection) -> tuple[dict, dict]:
    """Return the column meanings for one database and counts of what could not be matched.

    BIRD names each description file after its table, though not always in the same case, so files
    and columns are matched to the database case-insensitively and keyed by the database's names.
    """
    actual = {name.lower(): name for name, _ in tables(conn)}
    columns = {
        name: {c[1].lower(): c[1] for c in conn.execute(f'PRAGMA table_info("{name}")')}
        for name in actual.values()
    }
    meanings, unmatched_files, unmatched_columns = {}, [], 0
    for path in sorted((folder / "database_description").glob("*.csv")):
        table = actual.get(path.stem.strip().lower())
        if table is None:
            unmatched_files.append(path.name)
            continue
        for row in csv.DictReader(io.StringIO(read_text(path))):
            row = {clean(k).lower(): v for k, v in row.items() if k}
            original = clean(row.get("original_column_name"))
            column = columns[table].get(original.lower())
            if column is None:
                unmatched_columns += 1 if original else 0
                continue
            text = meaning(row)
            # BIRD lists some columns with no text at all, and an empty meaning would read as an
            # answer, so those columns are left out and the runner says no meaning was found
            if text:
                meanings[f"{db}|{table}|{column}"] = text
    described = len(meanings)
    total = sum(len(c) for c in columns.values())
    return meanings, {
        "columns": total,
        "described": described,
        "undescribed": total - described,
        "unmatched_files": unmatched_files,
        "unmatched_columns": unmatched_columns,
    }


def place_database(source: Path, target: Path) -> str:
    """Put the database at the target by hard link, or by copy where linking is not possible."""
    if target.exists():
        if target.samefile(source):
            return "linked"
        target.unlink()
    try:
        os.link(source, target)
        return "linked"
    except OSError:
        shutil.copy2(source, target)
        return "copied"


def convert_one(folder: Path, out_root: Path) -> dict:
    """Write one database's folder in mini-interact's layout and return what was written."""
    db = folder.name
    source = folder / f"{db}.sqlite"
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}")
    target = out_root / db
    target.mkdir(parents=True, exist_ok=True)
    placed = place_database(source, target / f"{db}.sqlite")
    # Immutable, because a plain read-only open of a WAL-mode database, as card_games is, leaves
    # -shm and -wal files beside the source and fails where the folder cannot be written
    conn = sqlite3.connect(f"file:{source}?mode=ro&immutable=1", uri=True)
    try:
        schema = schema_text(conn)
        meanings, counts = column_meanings(db, folder, conn)
    finally:
        conn.close()
    (target / f"{db}_schema.txt").write_text(schema, encoding="utf-8")
    (target / f"{db}_column_meaning_base.json").write_text(
        json.dumps(meanings, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    knowledge = target / f"{db}_kb.jsonl"
    if not knowledge.exists():
        knowledge.write_text("", encoding="utf-8")
    entries = sum(1 for line in knowledge.read_text(encoding="utf-8").splitlines() if line.strip())
    return {
        "database": db,
        "placed": placed,
        "schema_chars": len(schema),
        "knowledge_entries": entries,
        **counts,
    }


def convert(src_root: Path, out_root: Path) -> list[dict]:
    """Convert every database folder under src_root and return one summary per database."""
    folders = sorted(p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not folders:
        raise FileNotFoundError(f"No database folders in {src_root}")
    return [convert_one(folder, out_root) for folder in folders]


def main(argv: list[str]) -> int:
    """Convert a folder of BIRD databases and print a summary of each."""
    if len(argv) != 3 or argv[0] != "convert":
        print(__doc__)
        return 2
    try:
        summaries = convert(Path(argv[1]), Path(argv[2]))
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    for summary in summaries:
        print(json.dumps(summary))
    print(f"Wrote {len(summaries)} databases to {argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
