"""Print the SHA-256 of each task file and digests of the database files the runner reads beside it.

For every database a task file names, the runner reads four files from `<db>/` next to the task
file: the schema, the column meanings, the knowledge base and the SQLite database. Each digest is
one SHA-256 over the sorted relative paths and file hashes, the scheme `experiment.adapter_sha256`
uses for adapter folders, so two machines holding the same files print the same digests. The output
records file names, hashes and counts. Task files with an explicit db_file_path use a different
layout and cannot be compared with these digests.

    uv run python data_builds/data_digests.py data/bird/dev/bird_dev_tasks.jsonl
"""

import hashlib
import json
import sys
from pathlib import Path

SUFFIXES = ("_schema.txt", "_column_meaning_base.json", "_kb.jsonl", ".sqlite")


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_digest(files: list[Path], root: Path) -> str:
    """Return one SHA-256 over the files' sorted paths relative to root and their hashes."""
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(f"{file.relative_to(root)}\0{file_sha256(file)}\n".encode())
    return digest.hexdigest()


def describe(task_file: Path) -> dict:
    """Return the task file's hash and the digests of the database files it uses."""
    databases = set()
    task_count = 0
    with task_file.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            task = json.loads(line)
            if task.get("db_file_path"):
                raise ValueError(
                    f"{task_file}:{line_number} sets db_file_path. "
                    "The freeze digest covers only databases beside the task file."
                )
            databases.add(task["selected_database"])
            task_count += 1
    root = task_file.parent
    by_kind: dict[str, list[Path]] = {suffix: [] for suffix in SUFFIXES}
    per_database = {}
    for name in sorted(databases):
        files = [root / name / f"{name}{suffix}" for suffix in SUFFIXES]
        missing = [str(file) for file in files if not file.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing beside {task_file}: {', '.join(missing)}")
        per_database[name] = files_digest(files, root)
        for suffix, file in zip(SUFFIXES, files, strict=True):
            by_kind[suffix].append(file)
    return {
        "task_file": str(task_file),
        "tasks": task_count,
        "sha256": file_sha256(task_file),
        "databases": len(databases),
        "database_files": files_digest([f for files in by_kind.values() for f in files], root),
        "by_kind": {suffix: files_digest(files, root) for suffix, files in by_kind.items()},
        "per_database": per_database,
    }


def main(argv: list[str]) -> int:
    """Print the digests of every task file given on the command line."""
    if not argv:
        print(__doc__)
        return 2
    try:
        reports = [describe(Path(path)) for path in argv]
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
