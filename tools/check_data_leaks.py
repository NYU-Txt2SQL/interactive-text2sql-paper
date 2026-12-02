import json
import subprocess
import sys

PROTECTED = ("data", "outputs")
ALLOWED = {"data/README.md", "outputs/README.md"}
# Run results and logs can copy a task's ground truth into each record, wherever they are saved,
# while code that reads these fields stays allowed because only data files are searched
DATA_FILES = ("*.json", "*.jsonl", "*.ndjson", "*.log", "*.txt")
GROUND_TRUTH_FIELD = r'"(sol_sql|test_cases)"[[:space:]]*:'


def tracked_files(*pathspecs: str) -> list[str]:
    """Return the files git tracks under the given pathspecs."""
    result = subprocess.run(
        ["git", "ls-files", *pathspecs], capture_output=True, text=True, check=True
    )
    return result.stdout.splitlines()


def has_outputs(path: str) -> bool:
    """Return whether the staged copy of a notebook has saved outputs or execution counts."""
    # Read what git stores, because nbstripout leaves outputs in the working copy on purpose
    staged = subprocess.run(
        ["git", "show", f":{path}"], capture_output=True, text=True, check=True
    ).stdout
    cells = json.loads(staged).get("cells", [])
    return any(cell.get("outputs") or cell.get("execution_count") is not None for cell in cells)


def files_with_ground_truth() -> list[str]:
    """Return the staged data files that contain a ground-truth field such as sol_sql."""
    result = subprocess.run(
        ["git", "grep", "--cached", "-l", "-E", GROUND_TRUTH_FIELD, "--", *DATA_FILES],
        capture_output=True,
        text=True,
    )
    # git grep exits with 1 when nothing matches, which is the expected outcome
    if result.returncode > 1:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.splitlines()


def main() -> int:
    """Fail when a tracked file could leak data and return the process exit code."""
    problems = [
        f"Tracked file in a protected folder: {path}"
        for path in sorted(set(tracked_files(*PROTECTED)) - ALLOWED)
    ]
    # Notebook outputs can hold printed ground truth even outside the protected folders
    problems += [
        f"Notebook with saved outputs: {path}"
        for path in tracked_files("*.ipynb")
        if has_outputs(path)
    ]
    problems += [
        f"Data file with benchmark ground truth: {path}" for path in files_with_ground_truth()
    ]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
