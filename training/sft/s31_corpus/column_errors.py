"""Measure how often S3's failed submissions on training tasks are output-column errors.

A failed final submission counts as a column error when its result holds the reference's rows
but with an extra column, a missing column or the columns in another order, which the grader
fails because it compares rows as ordered tuples of equal length. The episodes come from the
GRPO runs from S3 on BIRD training tasks (rollouts and validation of jobs 37858 and 38071), so no
evaluation task is read. Rows carry reference answers, so the output stays in outputs/.

    uv run python training/sft/s31_corpus/column_errors.py --runs outputs/burst_grpo48/grpo12/37858/grpo \\
        --out outputs/s31/column_errors
"""

import argparse
import ast
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA_ROOT, load_tasks  # noqa: E402

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.context import (  # noqa: E402, E501
    unquote,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.src.envs.bird_interact_env.test_case_utils_sqlite.db_utils import (  # noqa: E402, E501
    execute_queries,
    open_database,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.src.envs.bird_interact_env.test_case_utils_sqlite.test_utils import (  # noqa: E402, E501
    preprocess_results,
)

SUBMIT = re.compile(r"submit\((.*)\)", re.DOTALL)
PASS_SCORE = 0.3


def episodes(run: Path) -> list[dict]:
    """Return one record per episode with its task, score and final submitted SQL."""
    grouped = defaultdict(list)
    for path in sorted((run / "rollouts").glob("*.jsonl")) + sorted(
        (run / "validation").glob("*.jsonl")
    ):
        for line in path.open():
            row = json.loads(line)
            # verl pads each batch with copies whose uid starts with "pad"
            if not row.get("gts") or row["uid"].startswith("pad"):
                continue
            episode, turn = row["uid"].rsplit("_", 1)
            grouped[(path.parent.name, path.stem, episode)].append((int(turn), row))
    records = []
    for (kind, step, episode), turns in grouped.items():
        turns.sort(key=lambda pair: pair[0])
        submits = [SUBMIT.search(row["output"].split("<action>")[-1]) for _, row in turns]
        submits = [m for m in submits if m]
        records.append(
            {
                "kind": kind,
                "step": step,
                "episode": episode,
                "task": turns[0][1]["gts"],
                "passed": turns[0][1]["score"] > PASS_SCORE,
                "sql": unquote(submits[-1].group(1), sql=True) if submits else None,
            }
        )
    return records


def run_query(sql: str | list, db_path: str) -> tuple[list | None, int | None]:
    """Run a query read-only and return its rows and column count, or None on error."""
    conn = open_database(db_path)
    try:
        rows, err, timeout, columns = execute_queries(
            sql if isinstance(sql, list) else [sql],
            db_path,
            conn,
            None,
            "",
            return_column_count=True,
        )
    finally:
        conn.close()
    if err or timeout or rows is None:
        return None, None
    return rows, columns


def projection(wide: list[tuple], narrow: list[tuple], ordered: bool, same_width: bool) -> bool:
    """Return whether some choice of the wide result's columns reproduces the narrow result."""
    if len(wide) != len(narrow) or not narrow:
        return False
    width_n, width_w = len(narrow[0]), len(wide[0])
    value_sets = [sorted(map(repr, col)) for col in zip(*wide, strict=False)]
    candidates = []
    for col in zip(*narrow, strict=False):
        key = sorted(map(repr, col))
        candidates.append([i for i in range(width_w) if value_sets[i] == key])
    if any(not c for c in candidates):
        return False
    for choice in itertools.product(*candidates):
        if len(set(choice)) != width_n:
            continue
        if same_width and choice == tuple(range(width_w)):
            continue
        projected = [tuple(row[i] for i in choice) for row in wide]
        if (projected == narrow) if ordered else (set(projected) == set(narrow)):
            return True
    return False


def classify(record: dict, task: dict) -> str:
    """Return the failure class of one failed episode's final submission."""
    if record["sql"] is None:
        return "no submission"
    database = task["selected_database"]
    db_path = str(DATA_ROOT / database / f"{database}.sqlite")
    conditions = task.get("conditions") or {}
    if isinstance(conditions, str):
        conditions = ast.literal_eval(conditions)
    decimals = conditions.get("decimal", 2)
    ordered = bool(conditions.get("order", False))
    pred, pred_cols = run_query(record["sql"], db_path)
    if pred is None:
        return "sql error"
    gold, gold_cols = run_query(task["sol_sql"], db_path)
    if gold is None:
        return "reference error"
    pred = preprocess_results(pred, decimals)
    gold = preprocess_results(gold, decimals)
    if pred_cols > gold_cols and projection(pred, gold, ordered, False):
        return "extra column"
    if pred_cols < gold_cols and projection(gold, pred, ordered, False):
        return "missing column"
    if pred_cols == gold_cols and projection(pred, gold, ordered, True):
        return "column order"
    if pred_cols != gold_cols:
        return "different columns and rows"
    return "wrong rows"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks = load_tasks()
    records = [r for run in args.runs for r in episodes(run)]
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    by_task = defaultdict(Counter)
    with (args.out / "episodes.jsonl").open("w") as handle:
        for record in records:
            record["class"] = (
                "passed" if record["passed"] else classify(record, tasks[record["task"]])
            )
            counts[(record["kind"], record["class"])] += 1
            by_task[record["task"]][record["class"]] += 1
            handle.write(json.dumps(record) + "\n")
    summary = {
        "episodes": len(records),
        "tasks": len(by_task),
        "classes": {f"{kind}/{cls}": n for (kind, cls), n in sorted(counts.items())},
        "tasks_with_column_errors": sorted(
            t
            for t, c in by_task.items()
            if c["extra column"] + c["missing column"] + c["column order"]
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
