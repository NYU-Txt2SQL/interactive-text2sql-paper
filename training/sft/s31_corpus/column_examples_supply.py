"""Count unused passing teacher submissions whose reference ranks by an aggregate, with or without returning it."""

import json
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_ROOT, EXCLUDE, load_tasks  # noqa: E402

AGG = (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min)


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def shape(sql):
    """Return 'ranking', 'returned' or None for a reference query's top-level shape."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return None
    if not isinstance(tree, exp.Select):
        return None
    order = tree.args.get("order")
    ranks_by_agg = bool(
        order and tree.args.get("limit") and any(o.find(*AGG) for o in order.expressions)
    )
    selected_agg = any(e.find(*AGG) for e in tree.expressions)
    if ranks_by_agg and not selected_agg:
        return "ranking"
    if selected_agg and (ranks_by_agg or tree.args.get("group")):
        return "returned"
    return None


def excluded_ids(keep_teacher):
    """Return task ids in the shared exclusion files, leaving out the teacher-data files when asked."""
    ids = set()
    for name in EXCLUDE:
        if keep_teacher and name.startswith("bird_train_teacher_p"):
            continue
        path = DATA_ROOT / name
        if path.exists():
            ids |= {json.loads(line)["instance_id"] for line in path.open()}
    return ids


def used_ids():
    """Return task ids already in the teacher corpus, the S3 training sets, the S3.1 corpus or earlier training and evaluation work."""
    # Teacher-data tasks stay eligible, because only the teacher corpus and S3 selections were trained on
    used = set(excluded_ids(keep_teacher=True))
    used |= {r["task_id"] for r in rows("outputs/sft_data/j5_final/tasks.jsonl")}
    used |= {r["task_id"] for r in rows("outputs/sft_data/j6_pair_v2/sql_selection.jsonl")}
    for name in ("s31_interaction.jsonl", "validation.jsonl"):
        used |= {r["task_id"] for r in rows(f"outputs/s31/data/{name}")}
    used |= {r["instance_id"] for r in rows("outputs/s31/harvest/harvest_0of3.jsonl")}
    return used


def eligible():
    """Return passing single-submission teacher runs on unused tasks, keyed by task id."""
    tasks, used, found = load_tasks(), used_ids(), {}
    for patience in (0, 6, 14):
        for r in rows(f"outputs/teacher_data/p{patience}/results.jsonl"):
            tid = r["original_data"]["instance_id"]
            subs = [
                h for h in r["interaction_history"] if h["action"].strip().startswith("submit(")
            ]
            if tid in used or not (
                r["ledger"]["passed"] and r["ledger"]["first_submission_passed"]
            ):
                continue
            if len(subs) != 1 or subs[0]["reward"] != 1:
                continue
            sol = tasks[tid]["sol_sql"]
            kind = shape(sol[0] if isinstance(sol, list) else sol)
            if kind:
                found[tid] = {
                    "task_id": tid,
                    "turn": subs[0]["turn"],
                    "kind": kind,
                    "db": tasks[tid]["selected_database"],
                    "patience": patience,
                    "hidden": bool(tasks[tid].get("knowledge_ambiguity")),
                }
    return found


if __name__ == "__main__":
    found = eligible()
    c = Counter(v["kind"] for v in found.values())
    dbs = {k: len({v["db"] for v in found.values() if v["kind"] == k}) for k in c}
    both = {v["db"] for v in found.values() if v["kind"] == "ranking"} & {
        v["db"] for v in found.values() if v["kind"] == "returned"
    }
    print("tasks", dict(c), "databases", dbs, "databases with both", len(both))
