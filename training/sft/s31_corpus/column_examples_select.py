"""Select S3.1's output-column examples and the held-out tasks for the column comparison.

Training takes every unused task whose reference returns an aggregate and that the teacher passed
on its first and only submission, each paired with an unused ranking-only task the teacher passed,
from the same database where one exists. Each pair shows the same top-k or grouped shape once with
the aggregate in the result and once with it used only for ordering. The example is the teacher's
submit turn with its original prompt and tool history, taken from the plain tier. The held-out
group is unused tasks of both shapes that the teacher never ran, so the comparison of S3 and S3.1
is not limited to tasks the teacher could solve.

    uv run python training/sft/s31_corpus/column_examples_select.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from column_examples_supply import eligible, rows, shape, used_ids  # noqa: E402
from common import load_tasks  # noqa: E402

OUT = Path("outputs/s31/column_examples")
PLAIN = Path("outputs/sft_data/teacher_final_nojudge/plain.jsonl")
HELD_OUT_PER_SHAPE = 20


def order(task_id: str) -> str:
    """Return a fixed hash key so selection does not depend on file order."""
    return hashlib.sha256(f"column-{task_id}".encode()).hexdigest()


def pairs(found: dict) -> list[tuple[dict, dict]]:
    """Pair each returned-aggregate task with a ranking-only task, same database first."""
    returned = sorted(
        (v for v in found.values() if v["kind"] == "returned"), key=lambda v: order(v["task_id"])
    )
    ranking = sorted(
        (v for v in found.values() if v["kind"] == "ranking"), key=lambda v: order(v["task_id"])
    )
    chosen, taken = [], set()
    for item in returned:
        same = [r for r in ranking if r["db"] == item["db"] and r["task_id"] not in taken]
        spread = sorted(
            (r for r in ranking if r["task_id"] not in taken),
            key=lambda r: (sum(r["db"] == c["db"] for _, c in chosen), order(r["task_id"])),
        )
        match = (same or spread)[0]
        taken.add(match["task_id"])
        chosen.append((item, match))
    return chosen


def held_out(found: dict) -> list[dict]:
    """Return unused tasks of each shape that the teacher never ran, in hash order."""
    tasks, used = load_tasks(), used_ids()
    ran = set()
    for patience in (0, 6, 14):
        ran |= {
            r["original_data"]["instance_id"]
            for r in rows(f"outputs/teacher_data/p{patience}/results.jsonl")
        }
    groups = {"returned": [], "ranking": []}
    for tid, task in tasks.items():
        if tid in used or tid in ran or tid in found:
            continue
        sol = task["sol_sql"]
        kind = shape(sol[0] if isinstance(sol, list) else sol)
        if kind:
            groups[kind].append(task)
    picked = []
    for members in groups.values():
        members.sort(key=lambda t: order(t["instance_id"]))
        picked += members[:HELD_OUT_PER_SHAPE]
    return picked


def main() -> int:
    plain_rows = rows(PLAIN)
    # The plain tier holds only passing runs with plain quoting and a verified prompt rebuild
    in_plain = {(r["task_id"], int(r["turn"])) for r in plain_rows}
    found = {k: v for k, v in eligible().items() if (k, v["turn"]) in in_plain}
    chosen = pairs(found)
    wanted = {(c["task_id"], c["turn"]): c for pair in chosen for c in pair}
    examples = []
    for row in plain_rows:
        key = (row["task_id"], int(row["turn"]))
        if key in wanted:
            item = wanted[key]
            examples.append({**row, "tier": "column", "column_kind": item["kind"]})
    assert len(examples) == len(wanted), (len(examples), len(wanted))
    with (OUT / "column.train.jsonl").open("w") as handle:
        for row in examples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "selection.jsonl").open("w") as handle:
        for returned, ranking in chosen:
            handle.write(json.dumps({"returned": returned, "ranking": ranking}) + "\n")
    held = held_out(found)
    with (OUT / "bird_train_column_heldout.jsonl").open("w") as handle:
        for task in held:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")
    summary = {
        "pairs": len(chosen),
        "examples": len(examples),
        "same_database_pairs": sum(a["db"] == b["db"] for a, b in chosen),
        "databases": len({c["db"] for pair in chosen for c in pair}),
        "held_out": {
            k: sum(
                1
                for t in held
                if shape(t["sol_sql"][0] if isinstance(t["sol_sql"], list) else t["sol_sql"]) == k
            )
            for k in ("returned", "ranking")
        },
        "held_out_databases": len({t["selected_database"] for t in held}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
