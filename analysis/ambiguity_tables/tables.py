"""Tabulate success and asking by ambiguity type and count, and compare asking with the value of each fact.

The priced ambiguities of a mini-interact task are its critical ambiguities and its knowledge
ambiguities. For the test runs the script writes the pass rate by the number of priced ambiguities, the
pass rate on tasks containing each ambiguity type, and the share of each type's ambiguities the agent
asked about. An ambiguity counts as asked when the simulator labeled one of the agent's questions with
its term. For the dev runs it joins those asked labels with the value-of-information results, which
record for each ambiguity whether withholding it broke a task the oracle baseline passes, and compares
how often the agent asked about the facts it needed with how often it asked about the others.

Usage, from the repo root:
  uv run python analysis/ambiguity_tables/tables.py \\
      --test-tasks data/mini-interact/mini_interact_test.jsonl \\
      --test S2 0 RUN --test S0 - RUN ... \\
      --dev-tasks data/mini-interact/mini_interact_dev.jsonl --values VALUES_JSONL \\
      --dev S2 0 RUN ... --out outputs/ambiguity_tables
"""

import argparse
import csv
import glob
import json
import re
from pathlib import Path

from scipy.stats import fisher_exact

from interactive_text2sql.stats import load_outcomes

LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
COUNT_BINS = (("1-2", 1, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, 99))


def norm(text: str) -> str:
    """Return the text lowercased with everything but letters and digits removed."""
    return re.sub(r"\W+", "", (text or "").lower())


def ambiguities(task: dict) -> list[dict]:
    """Return the task's priced ambiguities in annotation order, critical first, with kind and type."""
    items = [
        {
            "kind": "critical",
            "type": "critical " + a["type"].removesuffix("_ambiguity").replace("_", " "),
            "term": a["term"],
        }
        for a in task["user_query_ambiguity"].get("critical_ambiguity", [])
    ]
    items += [
        {"kind": "knowledge", "type": "knowledge fact", "term": a["term"]}
        for a in task.get("knowledge_ambiguity", [])
    ]
    return items


def load_tasks(path: Path) -> dict[str, dict]:
    """Return the tasks of a task file keyed by instance id."""
    return {t["instance_id"]: t for t in map(json.loads, path.open()) if t}


def asked_terms(run: Path) -> dict[str, set[str]]:
    """Return the normalized terms the simulator labeled in each task's questions, keyed by instance id."""
    index_to_id = {}
    if (run / "results.jsonl").exists():
        for line in (run / "results.jsonl").open():
            row = json.loads(line)
            index_to_id[row["idx"]] = row["original_data"]["instance_id"]
    asked = {iid: set() for iid in index_to_id.values()}
    for path in glob.glob(str(run / "*user_encoder_raw_turn_*.jsonl")):
        for line in open(path):
            if not line.strip():
                continue
            record = json.loads(line)
            match = LABEL.search(record.get("response") or "")
            if match and match.group(1).lower() == "labeled":
                asked[index_to_id[int(record["id"])]].add(norm(match.group(2)))
    return asked


def write_table(out: Path, name: str, header: list[str], rows: list[list]) -> None:
    """Write one table as Markdown and CSV."""
    with (out / f"{name}.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")


def cell(passed: int, total: int) -> str:
    """Return a count and its percentage as table text."""
    return f"{passed}/{total} ({100 * passed / total:.0f}%)" if total else "-"


def test_tables(tasks: dict, runs: list, out: Path) -> None:
    """Write pass rates by ambiguity count and type, and asking by type, for the test runs."""
    types = sorted({a["type"] for t in tasks.values() for a in ambiguities(t)})
    by_count, by_type, asking = [], [], []
    for system, patience, run in runs:
        outcomes = load_outcomes(Path(run))
        ids = [i for i in tasks if i in outcomes]
        label = f"{system}, patience {patience}" if patience != "-" else system
        row = [label]
        for _, low, high in COUNT_BINS:
            part = [i for i in ids if low <= len(ambiguities(tasks[i])) <= high]
            row.append(cell(sum(outcomes[i]["passed"] for i in part), len(part)))
        row.append(cell(sum(outcomes[i]["passed"] for i in ids), len(ids)))
        by_count.append(row)
        row = [label]
        for kind in types:
            part = [i for i in ids if any(a["type"] == kind for a in ambiguities(tasks[i]))]
            row.append(cell(sum(outcomes[i]["passed"] for i in part), len(part)))
        by_type.append(row)
        if patience == "-":
            continue
        asked = asked_terms(Path(run))
        row = [label]
        for kind in types:
            items = [(i, a) for i in ids for a in ambiguities(tasks[i]) if a["type"] == kind]
            row.append(
                cell(sum(norm(a["term"]) in asked.get(i, set()) for i, a in items), len(items))
            )
        asking.append(row)
    write_table(
        out,
        "test_pass_by_count",
        ["System", *[f"{b[0]} ambiguities" for b in COUNT_BINS], "All"],
        by_count,
    )
    write_table(out, "test_pass_by_type", ["System", *types], by_type)
    write_table(out, "test_asked_by_type", ["System", *types], asking)


def value_table(tasks: dict, values: list[dict], runs: list, out: Path) -> None:
    """Write how often each dev run asked about needed facts against the other facts on oracle-passed tasks."""
    for v in values:
        item = ambiguities(tasks[v["instance_id"]])[v["index"]]
        if norm(item["term"]) != norm(v["term"]) or item["kind"] != v["kind"]:
            raise ValueError(
                f"value row {v['instance_id']} {v['index']} does not match the task annotation"
            )
    on_passed = [v for v in values if v["baseline_passed"]]
    needed = [v for v in on_passed if v["drop"] > 0]
    others = [v for v in on_passed if v["drop"] <= 0]
    rows = []
    for system, patience, run in runs:
        asked = asked_terms(Path(run))
        a_needed = sum(norm(v["term"]) in asked.get(v["instance_id"], set()) for v in needed)
        a_other = sum(norm(v["term"]) in asked.get(v["instance_id"], set()) for v in others)
        a_all = sum(norm(v["term"]) in asked.get(v["instance_id"], set()) for v in values)
        p = fisher_exact([[a_needed, len(needed) - a_needed], [a_other, len(others) - a_other]])[1]
        rows.append(
            [
                f"{system}, patience {patience}",
                cell(a_needed, len(needed)),
                cell(a_other, len(others)),
                f"{p:.2g}",
                cell(a_all, len(values)),
            ]
        )
    write_table(
        out,
        "dev_asked_by_value",
        [
            "System",
            f"Needed facts asked (of {len(needed)})",
            f"Other facts asked (of {len(others)})",
            "Fisher p",
            f"All facts asked (of {len(values)})",
        ],
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-tasks", type=Path, required=True)
    parser.add_argument(
        "--test",
        nargs=3,
        action="append",
        required=True,
        metavar=("SYSTEM", "PATIENCE", "RUN"),
        help="a test run; PATIENCE is - for a single-shot run",
    )
    parser.add_argument("--dev-tasks", type=Path, required=True)
    parser.add_argument(
        "--values", type=Path, required=True, help="value-of-information rows, one per ambiguity"
    )
    parser.add_argument(
        "--dev", nargs=3, action="append", required=True, metavar=("SYSTEM", "PATIENCE", "RUN")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    test_tables(load_tasks(args.test_tasks), args.test, args.out)
    values = [json.loads(line) for line in args.values.open() if line.strip()]
    value_table(load_tasks(args.dev_tasks), values, args.dev, args.out)
    for name in (
        "test_pass_by_count",
        "test_pass_by_type",
        "test_asked_by_type",
        "dev_asked_by_value",
    ):
        print(f"## {name}\n\n{(args.out / f'{name}.md').read_text()}")


if __name__ == "__main__":
    main()
