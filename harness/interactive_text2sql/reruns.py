"""Rerun the tasks a run lost to infrastructure failures and merge the new attempts back in.

A failed model call, such as a network error or a rate limit that outlasted the retries, ends a
task without charging the agent, and resume skips finished tasks, so such a task would otherwise
stay out of the score. Rerunning it as a fresh task keeps the runner's turn numbering and raw
response files intact. A task the provider refused on policy grounds is scored as failed, not as
an infrastructure failure, because a rerun would send the same prompt, so collect leaves it out and
the command reports how many it skipped. The written files copy each task's answer key, so they
stay under outputs/. The runner looks for each task's database folder beside the task file, so a
rerun task file written elsewhere needs those folders linked beside it, which
`python -m interactive_text2sql.experiment` does for its own reruns.

Usage, from the repo root:
    uv run python -m interactive_text2sql.reruns collect RUN/results.jsonl RUN/rerun_tasks.jsonl
    (run the runner on RUN/rerun_tasks.jsonl with the original settings and a new output folder)
    uv run python -m interactive_text2sql.reruns merge RUN/results.jsonl RERUN/results.jsonl \\
        RUN/results_merged.jsonl
"""

import json
import sys
from pathlib import Path

from interactive_text2sql.ledger import PROVIDER_REFUSAL, Ledger, summarize


def read_jsonl(path: Path) -> list[dict]:
    """Return the records of a JSON Lines file."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records to a JSON Lines file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def lost_to_infrastructure(record: dict) -> bool:
    """Return whether a task ended because a model call failed for a reason outside the agent."""
    return bool((record.get("ledger") or {}).get("infrastructure_failure"))


def refused_by_provider(record: dict) -> bool:
    """Return whether a task ended because the provider refused a prompt on policy grounds."""
    return (record.get("ledger") or {}).get("ended_by") == PROVIDER_REFUSAL


def collect(results: list[dict]) -> list[dict]:
    """Return the original tasks of every record lost to an infrastructure failure."""
    return [record["original_data"] for record in results if lost_to_infrastructure(record)]


def merge(results: list[dict], reruns: list[dict]) -> list[dict]:
    """Return the run's records with each rerun task's record put in place of the failed one."""
    replacements = {record["original_data"]["instance_id"]: record for record in reruns}
    return [replacements.get(record["original_data"]["instance_id"], record) for record in results]


def write_merged(out: Path, merged: list[dict]) -> tuple[Path, dict]:
    """Write merged records and their ledger summary and return the summary's path and contents."""
    write_jsonl(out, merged)
    summary = summarize([Ledger.from_dict(record.get("ledger")) for record in merged])
    metrics = out.with_name(out.stem + "_metrics.json")
    metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return metrics, summary


def main(argv: list[str]) -> int:
    """Collect a run's failed tasks or merge a rerun into it, and return the exit code."""
    if len(argv) == 3 and argv[0] == "collect":
        results = read_jsonl(Path(argv[1]))
        tasks = collect(results)
        write_jsonl(Path(argv[2]), tasks)
        print(f"{len(tasks)} tasks to rerun: {', '.join(t['instance_id'] for t in tasks)}")
        refused = [r["original_data"]["instance_id"] for r in results if refused_by_provider(r)]
        print(
            f"Skipped {len(refused)} tasks the provider refused, which a rerun cannot change"
            + (f": {', '.join(refused)}" if refused else "")
        )
    elif len(argv) == 4 and argv[0] == "merge":
        merged = merge(read_jsonl(Path(argv[1])), read_jsonl(Path(argv[2])))
        out = Path(argv[3])
        metrics, summary = write_merged(out, merged)
        print(f"Wrote {len(merged)} records to {out} and the ledger summary to {metrics}")
        print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=2))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
