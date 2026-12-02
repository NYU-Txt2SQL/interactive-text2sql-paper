"""Generate single-shot predictions, grade them offline and summarize a run.

Generation and grading are separate steps, so a run can be regraded without new model calls when
the answer key changes. Each run lives in its own folder under outputs/single_shot/, where
config.json holds the settings and task ids, predictions.jsonl and grades.jsonl hold one line per
task, and metrics.json holds the success rate over tasks without a failed call and the ledger.
"""

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from interactive_text2sql.ledger import Ledger
from interactive_text2sql.ledger import summarize as summarize_ledgers
from interactive_text2sql.model_settings import chat_template_kwargs
from interactive_text2sql.single_shot.client import Endpoint, complete, is_local, make_client
from interactive_text2sql.single_shot.extract import extract_sql
from interactive_text2sql.single_shot.prompts import (
    PROMPT_VERSION,
    build_messages,
    priced_ambiguities,
)
from interactive_text2sql.single_shot.vendored import result_key, sql_error, submit
from interactive_text2sql.splits import SOURCE, load_tasks, pilot_tasks, read_tasks

DATA_DIR = Path("data/mini-interact")
OUTPUT_ROOT = Path("outputs/single_shot")
SPLITS = ("pilot", "dev", "test")
# Settings that must match before a run folder is resumed, so one run never mixes two setups
RESUME_KEYS = (
    "system",
    "prompt_version",
    "model",
    "oracle",
    "column_meanings",
    "max_tokens",
    "temperature",
    "samples",
    "withhold_each",
    "chat_template_kwargs",
    "instance_ids",
)
# Values a run folder written before these settings existed had in effect
RESUME_DEFAULTS = {
    "temperature": 0.0,
    "samples": 1,
    "withhold_each": False,
    "chat_template_kwargs": None,
}
# A withheld-ambiguity run scores each task once per ambiguity, under ids like alien_1#withheld-0
WITHHELD_MARK = "#withheld-"
# Ordinary schema and JSON text runs about 3 to 4 characters per token, so far more characters
# per counted token means the server dropped part of the prompt to fit its context window
TRUNCATION_CHARS_PER_TOKEN = 6


def system_name(
    oracle: bool = False, gold: bool = False, withhold_each: bool = False, samples: int = 1
) -> str:
    """Return the system label a run records, such as S0, S0-oracle or S0-sample."""
    if gold:
        return "gold"
    if oracle:
        return "S0-oracle-withheld" if withhold_each else "S0-oracle"
    return "S0-sample" if samples > 1 else "S0"


def task_id(instance_id: str) -> str:
    """Return the benchmark task an id scores, which differs from the id in a withheld run."""
    return instance_id.split(WITHHELD_MARK)[0]


def run_units(tasks: list[dict], withhold_each: bool) -> list[tuple[dict, dict | None, str]]:
    """Return each scored unit as its task, the ambiguity it withholds and its id.

    Without withholding, each task is one unit. With it, each of a task's critical and knowledge
    ambiguities is withheld in turn, so a task with three of them becomes three units.
    """
    if not withhold_each:
        return [(task, None, task["instance_id"]) for task in tasks]
    return [
        (task, item, f"{task['instance_id']}{WITHHELD_MARK}{index}")
        for task in tasks
        for index, item in enumerate(priced_ambiguities(task))
    ]


def withheld_label(task: dict, item: dict, instance_id: str) -> dict:
    """Return which ambiguity a unit withholds, for the value-of-information analysis."""
    critical = (task.get("user_query_ambiguity") or {}).get("critical_ambiguity", [])
    return {
        "index": int(instance_id.split(WITHHELD_MARK)[1]),
        "kind": "critical" if any(item is entry for entry in critical) else "knowledge",
        "term": item.get("term"),
    }


def vote(sqls: list[str | None], task: dict, data_dir: Path) -> tuple[int | None, list]:
    """Return the index of the SQL whose result is most common, and each SQL's result key.

    SQL that fails to run gets no vote. When none runs, the first extracted SQL is submitted, so
    the grader records the failure. Ties go to the result that appeared first.
    """
    keys = [result_key(sql, task, data_dir) if sql else None for sql in sqls]
    counts = Counter(key for key in keys if key is not None)
    if not counts:
        first = next((index for index, sql in enumerate(sqls) if sql), None)
        return first, keys
    best = max(counts.values())
    winner = next(key for key in keys if key is not None and counts[key] == best)
    return keys.index(winner), keys


def select_tasks(
    split: str | None = None,
    tasks_file: Path | None = None,
    limit: int | None = None,
    source: Path = SOURCE,
) -> tuple[list[dict], Path]:
    """Return the tasks to run and the file that holds their answer key.

    A split is filtered from the merged task file with the team's database split, so no split
    files need writing first. The test split stays locked unless ALLOW_TEST_SPLIT=1.
    """
    if tasks_file is not None:
        tasks, path = read_tasks(tasks_file), tasks_file
    elif split == "pilot":
        tasks, path = pilot_tasks(load_tasks("dev", source)), source
    elif split in ("dev", "test"):
        tasks, path = load_tasks(split, source), source
    else:
        raise ValueError(f"Choose --split {', '.join(SPLITS)} or pass --tasks.")
    return (tasks[:limit] if limit else tasks), path


def default_run_name(
    system: str, model: str | None, split: str | None, limit: int | None = None
) -> str:
    """Return a stable folder name, so rerunning the same command resumes the same run."""
    parts = [system.lower().replace("-", "")]
    if model:
        parts.append(re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-").lower())
    parts.append(split or "tasks")
    if limit:
        parts.append(f"first{limit}")
    return "_".join(parts)


def read_jsonl(path: Path) -> list[dict]:
    """Return every record in a JSON Lines file, or an empty list when it does not exist."""
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256, which identifies the task file and answer key a run used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    """Return the checked-out commit, or None outside a git checkout."""
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or None


def check_resumable(out_dir: Path, config: dict) -> None:
    """Write the run's config, or check that an existing run used the same settings."""
    path = out_dir / "config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        changed = [
            key
            for key in RESUME_KEYS
            if saved.get(key, RESUME_DEFAULTS.get(key)) != config.get(key, RESUME_DEFAULTS.get(key))
        ]
        if changed:
            raise ValueError(
                f"{out_dir} holds a run with different {', '.join(changed)}. "
                "Pass a new --name, or delete that folder to start over."
            )
        return
    path.write_text(json.dumps(config, indent=2) + "\n")


def generate(
    tasks: list[dict],
    out_dir: Path,
    source: Path,
    endpoint: Endpoint | None = None,
    oracle: bool = False,
    column_meanings: bool = False,
    gold: bool = False,
    max_tokens: int = 2048,
    workers: int = 1,
    split: str | None = None,
    data_dir: Path = DATA_DIR,
    log: Callable[[str], None] = print,
    temperature: float = 0.0,
    samples: int = 1,
    withhold_each: bool = False,
) -> Path:
    """Write one prediction per task to out_dir/predictions.jsonl and return the folder.

    Tasks already in predictions.jsonl are skipped, so an interrupted run continues where it
    stopped. A gold run submits each task's reference SQL instead of calling a model, which checks
    the data, the prompts and the grader without spending anything. With samples above 1, each
    task gets that many replies and the one whose result is most common is submitted. With
    withhold_each, an oracle run scores each task once per critical or knowledge ambiguity, with
    that one fact left out of the prompt.
    """
    if not gold and endpoint is None:
        raise ValueError("A model run needs an endpoint. Pass --base-url and --model.")
    if withhold_each and not oracle:
        raise ValueError("Withholding one ambiguity at a time needs an oracle run.")
    if samples > 1 and (oracle or gold):
        raise ValueError("Sampling several replies applies to S0 only.")
    system = system_name(oracle, gold, withhold_each, samples)
    # Local servers run Qwen with thinking off, as the S2 agent does, and hosted APIs get nothing
    template_kwargs = chat_template_kwargs() if endpoint and is_local(endpoint) else None
    units = run_units(tasks, withhold_each)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_resumable(
        out_dir,
        {
            "system": system,
            "prompt_version": PROMPT_VERSION,
            "model": None if gold else endpoint.model,
            "base_url": None if gold else endpoint.base_url,
            "oracle": oracle,
            "column_meanings": column_meanings,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "samples": samples,
            "withhold_each": withhold_each,
            "chat_template_kwargs": template_kwargs,
            "split": split,
            "source": str(source),
            "source_sha256": file_sha256(source),
            "git_commit": git_commit(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "instance_ids": [unit_id for _, _, unit_id in units],
        },
    )
    predictions = out_dir / "predictions.jsonl"
    done = {record["instance_id"] for record in read_jsonl(predictions)}
    todo = [unit for unit in units if unit[2] not in done]
    log(f"{system}: {len(units)} units, {len(done)} done before, {len(todo)} to go -> {out_dir}")

    # Prompts are built on this thread because the vendored handler caches one SQLite connection
    # per database, and SQLite connections cannot be shared across threads
    prepared = [
        (task, withheld, unit_id, build_messages(task, data_dir, oracle, column_meanings, withheld))
        for task, withheld, unit_id in todo
    ]
    client = None if gold else make_client(endpoint)

    def ask(messages: list[dict]) -> dict:
        return complete(client, endpoint.model, messages, max_tokens, temperature, template_kwargs)

    def predict(item: tuple[dict, dict | None, str, list[dict]]) -> dict:
        task, withheld, unit_id, messages = item
        extra = {}
        if gold:
            result = {
                "response": None,
                "error": None,
                "latency_s": 0.0,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
            sql = task["sol_sql"]
        elif samples == 1:
            result = ask(messages)
            sql = extract_sql(result["response"])
        else:
            calls = [ask(messages) for _ in range(samples)]
            sqls = [extract_sql(call["response"]) for call in calls]
            chosen, keys = vote(sqls, task, data_dir)
            sql = sqls[chosen] if chosen is not None else None
            failed = [call["error"] for call in calls if call["error"]]
            result = {
                "response": calls[chosen]["response"] if chosen is not None else None,
                "error": failed[0] if failed else None,
                "latency_s": round(sum(call["latency_s"] for call in calls), 2),
                "prompt_tokens": sum(call["prompt_tokens"] or 0 for call in calls) or None,
                "completion_tokens": sum(call["completion_tokens"] or 0 for call in calls) or None,
            }
            extra = {
                "chosen": chosen,
                "votes": keys.count(keys[chosen]) if chosen is not None and keys[chosen] else 0,
                "samples": [
                    {**call, "sql": sql_text, "runs": key is not None}
                    for call, sql_text, key in zip(calls, sqls, keys, strict=True)
                ],
            }
        if withheld is not None:
            extra["withheld"] = withheld_label(task, withheld, unit_id)
        return {
            "instance_id": unit_id,
            "task_id": task["instance_id"],
            "database": task["selected_database"],
            "system": system,
            "sql": sql,
            **result,
            **extra,
            "prompt_chars": sum(len(message["content"]) for message in messages),
            "messages": messages,
        }

    with predictions.open("a") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for number, record in enumerate(pool.map(predict, prepared), start=len(done) + 1):
            # One flushed line per task, so a crash loses at most the task in progress
            f.write(json.dumps(record) + "\n")
            f.flush()
            log(progress_line(number, len(units), record))
    return out_dir


def progress_line(number: int, total: int, record: dict) -> str:
    """Return one task's progress line, warning when the server seems to have cut the prompt."""
    status = "error" if record["error"] else ("sql" if record["sql"] else "no sql")
    line = f"[{number}/{total}] {record['instance_id']}: {status}, {record['latency_s']}s"
    tokens = record["prompt_tokens"]
    if tokens:
        line += f", {tokens} prompt tokens"
        if record["prompt_chars"] / tokens > TRUNCATION_CHARS_PER_TOKEN:
            line += " (prompt looks cut: start the server with a context of at least 32768)"
    if record["error"]:
        line += f"\n    {record['error'][:300]}"
    return line


def failure_type(message: str) -> str:
    """Classify a failed submission from the grader's message."""
    if "Error executing submitted SQL" in message:
        return "exec_error"
    if "timed out" in message:
        return "timeout"
    if "Error processing submission" in message:
        return "grader_error"
    return "wrong_result"


def task_ledger(record: dict | None, passed: bool, submitted: bool, gold: bool = False) -> Ledger:
    """Return one task's ledger, which holds its model call and its single submission."""
    ledger = Ledger()
    # A gold run makes no model call, and single-shot systems spend no benchmark budget
    if record is not None and not gold:
        # S0-sample makes several calls per task, and each one is charged
        for call in record.get("samples") or [record]:
            usage = {
                "prompt_tokens": call["prompt_tokens"],
                "completion_tokens": call["completion_tokens"],
            }
            ledger.record_call("agent", usage, call["latency_s"], failed=bool(call["error"]))
    if submitted:
        ledger.record_submission(passed)
    return ledger


def grade(out_dir: Path, data_dir: Path = DATA_DIR, log: Callable[[str], None] = print) -> dict:
    """Grade every prediction in a run folder with the S2 grader and return the metrics.

    Grading always reads the current answer key, so rerunning it after the key changes rescores
    the same predictions. Tasks without a prediction count as failures, while a failed model call
    is left out of the scores so the task can be rerun, as in the S2 runner.
    """
    config = json.loads((out_dir / "config.json").read_text())
    source = Path(config["source"])
    answer_key = {task["instance_id"]: task for task in read_tasks(source)}
    predictions = {
        record["instance_id"]: record for record in read_jsonl(out_dir / "predictions.jsonl")
    }

    grades = []
    ledgers = []
    for instance_id in config["instance_ids"]:
        if task_id(instance_id) not in answer_key:
            raise ValueError(f"{source} has no task {instance_id}, so the run cannot be graded.")
        record = predictions.get(instance_id)
        passed, message, detail = False, "", ""
        submitted = False
        if record is None:
            failure = "missing"
        elif not record["sql"]:
            failure = "api_error" if record["error"] else "no_sql"
        else:
            task = answer_key[task_id(instance_id)]
            passed, message = submit(record["sql"], task, data_dir)
            submitted = True
            failure = None if passed else failure_type(message)
            if failure == "exec_error":
                detail = sql_error(record["sql"], task, data_dir)
        ledger = task_ledger(record, passed, submitted, gold=config["system"] == "gold")
        ledgers.append(ledger)
        grades.append(
            {
                "instance_id": instance_id,
                **({"withheld": record["withheld"]} if record and "withheld" in record else {}),
                "passed": passed,
                "failure": failure,
                "message": message,
                "sql_error": detail,
                "ledger": ledger.to_dict(),
            }
        )

    with (out_dir / "grades.jsonl").open("w") as f:
        f.writelines(json.dumps(grade) + "\n" for grade in grades)
    metrics = summarize(config, list(predictions.values()), grades, ledgers, file_sha256(source))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log(summary_line(metrics, out_dir))
    return metrics


def mean(values: list) -> float | None:
    """Return the mean of the values that are present, or None when none are."""
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 2) if present else None


def summarize(
    config: dict,
    predictions: list[dict],
    grades: list[dict],
    ledgers: list[Ledger],
    key_sha256: str,
) -> dict:
    """Return a run's metrics, with the success rate taken over tasks without a failed call."""
    total = len(grades)
    passed = sum(grade["passed"] for grade in grades)
    ledger = summarize_ledgers(ledgers)
    scored = ledger["scored_tasks"]
    return {
        "system": config["system"],
        "model": config["model"],
        "split": config["split"],
        "tasks": total,
        "scored_tasks": scored,
        "infrastructure_failures": ledger["infrastructure_failures"],
        "passed": passed,
        "success_rate": round(passed / scored, 4) if scored else 0.0,
        "failures": dict(Counter(grade["failure"] for grade in grades if grade["failure"])),
        # Single-shot systems never call a tool or the user, so they spend no benchmark budget
        "interaction_cost": 0,
        "mean_latency_s": mean([record["latency_s"] for record in predictions]),
        "mean_prompt_tokens": mean([record["prompt_tokens"] for record in predictions]),
        "mean_completion_tokens": mean([record["completion_tokens"] for record in predictions]),
        "ledger": ledger,
        "answer_key_sha256": key_sha256,
        "graded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def summary_line(metrics: dict, out_dir: Path) -> str:
    """Return a one-line summary of a graded run."""
    failures = ", ".join(f"{kind} {count}" for kind, count in sorted(metrics["failures"].items()))
    return (
        f"{metrics['system']}: {metrics['passed']}/{metrics['scored_tasks']} passed "
        f"(SR {metrics['success_rate']:.1%})"
        + (f"; failures: {failures}" if failures else "")
        + f" -> {out_dir / 'metrics.json'}"
    )
