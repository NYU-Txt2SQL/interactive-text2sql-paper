"""Run a frozen system on a task file at one or more patience levels and print its summary.

    uv run --env-file .env python -m interactive_text2sql.experiment run --system S2 \\
        --tasks data/bird/dev/bird_dev_sample100.jsonl --patience 0 6 14 --out outputs/<name>
    uv run python -m interactive_text2sql.experiment run --system S0 \\
        --tasks data/mini-interact/mini_interact_dev.jsonl --out outputs/<name> --dry-run
    uv run python -m interactive_text2sql.experiment list

Every setting comes from systems.py, so the command takes only the system, the task file, the
patience levels and the output folder. An interactive system writes one folder per patience level,
<out>/patience<p>, and a single-shot system, which has no budget, writes <out> itself. Each folder
gets experiment.json with the commit, the task file's SHA-256, the resolved settings and the exact
command, written before the run starts. The command refuses a worktree with uncommitted changes
unless --allow-dirty is given, refuses mini-interact test tasks unless ALLOW_TEST_SPLIT=1, and
starts no model server: it checks that the server the system names is up and serves its model.

Tasks an interactive run loses to infrastructure failures are rerun in <folder>/rerun<k> and merged
into results_merged.jsonl with reruns.py, which `stats` then reads in place of results.jsonl. The
local server's key is read from LOCAL_OPENAI_API_KEY and the simulator's from OPENAI_API_KEY, so
neither appears in the command line or the record.
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from interactive_text2sql import reruns, stats
from interactive_text2sql.commands import repo_root
from interactive_text2sql.hpc import RUNNER, request_json
from interactive_text2sql.splits import UNLOCK, is_locked_test, read_tasks
from interactive_text2sql.systems import SYSTEMS, InteractiveSystem, System, get_system

SINGLE_SHOT = "interactive_text2sql.single_shot"
RECORD = "experiment.json"
RERUN_ROUNDS = 2
# Passed through from the launcher's environment by name, never written to a file or the screen
SECRET_VARIABLES = ("LOCAL_OPENAI_API_KEY", "OPENAI_API_KEY")


@dataclass
class Unit:
    """Hold one run of the experiment: a system at one patience level, its folder and command."""

    system: System
    patience: int | None
    folder: Path
    command: list[str]
    environment: dict[str, str]


def now() -> str:
    """Return the current UTC time in ISO format, to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_sha256(path: Path) -> str:
    """Return the SHA-256 of an adapter file, or of every file in an adapter folder."""
    if path.is_file():
        return file_sha256(path)
    # A PEFT adapter is a folder, so its hash covers each file's relative path and content
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(f"{file.relative_to(path)}\0{file_sha256(file)}\n".encode())
    return digest.hexdigest()


def git_state(root: Path) -> dict:
    """Return the checked-out commit and the uncommitted changes, untracked files included."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout

    changes = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(changes), "changes": changes}


def check_tasks(path: Path) -> dict:
    """Check a task file's lines, test-split lock and databases, and return what identifies it.

    The runner and the single-shot grader find each task's database in a folder named after it
    beside the task file, so a missing one is reported here before any model is called.
    """
    tasks = read_tasks(path)
    if not tasks:
        raise ValueError(f"{path} holds no tasks.")
    # Same rule as the HPC launcher: only the known test databases are locked, so BIRD files run
    if os.environ.get(UNLOCK) != "1":
        for number, task in enumerate(tasks, start=1):
            if is_locked_test(task["selected_database"]):
                raise PermissionError(
                    f"Line {number} of {path} belongs to the locked mini-interact test split. "
                    f"Set {UNLOCK}=1 only for the final test runs."
                )
    databases = sorted({task["selected_database"] for task in tasks})
    for name in databases:
        if not (path.parent / name / f"{name}.sqlite").is_file():
            raise FileNotFoundError(f"No database {path.parent / name / name}.sqlite for {path}.")
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "tasks": len(tasks),
        "databases": databases,
    }


def interactive_command(
    system: InteractiveSystem, tasks: Path, folder: Path, patience: int, resume: bool = False
) -> list[str]:
    """Return the runner command that runs an interactive system on a task file."""
    command = [
        sys.executable,
        "-m",
        RUNNER,
        "--mini_interact",
        "--data_path",
        str(tasks),
        "--output_path",
        str(folder / "results.jsonl"),
        "--log_file",
        str(folder / "experiment.log"),
        "--agent_model",
        f"local/{system.served_model}",
        "--agent_temperature",
        str(system.agent_temperature),
        "--user_model",
        system.user_model,
        "--user_sim_mode",
        system.user_sim_mode,
        "--user_sim_prompt_version",
        system.user_sim_prompt_version,
        "--num_threads",
        str(system.num_threads),
        "--user_num_threads",
        str(system.user_num_threads),
        "--agent_max_tokens",
        str(system.agent_max_tokens),
        "--user_max_tokens",
        str(system.user_max_tokens),
        "--max_turns",
        str(system.max_turns),
        "--user_patience_budget",
        str(patience),
        "--context_mode",
        system.context_mode,
    ]
    if system.agent_reasoning_effort is not None:
        command += ["--agent_reasoning_effort", system.agent_reasoning_effort]
    if system.user_reasoning_effort is not None:
        command += ["--user_reasoning_effort", system.user_reasoning_effort]
    if system.user_temperature is not None:
        command += ["--user_temperature", str(system.user_temperature)]
    if resume:
        command.append("--resume")
    return command


def single_shot_command(system: System, tasks: Path, folder: Path) -> list[str]:
    """Return the single-shot command that generates and grades a system's answers."""
    command = [
        sys.executable,
        "-m",
        SINGLE_SHOT,
        "run",
        "--tasks",
        str(tasks),
        "--data-dir",
        str(tasks.parent),
        # An absolute name puts the run folder where it is given instead of under outputs/
        "--name",
        str(folder),
        "--base-url",
        system.base_url,
        "--model",
        system.served_model,
        "--max-tokens",
        str(system.max_tokens),
        "--temperature",
        str(system.temperature),
        "--samples",
        str(system.samples),
        "--workers",
        str(system.workers),
    ]
    if system.oracle:
        command.append("--oracle")
    if system.column_meanings:
        command.append("--column-meanings")
    return command


def launcher_environment(system: System) -> dict[str, str]:
    """Return the environment variables, none secret, that the launcher sets for a system."""
    # Set from the frozen settings, so a stray export cannot turn thinking on for a reported run
    environment = {"LOCAL_CHAT_TEMPLATE_KWARGS": json.dumps(system.chat_template_kwargs)}
    if system.kind == "interactive":
        environment["LOCAL_OPENAI_BASE_URL"] = system.base_url
    return environment


def plan(system: System, tasks: Path, patience: list[int], out: Path, resume: bool) -> list[Unit]:
    """Return the runs that cover every requested patience level, one output folder each."""
    environment = launcher_environment(system)
    if system.kind == "single_shot":
        command = single_shot_command(system, tasks, out)
        return [Unit(system, None, out, command, environment)]
    units = []
    for level in patience:
        folder = out / f"patience{level}"
        command = interactive_command(system, tasks, folder, level, resume)
        units.append(Unit(system, level, folder, command, environment))
    return units


def build_record(unit: Unit, tasks: dict, git: dict, adapter: str | None, arguments: dict) -> dict:
    """Return the record saved beside a run: commit, task file, settings and exact command."""
    return {
        "frozen": {
            "system": unit.system.name,
            "settings": asdict(unit.system),
            "patience": unit.patience,
            "tasks_sha256": tasks["sha256"],
            "git_commit": git["commit"],
            "adapter_sha256": adapter,
            "allow_test_split": os.environ.get(UNLOCK) == "1",
        },
        "tasks": tasks,
        "git": git,
        "command": unit.command,
        "environment": unit.environment,
        "secrets_from_environment": list(SECRET_VARIABLES),
        "rerun_rounds": RERUN_ROUNDS if unit.system.kind == "interactive" else 0,
        "arguments": arguments,
        "started": now(),
    }


def check_folder(folder: Path, record: dict, resume: bool) -> dict | None:
    """Check that a run can start or resume in a folder, and return the record saved there.

    A new run needs an empty folder. A resumed run needs the saved record to match its settings,
    commit and task file, and a folder the interrupted run never reached may be empty.
    """
    path = folder / RECORD
    if resume and path.is_file():
        saved = json.loads(path.read_text())
        if saved["frozen"] != record["frozen"]:
            raise ValueError(
                f"{folder} holds a run with different settings, commit or task file, so it "
                "cannot be resumed with these."
            )
        return saved
    if folder.exists() and any(folder.iterdir()):
        hint = "" if resume else " Use a new --out folder, or --resume to continue a run."
        raise FileExistsError(f"{folder} is not empty and holds no run to resume.{hint}")
    return None


def write_record(folder: Path, record: dict, resume: bool) -> None:
    """Write the run record, keeping the first start time and listing each resume."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / RECORD
    if resume and path.is_file():
        saved = json.loads(path.read_text())
        record = {
            **record,
            "started": saved["started"],
            "resumed": [*saved.get("resumed", []), record["started"]],
        }
    path.write_text(json.dumps(record, indent=2) + "\n")


def update_record(folder: Path, **fields) -> None:
    """Add fields to a saved run record."""
    path = folder / RECORD
    record = json.loads(path.read_text())
    record.update(fields)
    path.write_text(json.dumps(record, indent=2) + "\n")


def check_server(system: System) -> None:
    """Check that the server a system names is up and serves its model, without inference."""
    key = os.environ.get("LOCAL_OPENAI_API_KEY") or "local-no-key"
    url = f"{system.base_url.rstrip('/')}/models"
    try:
        served = {item["id"] for item in request_json(url, key).get("data", [])}
    except (URLError, OSError, ValueError) as error:
        raise RuntimeError(
            f"No {system.server} server answered at {url} ({error}). Start the server for "
            f"{system.name} first; this command does not start one."
        ) from None
    if system.served_model not in served:
        raise RuntimeError(
            f"The server at {system.base_url} serves {', '.join(sorted(served)) or 'no model'}, "
            f"not {system.served_model}."
        )


def check_keys(system: System) -> None:
    """Check that the simulator's API key is in the environment, without reading its value."""
    if (
        system.kind == "interactive"
        and system.user_sim_mode != "template"
        and not system.user_model.startswith("local/")
        and not os.environ.get("OPENAI_API_KEY", "").strip()
    ):
        raise ValueError(
            f"{system.user_model} needs OPENAI_API_KEY. Run the command through "
            "uv run --env-file .env."
        )


def child_environment(unit: Unit) -> dict[str, str]:
    """Return the environment a run's command gets: the caller's, plus the launcher's settings."""
    environment = {**os.environ, **unit.environment, "PYTHONUNBUFFERED": "1"}
    # The single-shot client reads a local server's key from S0_API_KEY
    if unit.system.kind == "single_shot" and os.environ.get("LOCAL_OPENAI_API_KEY"):
        environment["S0_API_KEY"] = os.environ["LOCAL_OPENAI_API_KEY"]
    return environment


def execute(command: list[str], environment: dict[str, str], log: Path) -> None:
    """Run a command with its output appended to a log file, raising if it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as file:
        code = subprocess.run(
            command, env=environment, stdout=file, stderr=subprocess.STDOUT
        ).returncode
    if code != 0:
        raise RuntimeError(f"{command[2]} exited with code {code}; see {log}.")


def link_databases(tasks: list[dict], source: Path, folder: Path) -> None:
    """Link each task's database folder beside a rerun task file, where the runner looks for it."""
    for name in sorted({task["selected_database"] for task in tasks}):
        link = folder / name
        if not link.exists():
            link.symlink_to((source.parent / name).resolve(), target_is_directory=True)


def rerun_failures(unit: Unit, tasks_path: Path, resume: bool) -> list[dict]:
    """Rerun the tasks a run lost to infrastructure failures and merge the new attempts in.

    Each round reruns what is still failed after the last merge, in its own folder, so the first
    run's files stay as written. The merged records go to results_merged.jsonl.
    """
    system = unit.system
    merged = reruns.read_jsonl(unit.folder / "results.jsonl")
    rounds = []
    for number in range(1, RERUN_ROUNDS + 1):
        failed = reruns.collect(merged)
        if not failed:
            break
        folder = unit.folder / f"rerun{number}"
        folder.mkdir(exist_ok=True)
        rerun_tasks = folder / "tasks.jsonl"
        reruns.write_jsonl(rerun_tasks, failed)
        link_databases(failed, tasks_path, folder)
        ids = [task["instance_id"] for task in failed]
        print(f"{system.name}: rerunning {len(ids)} tasks lost to infrastructure failures")
        resume_round = resume and (folder / "results.jsonl").exists()
        command = interactive_command(system, rerun_tasks, folder, unit.patience, resume_round)
        execute(command, child_environment(unit), folder / "stdout.log")
        merged = reruns.merge(merged, reruns.read_jsonl(folder / "results.jsonl"))
        rounds.append({"round": number, "folder": str(folder), "tasks": ids})
    if rounds:
        reruns.write_merged(unit.folder / "results_merged.jsonl", merged)
    still_failed = [task["instance_id"] for task in reruns.collect(merged)]
    if still_failed:
        print(
            f"{system.name}: {len(still_failed)} tasks still failed after {RERUN_ROUNDS} rerun "
            f"rounds and are left out of the score: {', '.join(still_failed)}",
            flush=True,
        )
    return rounds


def run_unit(unit: Unit, tasks_path: Path, resume: bool) -> dict:
    """Run one unit, rerun its infrastructure failures, and return its stats summary."""
    label = unit.system.name + ("" if unit.patience is None else f" at patience {unit.patience}")
    log = unit.folder / "stdout.log"
    print(f"{label}: running, output in {unit.folder}, log {log}", flush=True)
    execute(unit.command, child_environment(unit), log)
    rounds = rerun_failures(unit, tasks_path, resume) if unit.system.kind == "interactive" else []
    summary = stats.summary(unit.folder)
    update_record(unit.folder, finished=now(), reruns=rounds, summary=summary)
    return summary


def describe(units: list[Unit], tasks: dict, git: dict) -> None:
    """Print the resolved settings and the exact command line of every run, for a dry run."""
    system = units[0].system
    print(f"System {system.name}: {system.description}")
    print(json.dumps(asdict(system), indent=2))
    print(f"Tasks: {tasks['path']} ({tasks['tasks']} tasks, SHA-256 {tasks['sha256'][:16]})")
    print(f"Commit: {git['commit']}" + (" with uncommitted changes" if git["dirty"] else ""))
    print(f"Secrets passed through from the environment: {', '.join(SECRET_VARIABLES)}")
    for unit in units:
        level = "" if unit.patience is None else f", patience {unit.patience}"
        print(f"\n# {system.name}{level} -> {unit.folder}")
        variables = [f"{name}={value}" for name, value in unit.environment.items()]
        print(shlex.join(["env", *variables, *unit.command]))


def run(args: argparse.Namespace) -> int:
    """Resolve, check and run the requested experiment, and return the exit code."""
    tasks_path = Path(args.tasks).resolve()
    out = Path(args.out).resolve()
    # Relative paths in the commands it runs are relative to the repo root, as in single_shot
    root = repo_root()
    os.chdir(root)
    system = get_system(args.system)
    if system.kind == "single_shot" and args.patience:
        raise ValueError(f"{system.name} asks no questions, so it takes no --patience.")
    if system.kind == "interactive" and not args.patience:
        raise ValueError(f"{system.name} needs --patience, for example --patience 0 6 14.")
    if args.patience and (min(args.patience) < 0 or len(set(args.patience)) < len(args.patience)):
        raise ValueError("Patience levels must be distinct and at least 0.")
    tasks = check_tasks(tasks_path)
    git = git_state(root)
    if git["dirty"] and not args.allow_dirty:
        raise ValueError(
            f"The worktree has {len(git['changes'])} uncommitted changes, so the commit would not "
            "identify the code. Commit them, or pass --allow-dirty for a run that is not reported."
        )
    adapter = None
    if system.adapter:
        path = Path(system.adapter).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{system.name}'s adapter {path} does not exist.")
        adapter = adapter_sha256(path)
    units = plan(system, tasks_path, args.patience or [], out, args.resume)
    arguments = {
        "system": args.system,
        "tasks": str(tasks_path),
        "patience": args.patience,
        "out": str(out),
        "allow_dirty": args.allow_dirty,
        "resume": args.resume,
    }
    records, saved = {}, {}
    for unit in units:
        records[unit.folder] = build_record(unit, tasks, git, adapter, arguments)
        saved[unit.folder] = check_folder(unit.folder, records[unit.folder], args.resume)
    if args.dry_run:
        describe(units, tasks, git)
        return 0
    check_keys(system)
    check_server(system)
    summaries = []
    for unit in units:
        # A resumed experiment keeps the levels it already finished
        if saved[unit.folder] and "finished" in saved[unit.folder]:
            print(f"{unit.folder} finished on {saved[unit.folder]['finished']}; kept as it is")
            summaries.append(stats.summary(unit.folder))
            continue
        write_record(unit.folder, records[unit.folder], args.resume)
        summaries.append(run_unit(unit, tasks_path, args.resume))
    print(json.dumps(summaries, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    root = argparse.ArgumentParser(
        prog="python -m interactive_text2sql.experiment",
        description="Run a frozen system from systems.py on a task file and summarize it.",
    )
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print every frozen system's settings")
    command = commands.add_parser("run", help="run a frozen system on a task file")
    command.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    command.add_argument("--tasks", required=True, help="task JSONL file beside its databases")
    command.add_argument(
        "--patience", type=int, nargs="+", help="one or more levels, such as 0 6 14 (S2 only)"
    )
    command.add_argument("--out", required=True, help="output folder, which must be empty")
    command.add_argument(
        "--dry-run", action="store_true", help="check everything and print the commands only"
    )
    command.add_argument(
        "--allow-dirty", action="store_true", help="run with uncommitted changes in the worktree"
    )
    command.add_argument(
        "--resume", action="store_true", help="continue an interrupted run with the same settings"
    )
    return root


def main(argv: list[str] | None = None) -> int:
    """Run the command given on the command line and return the exit code."""
    args = parser().parse_args(argv)
    if args.command == "list":
        print(json.dumps({name: asdict(system) for name, system in SYSTEMS.items()}, indent=2))
        return 0
    try:
        return run(args)
    except (OSError, PermissionError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
