"""Run the single-shot baselines from the command line.

    uv run python -m interactive_text2sql.single_shot run --split pilot --gold
    uv run python -m interactive_text2sql.single_shot run --split pilot \\
        --base-url http://localhost:11434/v1 --model qwen2.5-coder-7b-32k [--oracle]
    uv run python -m interactive_text2sql.single_shot run --split dev ... --oracle --withhold-each
    uv run python -m interactive_text2sql.single_shot run --split dev ... --samples 18 \\
        --temperature 0.7
    uv run python -m interactive_text2sql.single_shot grade outputs/single_shot/<run>

`run` generates and then grades, `generate` only generates, and `grade` rescores a finished run.
"""

import argparse
import os
import sys
from pathlib import Path

from interactive_text2sql.commands import repo_root
from interactive_text2sql.single_shot.client import resolve_endpoint
from interactive_text2sql.single_shot.run import (
    DATA_DIR,
    OUTPUT_ROOT,
    SPLITS,
    default_run_name,
    generate,
    grade,
    select_tasks,
    system_name,
)


def absolute(path: str | None) -> Path | None:
    """Return a user-given path as absolute, because the command then moves to the repo root."""
    return Path(path).resolve() if path else None


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    root = argparse.ArgumentParser(
        prog="python -m interactive_text2sql.single_shot",
        description="S0 and S0-oracle: one prompt and one SQL query per task, graded offline.",
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "generate predictions, then grade them"),
        ("generate", "generate predictions without grading"),
    ):
        command = commands.add_parser(name, help=text)
        tasks = command.add_mutually_exclusive_group(required=True)
        tasks.add_argument("--split", choices=SPLITS, help="pilot (20), dev (80) or test (220)")
        tasks.add_argument("--tasks", help="a task JSONL file to run instead of a split")
        command.add_argument("--limit", type=int, help="run only the first N tasks")
        command.add_argument("--oracle", action="store_true", help="run S0-oracle instead of S0")
        command.add_argument(
            "--column-meanings", action="store_true", help="add column meanings to the prompt"
        )
        command.add_argument(
            "--gold", action="store_true", help="submit the reference SQL to check the setup"
        )
        command.add_argument("--base-url", help="OpenAI-compatible endpoint, such as .../v1")
        command.add_argument("--model", help="model name as your server expects it")
        command.add_argument("--api-key", help="only for hosted APIs; local servers need none")
        command.add_argument("--max-tokens", type=int, default=2048, help="reply length limit")
        command.add_argument(
            "--temperature", type=float, default=0.0, help="sampling temperature for every call"
        )
        command.add_argument(
            "--samples",
            type=int,
            default=1,
            help="replies per task for S0-sample, which submits the most common result",
        )
        command.add_argument(
            "--withhold-each",
            action="store_true",
            help="with --oracle, score each task once per ambiguity with that one fact withheld",
        )
        command.add_argument("--workers", type=int, default=1, help="parallel model calls")
        command.add_argument("--name", help="run folder under outputs/single_shot/")
        command.add_argument("--data-dir", help=f"benchmark folder (default {DATA_DIR})")
    command = commands.add_parser("grade", help="grade or regrade a finished run")
    command.add_argument("run_dir", help="the run folder, such as outputs/single_shot/s0_...")
    command.add_argument("--data-dir", help=f"benchmark folder (default {DATA_DIR})")
    return root


def main(argv: list[str] | None = None) -> int:
    """Run the command given on the command line and return the exit code."""
    args = parser().parse_args(argv)
    run_dir = absolute(getattr(args, "run_dir", None))
    tasks_file = absolute(getattr(args, "tasks", None))
    data_dir = absolute(args.data_dir)
    # The data and output paths are relative to the repo root, so the command works from any
    # folder in it, as the split command does
    os.chdir(repo_root())
    data_dir = data_dir or DATA_DIR
    try:
        if args.command == "grade":
            grade(run_dir, data_dir)
            return 0
        endpoint = None
        if not args.gold:
            endpoint = resolve_endpoint(
                args.base_url, args.model, args.api_key, env_file=Path(".env")
            )
        tasks, source = select_tasks(args.split, tasks_file, args.limit)
        system = system_name(args.oracle, args.gold, args.withhold_each, args.samples)
        name = args.name or default_run_name(
            system, endpoint.model if endpoint else None, args.split, args.limit
        )
        out_dir = generate(
            tasks,
            OUTPUT_ROOT / name,
            source,
            endpoint=endpoint,
            oracle=args.oracle,
            column_meanings=args.column_meanings,
            gold=args.gold,
            max_tokens=args.max_tokens,
            workers=args.workers,
            split=args.split,
            data_dir=data_dir,
            temperature=args.temperature,
            samples=args.samples,
            withhold_each=args.withhold_each,
        )
        if args.command == "run":
            grade(out_dir, data_dir)
    except (OSError, PermissionError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
