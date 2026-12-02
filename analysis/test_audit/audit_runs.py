"""Check each final run's recorded inputs, model server and settings against the environment freeze.

The script reads the expected task and database digests, GGUF and adapter hashes, llama.cpp commit and
server flags from ENVIRONMENT_FREEZE.md, and the expected system settings from systems.py. For each run
it compares experiment.json, the saved data digests (inputs.json), the server launch record and the
per-task ledgers with those values, prints one line per check and exits non-zero if any check fails.

Usage, from the repo root, with one --run per run folder (one patience level or one single-shot run):
  uv run python analysis/test_audit/audit_runs.py --commit FULL_SHA \\
      --run S2 RUN_FOLDER INPUTS_JSON SERVER_TXT --run S3-interaction RUN_FOLDER INPUTS_JSON SERVER_TXT
"""

import argparse
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

from interactive_text2sql.systems import get_system

FREEZE = Path("ENVIRONMENT_FREEZE.md")
SHA = r"`([0-9a-f]{64})`"
BASE_SYSTEMS = {"S0", "S0-oracle", "S0-sample", "S2"}
SIMULATOR = {
    "user_model": "gpt-6-luna",
    "user_sim_mode": "encoder_decoder",
    "user_sim_prompt_version": "v2",
    "user_reasoning_effort": "none",
    "user_temperature": 0.0,
}


def read_freeze(text: str) -> dict:
    """Return the frozen hashes, server build and flags parsed from the freeze document's tables."""
    frozen = {"gguf": {}, "adapter": {}, "tasks": {}}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        hashes = re.findall(SHA, line)
        label = cells[0].strip("`")
        if label == "Base model" and hashes:
            frozen["gguf"]["base"] = hashes[0]
        elif label in ("S3-interaction", "S3.1-interaction", "S4") and hashes:
            kind = "gguf" if "GGUF" in line else "adapter"
            frozen[kind][label] = hashes[0]
        elif label.endswith(".jsonl") and len(hashes) == 2:
            frozen["tasks"][hashes[0]] = {"file": label, "database_files": hashes[1]}
        elif label == "llama.cpp":
            frozen["llama_commit"] = re.search(r"`([0-9a-f]{40})`", line).group(1)
        elif label == "Server flags":
            frozen["flags"] = re.search(r"`([^`]+)`", cells[1]).group(1)
    return frozen


def read_server(path: Path) -> dict:
    """Return the GGUF hash, alias, llama.cpp commit and launch flags from a server launch record."""
    text = path.read_text()
    record = {
        "sha256": re.search(r"^sha256 (\S+)", text, re.M).group(1),
        "alias": re.search(r"^alias (\S+)", text, re.M).group(1),
        "commit": re.search(r"commit ([0-9a-f]+)\)", text).group(1),
    }
    flags = re.search(r"^flags (.+)$", text, re.M)
    record["launch"] = flags.group(1) if flags else text
    return record


def task_rows(run: Path) -> list[dict]:
    """Return the per-task rows of an interactive or single-shot run."""
    for name in ("results_merged.jsonl", "results.jsonl", "grades.jsonl"):
        if (run / name).exists():
            return [json.loads(line) for line in (run / name).open() if line.strip()]
    raise FileNotFoundError(f"{run} has no results or grades file")


def audit(
    system: str, run: Path, inputs: Path, server: Path, frozen: dict, tag_commit: str
) -> list:
    """Return (check, passed, detail) rows for one run."""
    experiment = json.loads((run / "experiment.json").read_text())
    expected = dataclasses.asdict(get_system(system))
    recorded = experiment["frozen"]["settings"]
    digest = json.loads(inputs.read_text())[0]
    launch = read_server(server)
    task_sha = experiment["tasks"]["sha256"]
    gguf_key = "base" if system in BASE_SYSTEMS else system
    rows = task_rows(run)
    infra = sum(bool(r["ledger"].get("infrastructure_failure")) for r in rows)
    simulators = {
        m for r in rows for m in r["ledger"].get("simulator", {}).get("served_models", [])
    }
    checks = [
        (
            "commit matches the frozen revision",
            experiment["git"]["commit"] == tag_commit,
            experiment["git"]["commit"][:9],
        ),
        (
            "clean worktree",
            experiment["git"]["dirty"] is False,
            str(experiment["git"]["changes"]),
        ),
        (
            "system recorded",
            experiment["frozen"]["system"] == system,
            experiment["frozen"]["system"],
        ),
        (
            "settings match systems.py",
            recorded == expected,
            ", ".join(k for k in expected if recorded.get(k) != expected[k]) or "all fields",
        ),
        (
            "task file is frozen",
            task_sha in frozen["tasks"],
            frozen["tasks"].get(task_sha, {}).get("file", task_sha[:8]),
        ),
        ("inputs.json task hash", digest["sha256"] == task_sha, digest["sha256"][:8]),
        (
            "database digest is frozen",
            digest["database_files"] == frozen["tasks"].get(task_sha, {}).get("database_files"),
            digest["database_files"][:8],
        ),
        (
            "GGUF hash is frozen",
            launch["sha256"] == frozen["gguf"].get(gguf_key),
            launch["sha256"][:8],
        ),
        ("served alias", launch["alias"] == recorded["served_model"], launch["alias"]),
        (
            "llama.cpp commit",
            frozen["llama_commit"].startswith(launch["commit"]),
            launch["commit"],
        ),
        ("server flags", frozen["flags"] in launch["launch"], frozen["flags"]),
        (
            "every task scored",
            len(rows) == experiment["tasks"]["tasks"],
            f"{len(rows)} rows",
        ),
        ("no infrastructure failures", infra == 0, str(infra)),
        (
            "simulator served model",
            simulators <= {SIMULATOR["user_model"]},
            ", ".join(sorted(simulators)) or "none called",
        ),
    ]
    # Single-shot systems have no simulated user, so the section 2 settings apply only to interactive runs.
    if recorded.get("kind") == "interactive":
        checks.append(
            (
                "simulator matches freeze section 2",
                all(recorded.get(k) == v for k, v in SIMULATOR.items()),
                recorded.get("user_model"),
            )
        )
    if system not in BASE_SYSTEMS:
        adapter = experiment["frozen"].get("adapter_sha256")
        checks.append(
            (
                "adapter hash is frozen",
                adapter == frozen["adapter"].get(system),
                (adapter or "none")[:8],
            )
        )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    revision = parser.add_mutually_exclusive_group(required=True)
    revision.add_argument("--tag", help="local git tag of the frozen environment")
    revision.add_argument("--commit", help="full SHA-1 of the original frozen commit")
    parser.add_argument(
        "--run",
        nargs=4,
        action="append",
        required=True,
        metavar=("SYSTEM", "RUN", "INPUTS_JSON", "SERVER_TXT"),
    )
    args = parser.parse_args()

    frozen = read_freeze(FREEZE.read_text())
    expected_commit = args.commit
    if expected_commit is None:
        expected_commit = subprocess.run(
            ["git", "rev-parse", f"{args.tag}^{{commit}}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", expected_commit) is None:
        parser.error("--commit requires a full 40-character SHA-1")
    failed = 0
    for system, run, inputs, server in args.run:
        checks = audit(system, Path(run), Path(inputs), Path(server), frozen, expected_commit)
        bad = [c for c in checks if not c[1]]
        failed += bool(bad)
        print(
            f"{'PASS' if not bad else 'FAIL'} {system:17} {run}  ({len(checks) - len(bad)}/{len(checks)} checks)"
        )
        for name, ok, detail in checks:
            if not ok:
                print(f"     failed: {name} ({detail})")
    print(f"{len(args.run) - failed} of {len(args.run)} runs pass every check")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
