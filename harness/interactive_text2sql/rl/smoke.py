"""Read a verl training log and say whether a smoke run did what it should.

verl prints one line of metrics per training step. One step is enough to show that Ray started
the workers, vLLM generated the rollouts, GRPO turned their rewards into advantages and the FSDP
actor took an optimizer step, so this module finds the last step line and checks the numbers that
only appear when each of those happened.

Usage:
    python -m interactive_text2sql.rl.smoke gsm8k outputs/verl/gsm8k/train.log
"""

import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

STEP_LINE = re.compile(r"step:(\d+) - (.*)")
# Values print as plain numbers or wrapped by numpy, as in np.float64(0.5)
NUMBER = re.compile(r"^(?:np\.\w+\()?(-?(?:[\d.]+(?:e[+-]?\d+)?|inf|nan))\)?$", re.IGNORECASE)
# The ledger's reward is at most 1. A failed task spends at most its budget and one more
# submission, which on the smallest budget of 6 keeps the reward above -0.5.
REWARD_RANGE = (-0.5, 1.0)

Check = tuple[str, tuple[str, ...], Callable[..., bool]]
SHARED: list[Check] = [
    ("Ray ran one training step", ("training/global_step",), lambda step: step == 1),
    (
        "vLLM generated the rollouts",
        ("timing_s/gen", "response_length/mean"),
        lambda seconds, length: seconds > 0 and length > 0,
    ),
    (
        "FSDP actor took an optimizer step",
        ("timing_s/update_actor", "actor/lr", "actor/grad_norm"),
        lambda seconds, rate, norm: seconds > 0 and rate > 0 and math.isfinite(norm),
    ),
]
CHECKS: dict[str, list[Check]] = {
    "gsm8k": [
        *SHARED,
        (
            "GRPO advantages differ within the batch",
            ("critic/advantages/max", "critic/advantages/min"),
            lambda high, low: high > low,
        ),
        ("The update changed the parameters", ("actor/grad_norm",), lambda norm: norm > 0),
    ],
    "toy": [
        *SHARED,
        ("The agent loop ran more than one turn", ("num_turns/mean",), lambda turns: turns > 2),
        (
            "Rewards are in the ledger's range",
            ("critic/score/min", "critic/score/max"),
            lambda low, high: REWARD_RANGE[0] <= low <= high <= REWARD_RANGE[1],
        ),
    ],
}


def last_step_metrics(log: str) -> dict[str, float]:
    """Return the metrics of the last training step a log reports, or an empty dict."""
    lines = [match for match in map(STEP_LINE.search, log.splitlines()) if match]
    if not lines:
        return {}
    metrics = {}
    for item in lines[-1].group(2).split(" - "):
        name, _, value = item.rpartition(":")
        number = NUMBER.match(value.strip())
        if name and number:
            metrics[name] = float(number.group(1))
    return metrics


def report(run: str, metrics: dict[str, float]) -> list[tuple[bool, str]]:
    """Return each check of a run with whether it passed and the numbers behind it."""
    results = []
    for label, names, passes in CHECKS[run]:
        missing = [name for name in names if name not in metrics]
        if missing:
            results.append((False, f"{label}: {', '.join(missing)} not in the log"))
            continue
        values = [metrics[name] for name in names]
        shown = ", ".join(f"{name}={value:g}" for name, value in zip(names, values, strict=True))
        results.append((bool(passes(*values)), f"{label}: {shown}"))
    return results


def main(argv: list[str]) -> int:
    """Print the checks for one run's log and return 0 only when all of them pass."""
    if len(argv) != 2 or argv[0] not in CHECKS:
        print(__doc__)
        return 2
    metrics = last_step_metrics(Path(argv[1]).read_text(errors="replace"))
    if not metrics:
        print(f"FAIL  No training step in {argv[1]}, so the run stopped before its first update.")
        return 1
    results = report(argv[0], metrics)
    for passed, line in results:
        print(f"{'PASS' if passed else 'FAIL'}  {line}")
    return 0 if all(passed for passed, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
