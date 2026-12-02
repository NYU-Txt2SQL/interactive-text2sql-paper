"""Compute each system's area under pass rate over patience and pair the areas with a baseline's.

The area is the trapezoid area under the pass rate at patience 0, 6 and 14, divided by the patience
range of 14, so it is a pass rate weighted 3/14, 7/14 and 4/14 across the three budgets. Every system
shares this axis, which makes the areas comparable. Because the weights apply per task, each task has
its own weighted pass, so the script gives a bootstrap interval for each area and for each system's
paired difference from the baseline on the same tasks.

Usage, from the repo root:
  uv run python analysis/main_tables/curve_area.py --baseline S2 \\
      --system S2 RUN_P0 RUN_P6 RUN_P14 --system S3 RUN_P0 RUN_P6 RUN_P14 ...
"""

import argparse
from pathlib import Path

from interactive_text2sql.stats import bootstrap_interval, load_outcomes

PATIENCE = (0, 6, 14)


def weights() -> list[float]:
    """Return the trapezoid weight of each patience level, summing to one."""
    span = PATIENCE[-1] - PATIENCE[0]
    out = [0.0] * len(PATIENCE)
    for i in range(len(PATIENCE) - 1):
        width = (PATIENCE[i + 1] - PATIENCE[i]) / span
        out[i] += width / 2
        out[i + 1] += width / 2
    return out


def task_areas(runs: list[str]) -> dict[str, float]:
    """Return each task's weighted pass across the three budgets, for tasks scored at every budget."""
    outcomes = [load_outcomes(Path(run)) for run in runs]
    # Sorted so the seeded bootstrap sees the tasks in the same order on every run.
    shared = sorted(set.intersection(*(set(o) for o in outcomes)))
    return {
        t: sum(w * o[t]["passed"] for w, o in zip(weights(), outcomes, strict=True)) for t in shared
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "--system",
        nargs=4,
        action="append",
        required=True,
        metavar=("NAME", "RUN_P0", "RUN_P6", "RUN_P14"),
    )
    args = parser.parse_args()

    areas = {name: task_areas(runs) for name, *runs in args.system}
    base = areas[args.baseline]
    print(
        "| System | Area | 95% interval | Difference from "
        + args.baseline
        + " (points) | 95% interval |"
    )
    print("| --- | --- | --- | --- | --- |")
    for name, area in areas.items():
        values = list(area.values())
        low, high = bootstrap_interval(values)
        row = f"| {name} | {100 * sum(values) / len(values):.1f}% | {100 * low:.1f} to {100 * high:.1f}% |"
        if name == args.baseline:
            print(row + " - | - |")
            continue
        shared = sorted(set(area) & set(base))
        diffs = [area[t] - base[t] for t in shared]
        d_low, d_high = bootstrap_interval(diffs)
        print(
            row
            + f" {100 * sum(diffs) / len(diffs):+.1f} | {100 * d_low:+.1f} to {100 * d_high:+.1f} |"
        )


if __name__ == "__main__":
    main()
