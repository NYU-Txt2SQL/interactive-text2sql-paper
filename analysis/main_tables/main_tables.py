"""Build the main results table, the paired tests between systems and the success-cost plot.

Each run is given with its evaluation set, system and patience. The main table lists every run's pass
count, pass rate with its 95% bootstrap interval, mean interaction cost, mean budget and mean reward
1[pass] - 0.25 C/B. The paired table compares every two interactive systems at the same patience on the
same set, and each single-shot system against the prompted agent, with the paired difference, its
bootstrap interval, the exact McNemar p and the Holm-adjusted p over all comparisons on that set. The
plot shows each interactive system's pass rate against its mean cost across patience levels, one panel
per set, with the single-shot systems as horizontal reference lines.

Usage, from the repo root:
  uv run --with matplotlib python analysis/main_tables/main_tables.py --baseline S2 \\
      --run "SET NAME" SYSTEM PATIENCE RUN ... --out outputs/main_tables
PATIENCE is - for a single-shot run.
"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from interactive_text2sql.stats import compare, load_outcomes, summary

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLES = (("#2a78d6", "o"), ("#e08a00", "s"), ("#0b0b0b", "^"), ("#8a4fd6", "D"), ("#2f9e6e", "v"))


def holm(pvalues: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def run_row(run: Path) -> dict:
    """Return a run's summary with mean cost, budget and reward added."""
    outcomes = load_outcomes(run).values()
    row = summary(run)
    n = len(outcomes)
    row["mean_cost"] = sum(o["cost"] for o in outcomes) / n
    row["mean_budget"] = sum(o["budget"] for o in outcomes) / n
    row["mean_reward"] = (
        sum(
            float(o["passed"]) - (0.25 * o["cost"] / o["budget"] if o["budget"] else 0.0)
            for o in outcomes
        )
        / n
    )
    return row


def write_markdown(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n")


def pairs_for(runs: list, baseline: str) -> list[tuple]:
    """Return the (label, run A, run B) comparisons for one set."""
    interactive = [r for r in runs if r[2] != "-"]
    single = [r for r in runs if r[2] == "-"]
    pairs = []
    for patience in sorted({r[2] for r in interactive}, key=int):
        level = [r for r in interactive if r[2] == patience]
        for a, b in combinations(level, 2):
            pairs.append((f"{b[1]} vs {a[1]}, patience {patience}", a[3], b[3]))
        base = next((r for r in level if r[1] == baseline), None)
        for s in single if base else []:
            pairs.append((f"{baseline} vs {s[1]}, patience {patience}", s[3], base[3]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline", required=True, help="the interactive system single-shot runs are paired with"
    )
    parser.add_argument(
        "--run",
        nargs=4,
        action="append",
        required=True,
        metavar=("SET", "SYSTEM", "PATIENCE", "RUN"),
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sets = list(dict.fromkeys(r[0] for r in args.run))
    main_rows, pair_rows, plotted = [], [], {}
    for name in sets:
        runs = [r for r in args.run if r[0] == name]
        for _, system, patience, run in runs:
            row = run_row(Path(run))
            low, high = row["interval_95"]
            main_rows.append(
                [
                    name,
                    system,
                    patience,
                    f"{row['passed']}/{row['scored_tasks']}",
                    f"{100 * row['success_rate']:.1f}%",
                    f"{100 * low:.1f} to {100 * high:.1f}%",
                    f"{row['mean_cost']:.2f}",
                    f"{row['mean_budget']:.1f}",
                    f"{row['mean_reward']:.3f}",
                    row["provider_refusals"],
                ]
            )
            plotted.setdefault(name, []).append((system, patience, row))
        results = [
            (label, compare(Path(a), Path(b))) for label, a, b in pairs_for(runs, args.baseline)
        ]
        adjusted = holm([c["mcnemar_p"] for _, c in results])
        for (label, c), p_holm in zip(results, adjusted, strict=True):
            low, high = c["difference_interval_95"]
            pair_rows.append(
                [
                    name,
                    label,
                    c["shared_tasks"],
                    f"{c['passed_b']} vs {c['passed_a']}",
                    f"{-100 * c['difference']:+.1f}",
                    f"{-100 * high:+.1f} to {-100 * low:+.1f}",
                    f"{c['only_b_passed']} / {c['only_a_passed']}",
                    f"{c['mcnemar_p']:.2g}",
                    f"{p_holm:.2g}",
                ]
            )

    write_markdown(
        args.out / "main_table.md",
        [
            "Set",
            "System",
            "Patience",
            "Passed",
            "Pass rate",
            "95% interval",
            "Mean cost",
            "Mean budget",
            "Mean reward",
            "Refusals",
        ],
        main_rows,
    )
    write_markdown(
        args.out / "paired_tests.md",
        [
            "Set",
            "Comparison (B vs A)",
            "Tasks",
            "Passed B vs A",
            "Difference (points)",
            "95% interval",
            "Only B / only A",
            "McNemar p",
            "Holm p",
        ],
        pair_rows,
    )

    # Each system keeps one colour and marker in every panel.
    all_systems = list(dict.fromkeys(r[1] for r in args.run if r[2] != "-"))
    style = dict(zip(all_systems, STYLES, strict=False))
    fig, axes = plt.subplots(1, len(sets), figsize=(6.2 * len(sets), 4.4), dpi=160, squeeze=False)
    for ax, name in zip(axes[0], sets, strict=True):
        systems = list(dict.fromkeys(s for s, p, _ in plotted[name] if p != "-"))
        for system in systems:
            colour, marker = style[system]
            points = sorted(
                ((int(p), r) for s, p, r in plotted[name] if s == system), key=lambda x: x[0]
            )
            xs = [r["mean_cost"] for _, r in points]
            ys = [100 * r["success_rate"] for _, r in points]
            err = [
                [y - 100 * r["interval_95"][0] for y, (_, r) in zip(ys, points, strict=True)],
                [100 * r["interval_95"][1] - y for y, (_, r) in zip(ys, points, strict=True)],
            ]
            ax.errorbar(
                xs, ys, yerr=err, color=colour, marker=marker, capsize=3, lw=1.6, label=system
            )
            for x, y, (patience, _) in zip(xs, ys, points, strict=True):
                ax.annotate(
                    f"p{patience}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, -10),
                    fontsize=7,
                    color=MUTED,
                )
        for system, patience, row in plotted[name]:
            if patience == "-":
                ax.axhline(100 * row["success_rate"], color=MUTED, ls="--", lw=1)
                ax.annotate(
                    system,
                    (ax.get_xlim()[0], 100 * row["success_rate"]),
                    textcoords="offset points",
                    xytext=(4, 3),
                    fontsize=7,
                    color=MUTED,
                )
        ax.set_title(name, color=INK, fontsize=10)
        ax.set_xlabel("Mean interaction cost per task", color=INK)
        ax.set_ylabel("Tasks passed (%)", color=INK)
        ax.grid(color=GRID, lw=0.8)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "success_cost.png")
    print((args.out / "main_table.md").read_text())
    print((args.out / "paired_tests.md").read_text())


if __name__ == "__main__":
    main()
