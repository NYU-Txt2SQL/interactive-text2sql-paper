"""Plot S2 success against mean cost spent for the prompted-agent rerun beside the Nov 10 sweep, with 95% Wilson intervals."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = (0, 6, 14)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RUNS = (
    ("Nov 13 rerun: fixed runner, compact", Path("outputs/a6_rerun"), "#2a78d6", "o"),
    ("Nov 10 sweep: original runner, transcript", Path("outputs/a6_sweep"), "#9a9893", "s"),
)


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% Wilson score interval for a pass rate."""
    p = passed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=160)
for label, root, colour, marker in RUNS:
    rows = []
    for level in LEVELS:
        ledger = json.loads((root / f"patience{level}" / "results_metrics.json").read_text())[
            "ledger"
        ]
        n = ledger["scored_tasks"]
        passed = round(ledger["success_rate"] * n)
        low, high = wilson(passed, n)
        rows.append((level, passed, n, ledger["mean_cost"], low, high))
    costs = [r[3] for r in rows]
    rates = [100 * r[1] / r[2] for r in rows]
    errors = [
        [100 * (r[1] / r[2] - r[4]) for r in rows],
        [100 * (r[5] - r[1] / r[2]) for r in rows],
    ]
    ax.errorbar(
        costs,
        rates,
        yerr=errors,
        color=colour,
        linewidth=2,
        marker=marker,
        markersize=6,
        capsize=4,
        elinewidth=1.1,
        ecolor=colour,
        label=label,
    )
    for level, passed, n, cost, _, _ in rows:
        ax.annotate(
            f"p{level}: {passed}/{n}",
            (cost, 100 * passed / n),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7.5,
            color=colour,
        )
ax.set_title(
    "S2 success against cost spent, Qwen3.5-9B on 80 dev tasks", fontsize=11, color=INK, loc="left"
)
ax.set_xlabel("Mean cost spent per task (budget units)", fontsize=9, color=MUTED)
ax.set_ylabel("Tasks passed (%)", fontsize=9, color=MUTED)
ax.set_ylim(0, 25)
ax.set_xlim(12, 21)
ax.grid(True, color=GRID, linewidth=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=8.5)
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.text(
    0.01, 0.01, "Bars are 95% Wilson intervals. p = patience level.", fontsize=7.5, color=MUTED
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = Path("outputs/a6_rerun/success_vs_cost_compare.png")
fig.savefig(out)
print(f"saved {out}")
