"""Plot the observed RQ3 dev runs with uv run --with matplotlib python analysis/matched_cost/rq3_plot.py."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path("outputs/rq3_dev")
PANELS = {
    "mini_dev": "mini-interact dev",
    "bird_sample": "BIRD dev sample",
    "bird_full": "Full BIRD dev",
}
SYSTEMS = {
    "S2": ("S2  Prompted", "#4b5866", "--"),
    "S3": ("S3  SFT", "#007a78", "-"),
    "S4": ("S4  GRPO", "#b34f23", "-."),
}
MARKERS = {0: "o", 6: "s", 14: "^"}


def wilson_percent(passed, n):
    """Return the bounds of a single run's 95% Wilson score interval as percentages."""
    rate = passed / n
    z = 1.96
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denom
    radius = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denom
    return max(0, 100 * (center - radius)), min(100, 100 * (center + radius))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "observed.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "success_cost.png")
    args = parser.parse_args()
    with args.input.open(newline="") as stream:
        runs = [r for r in csv.DictReader(stream) if r["passed"] and r["mean_cost"]]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.1))
    fig.subplots_adjust(left=0.065, right=0.984, top=0.71, bottom=0.235, wspace=0.24)
    fig.text(0.025, 0.935, "Task success at observed interaction costs", fontsize=20, weight="bold")

    system_keys = [
        Line2D([], [], color=color, linestyle=style, lw=2.2, label=label)
        for label, color, style in SYSTEMS.values()
    ]
    budget_keys = [
        Line2D([], [], marker=marker, linestyle="none", color="#39434b", ms=6, label=str(p))
        for p, marker in MARKERS.items()
    ]
    fig.legend(
        handles=system_keys,
        loc="center left",
        bbox_to_anchor=(0.02, 0.853),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=2,
        handlelength=2.3,
    )
    fig.text(0.546, 0.853, "Patience", fontsize=10, va="center")
    fig.legend(
        handles=budget_keys,
        loc="center left",
        bbox_to_anchor=(0.600, 0.853),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1,
        handlelength=0.9,
    )

    for ax, (dataset, title) in zip(axes, PANELS.items(), strict=True):
        panel = [r for r in runs if r["set"] == dataset]
        (n,) = {int(r["n"]) for r in panel}
        ax.set_title(f"{title}  ·  {n:,} tasks", loc="left", fontsize=12, weight="bold", pad=12)
        ax.tick_params(labelsize=9, length=0, pad=5, colors="#48555d")
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.7, color="#dfe4e7")
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#88969d")

        for system, (_, color, style) in SYSTEMS.items():
            points = sorted(
                (r for r in panel if r["system"] == system), key=lambda r: int(r["patience"])
            )
            if not points:
                continue
            costs = [float(r["mean_cost"]) for r in points]
            rates = [100 * int(r["passed"]) / n for r in points]
            ax.plot(costs, rates, linestyle=style, color=color, lw=1.9, zorder=3)
            for point, cost, rate in zip(points, costs, rates, strict=True):
                patience = int(point["patience"])
                lo, hi = wilson_percent(int(point["passed"]), n)
                ax.vlines(cost, lo, hi, color=color, alpha=0.43, lw=1, zorder=2)
                ax.scatter(
                    cost,
                    rate,
                    s=44,
                    marker=MARKERS[patience],
                    color=color,
                    linewidth=0.7,
                    edgecolors="white",
                    zorder=4,
                )
                if system == "S4" and patience == 6 and dataset != "bird_full":
                    ax.axvline(cost, ls=":", lw=1.2, color="#7e878d", zorder=1)
                    ax.text(
                        cost,
                        0.966,
                        f" {cost:.3f}".rstrip("0").rstrip("."),
                        transform=ax.get_xaxis_transform(),
                        fontsize=8,
                        va="top",
                        ha="left",
                        color="#5b6266",
                    )
        if dataset == "mini_dev":
            ax.set_ylim(-0.6, 17)
            ax.set_yticks([0, 4, 8, 12, 16])
            ax.set_xticks([14, 16, 18, 20, 22])
        else:
            ax.set_ylim(38, 88)
            ax.set_yticks([40, 50, 60, 70, 80])
            ax.set_xticks([8, 9, 10] if dataset == "bird_sample" else [8, 9, 10, 11])
        ax.margins(x=0.075)

    axes[0].set_ylabel("Tasks passed (%)", fontsize=10, labelpad=7)
    fig.text(
        0.52, 0.142, "Mean interaction cost per task (benchmark units)", fontsize=11, ha="center"
    )
    fig.text(
        0.025,
        0.079,
        "Thin bars show 95% Wilson intervals for individual pass rates. "
        "Dotted vertical lines mark the S4 patience-6 cost used for matching.",
        fontsize=9,
        color="#4b5860",
    )
    fig.text(
        0.025,
        0.032,
        "Full BIRD dev: S2 used CUDA at patience 0 and 14. "
        "S2 at patience 6 and all S3 runs used ROCm. Full-set S4 scores were unavailable.",
        fontsize=9,
        color="#4b5860",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
