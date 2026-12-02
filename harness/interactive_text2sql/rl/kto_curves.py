"""Plot KTO training metrics from the optimizer-step JSON Lines log."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Each panel groups measurements with the same units. Reward colours identify the label
# for both splits, and validation measurements use a dashed line.
PANELS = {
    "KTO loss": (("loss", "Train", "#176590"), ("val_loss", "Validation", "#ad581d")),
    "Mean implicit reward": (
        ("reward_desirable", "Train · desirable", "#087e75"),
        ("reward_undesirable", "Train · undesirable", "#ad581d"),
        ("val_reward_desirable", "Validation · desirable", "#087e75"),
        ("val_reward_undesirable", "Validation · undesirable", "#ad581d"),
    ),
    "Reward margin (desirable − undesirable)": (
        ("reward_margin", "Train", "#176590"),
        ("val_reward_margin", "Validation", "#ad581d"),
    ),
    # Logged only when the data labels questions as rows of kind "ask"
    "Mean implicit reward of questions": (
        ("reward_ask_desirable", "Train · desirable", "#087e75"),
        ("reward_ask_undesirable", "Train · undesirable", "#ad581d"),
        ("val_reward_ask_desirable", "Validation · desirable", "#087e75"),
        ("val_reward_ask_undesirable", "Validation · undesirable", "#ad581d"),
    ),
    "KL estimate": (("kl", "Train", "#176590"), ("val_kl", "Validation", "#ad581d")),
    "Learning rate": (("lr", "", "#176590"),),
    "Gradient norm": (("grad_norm", "", "#176590"),),
}


def read_metrics(path: Path) -> dict[str, dict[int, float]]:
    """Index finite measurements by step, including validation logged on separate lines."""
    series: dict[str, dict[int, float]] = {
        key: {} for metrics in PANELS.values() for key, _, _ in metrics
    }
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number} contains invalid JSON: {exc.msg}") from exc
            step = row.get("step") if isinstance(row, dict) else None
            if type(step) is not int or step < 0:
                raise ValueError(f"{path}:{number} needs a non-negative integer step")
            for key, values in series.items():
                value = row.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    values[step] = value
    if not any(series.values()):
        raise ValueError(f"{path} has no finite KTO metrics to plot")
    return series


def plot_curves(metrics_path: Path) -> Path:
    """Write training_curves.png alongside the log and return the image path."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    metrics_path = Path(metrics_path)
    series = read_metrics(metrics_path)
    panels = [
        (title, metrics)
        for title, metrics in PANELS.items()
        if any(series[key] for key, _, _ in metrics)
    ]
    cols = min(2, len(panels))
    rows = math.ceil(len(panels) / cols)
    figure = Figure(figsize=(5.5 * cols, 3.2 * rows + 0.4), layout="constrained", dpi=150)
    FigureCanvasAgg(figure)
    figure.suptitle("KTO training", fontweight="bold")
    for index, (title, metrics) in enumerate(panels, start=1):
        ax = figure.add_subplot(rows, cols, index)
        for key, label, color in metrics:
            values = series[key]
            if not values:
                continue
            steps = sorted(values)
            validation = key.startswith("val_")
            ax.plot(
                steps,
                [values[step] for step in steps],
                label=label,
                color=color,
                linestyle="--" if validation else "-",
                marker="s" if validation else "o",
                markersize=3,
                markevery=max(1, len(steps) // 30),
                linewidth=1.4,
            )
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Optimizer step", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        if any(label and series[key] for key, label, _ in metrics):
            ax.legend(fontsize=8, frameon=False)
    output = metrics_path.with_name("training_curves.png")
    figure.savefig(output)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="train_log.jsonl from a KTO run")
    args = parser.parse_args(argv)
    print(plot_curves(args.metrics))


if __name__ == "__main__":
    main()
