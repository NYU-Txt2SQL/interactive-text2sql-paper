"""Draw the report's figures: the interaction loop, the BIRD dev result and the mini-interact test result.

The loop diagram needs no data. The BIRD figure plots each interactive system's pass rate with its 95%
bootstrap interval against patience, with the single-shot systems as reference lines, beside the share
of tasks on which each system asked before its first submission, split into tasks that hide a fact and
controls. The test figure plots the pass rates of every interactive system on the test set the same way.
Each figure is written as PDF for the paper and PNG for documents.

Usage, from the repo root:
  uv run --with matplotlib python analysis/figures/figures.py \\
      --run "SET" SYSTEM PATIENCE RUN ... --bird "BIRD dev full" --test "mini-interact test" \\
      --out outputs/figures
PATIENCE is - for a single-shot run.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from interactive_text2sql.stats import summary

# The paper sets its text in TeX Gyre Termes, so the figures use it when installed. Ubuntu's
# fonts-texgyre package puts it under texmf, which matplotlib does not search.
for path in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(path))
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)

INK, MUTED = "#1a1a1a", "#6b6b6b"
STYLE = {
    "S2": ("#8c8c8c", "o"),
    "S3": ("#1f4e9c", "s"),
    "S3.1": ("#2f9e6e", "v"),
    "S4": ("#c0661a", "D"),
}
LABEL = {
    "S2": "S2 (prompted)",
    "S3": "S3 (SFT)",
    "S3.1": "S3.1 (corrective SFT)",
    "S4": "S4 (GRPO)",
}


def asked_before_submit(history: list[dict]) -> bool:
    """Return whether the agent asked a question before its first submission."""
    for step in history:
        action = (step.get("action") or "").strip()
        if action.startswith("submit("):
            return False
        if action.startswith("ask("):
            return True
    return False


def asking_shares(run: Path) -> tuple[float, int, float, int]:
    """Return the asking share and task count for hidden-fact tasks and for controls in a run."""
    hidden, control = [], []
    with (run / "results.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            group = hidden if row["original_data"]["knowledge_ambiguity"] else control
            group.append(asked_before_submit(row["interaction_history"]))
    return sum(hidden) / len(hidden), len(hidden), sum(control) / len(control), len(control)


def save(fig, out: Path, name: str) -> None:
    """Write a figure as PDF and PNG and close it."""
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def pass_panel(ax, runs: list, offsets: dict) -> None:
    """Plot pass rate against patience for each interactive system with single-shot reference lines."""
    for system in dict.fromkeys(r[1] for r in runs if r[2] != "-"):
        colour, marker = STYLE[system]
        points = sorted((int(p), summary(Path(run))) for _, s, p, run in runs if s == system)
        xs = [p + offsets.get(system, 0.0) for p, _ in points]
        ys = [100 * row["success_rate"] for _, row in points]
        err = [
            [y - 100 * row["interval_95"][0] for y, (_, row) in zip(ys, points, strict=True)],
            [100 * row["interval_95"][1] - y for y, (_, row) in zip(ys, points, strict=True)],
        ]
        ax.errorbar(
            xs,
            ys,
            yerr=err,
            color=colour,
            marker=marker,
            ms=6,
            lw=1.8,
            capsize=3,
            label=LABEL[system],
        )
    for _, system, patience, run in runs:
        if patience == "-":
            rate = 100 * summary(Path(run))["success_rate"]
            ax.axhline(rate, color=MUTED, lw=1, ls=":", zorder=0)
            ax.text(-0.8, rate, system, color=MUTED, fontsize=10, va="bottom", ha="left")
    ax.set_xticks([0, 6, 14])
    ax.set_xlim(-1, 14.6)
    ax.set_xlabel("Patience")
    ax.set_ylabel("Tasks passed (%)")


def loop_figure(out: Path) -> None:
    """Draw the agent, environment and simulated user with the action costs between them."""
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    boxes = {
        "Agent": (
            2.6,
            4.4,
            4.8,
            2.4,
            "#e6ecf5",
            [
                "Qwen3.5-9B (S2, S3, S3.1, S4)",
                "one thought and one action",
                "per turn, compact prompt",
            ],
        ),
        "Environment": (
            0.05,
            0.1,
            3.75,
            2.9,
            "#e8f1e6",
            [
                "schema, column meanings",
                "knowledge base",
                "(hidden facts removed)",
                "execute() SQL, read-only",
            ],
        ),
        "Simulated user": (
            6.2,
            0.1,
            3.75,
            2.9,
            "#f5ece0",
            [
                "gpt-6-luna, two stages",
                "holds the hidden facts",
                "answers ask(), no SQL",
                "grades submit()",
            ],
        ),
    }
    for title, (x, y, w, h, fill, lines) in boxes.items():
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.25",
                fc=fill,
                ec="#333333",
                lw=1.4,
            )
        )
        ax.text(
            x + w / 2, y + h - 0.42, title, ha="center", va="center", fontsize=15, weight="bold"
        )
        for i, text in enumerate(lines):
            ax.text(x + w / 2, y + h - 1.0 - 0.5 * i, text, ha="center", va="center", fontsize=11)
    for start, end in (((2.2, 3.1), (3.2, 4.35)), ((7.8, 3.1), (6.8, 4.35))):
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="<|-|>", mutation_scale=14, lw=1.6, color="#333333"
            )
        )
    ax.text(1.5, 3.9, "lookups 0.5–1\nexecute 1", ha="center", va="center", fontsize=11)
    ax.text(8.5, 3.9, "ask 2\nsubmit 3", ha="center", va="center", fontsize=11)
    ax.text(
        5.0,
        1.55,
        "budget\nB = 3 + 3 + 2m + p,\nat most two\nsubmissions",
        ha="center",
        va="center",
        fontsize=10,
        style="italic",
    )
    save(fig, out, "fig1_loop")


def bird_figure(runs: list, name: str, out: Path) -> None:
    """Draw BIRD dev pass rates beside each system's asking on hidden-fact and control tasks."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"wspace": 0.42})
    pass_panel(left, runs, {"S3": -0.2, "S4": 0.2})
    left.set_title(
        f"(a) Pass rate, {summary(Path(runs[0][3]))['scored_tasks']:,} tasks", fontsize=14
    )
    left.legend(loc="lower right", fontsize=10.5, frameon=False)

    counts = None
    for system in dict.fromkeys(r[1] for r in runs if r[2] != "-"):
        colour, marker = STYLE[system]
        points = sorted((int(p), asking_shares(Path(run))) for _, s, p, run in runs if s == system)
        patience = [p for p, _ in points]
        right.plot(
            patience,
            [100 * a[0] for _, a in points],
            color=colour,
            marker=marker,
            ms=6,
            lw=1.8,
            label=f"{system}, hides a fact",
        )
        right.plot(
            patience,
            [100 * a[2] for _, a in points],
            color=colour,
            marker=marker,
            ms=6,
            lw=1.5,
            ls="--",
            mfc="white",
            label=f"{system}, hides nothing",
        )
        counts = points[0][1][1], points[0][1][3]
    right.set_title("(b) Asked before first submission", fontsize=14)
    right.set_xticks([0, 6, 14])
    right.set_xlim(-1, 15)
    right.set_ylim(0, None)
    right.set_xlabel("Patience")
    right.set_ylabel("Tasks with a question (%)")
    right.legend(
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=10,
        frameon=False,
        title=f"{counts[0]} hide a fact,\n{counts[1]} hide nothing",
        title_fontsize=10,
    )
    save(fig, out, name)


def test_figure(runs: list, name: str, out: Path) -> None:
    """Draw test pass rates for every interactive system with the single-shot reference lines."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pass_panel(ax, runs, {"S2": -0.45, "S3": -0.15, "S3.1": 0.15, "S4": 0.45})
    ax.set_title(f"Pass rate, {summary(Path(runs[0][3]))['scored_tasks']} test tasks", fontsize=14)
    ax.set_ylim(0, None)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=10.5, frameon=False)
    save(fig, out, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        nargs=4,
        action="append",
        required=True,
        metavar=("SET", "SYSTEM", "PATIENCE", "RUN"),
    )
    parser.add_argument("--bird", required=True, help="the set name of the BIRD dev runs")
    parser.add_argument("--test", required=True, help="the set name of the test runs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    loop_figure(args.out)
    bird_figure([r for r in args.run if r[0] == args.bird], "fig2_bird", args.out)
    test_figure([r for r in args.run if r[0] == args.test], "fig3_test", args.out)


if __name__ == "__main__":
    main()
