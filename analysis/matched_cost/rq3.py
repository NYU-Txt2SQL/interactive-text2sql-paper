"""Reproduce the RQ3 development comparisons from saved ledgers and simulator labels.

Run from the repository root with python -m analysis.matched_cost.rq3 --runs DIR
--out outputs/rq3_dev. DIR has <set>/<system>/patience{0,6,14}/, holding results.jsonl
and the original *user_encoder_raw_turn_*.jsonl files. The reduced per_task.csv can
be analyzed again with --per-task FILE in place of --runs. --full-summary FILE adds
the six previously published full BIRD results when full-set S4 ledgers are unavailable.
No model calls are made.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.failure_causes.question_classes import CLASSES, LABEL, classify, labels, norm
from interactive_text2sql.stats import RESAMPLES, SEED, mcnemar_exact

LEVELS = (0, 6, 14)
SYSTEMS = ("S2", "S3", "S4")
SIZES = {"mini_dev": 80, "bird_sample": 100, "bird_full": 1532}
MEASURES = [
    "cost",
    "passed",
    "hidden_task",
    "no_hidden_task",
    "pre_ask_hidden",
    "pre_ask_no_hidden",
    "designed_terms",
    "withheld_terms",
    "pre_withheld",
    "pre_withheld_task",
    "pre_questions",
    *["pre_" + c for c in CLASSES],
    "all_questions",
    *["all_" + c for c in CLASSES],
]


def collect_run(path):
    """Reduce a complete scoring run to one row per task without prompts, answers or SQL."""
    encoder = labels(path)
    # Two earlier archives retain the final encoder action per task but lack turn files.
    # Attach it only to a final user question with an actual reply. Earlier
    # missing labels stay unannotated, including when the next reply addresses the same fact.
    with (path / "results.jsonl").open() as src:
        for line in src:
            r = json.loads(line)
            asks = [
                t
                for t in r["interaction_history"]
                if t["interaction_object"] == "User" and t["action"].strip().startswith("ask(")
            ]
            if asks and asks[-1]["observation"].split("[SYSTEM NOTE")[0].strip():
                match = LABEL.search("<s>" + (r.get("last_encoder_action") or ""))
                if match:
                    encoder.setdefault(
                        (r["idx"], asks[-1]["turn"]), (match[1].lower(), match[2].strip())
                    )
    _, questions, _, _ = classify(path, encoder_labels=encoder)
    by_task = {}
    for q in questions:
        by_task.setdefault(q["task"], []).append(q)
    rows = []
    with (path / "results.jsonl").open() as src:
        for line in src:
            r = json.loads(line)
            data, ledger = r["original_data"], r["ledger"]
            if ledger["infrastructure_failure"]:
                raise ValueError(f"{path}: resolve failed attempts and their label files first")
            task = data["instance_id"]
            hidden = {norm(t["term"]) for t in data["knowledge_ambiguity"]}
            critical = {norm(t["term"]) for t in data["user_query_ambiguity"]["critical_ambiguity"]}
            first_submit = min(
                (
                    s["turn"]
                    for s in r["interaction_history"]
                    if s["action"].strip().startswith("submit(")
                ),
                default=np.inf,
            )
            all_q = by_task.get(task, [])
            pre = [q for q in all_q if q["turn"] < first_submit]
            targets = sum(
                q["class"] == "necessary" and q["ambiguity_type"] == "withheld" for q in pre
            )
            row = dict(
                task=task,
                cost=ledger["cost"],
                passed=int(ledger["passed"]),
                hidden_task=int(bool(hidden)),
                no_hidden_task=int(not hidden),
                pre_ask_hidden=int(bool(pre and hidden)),
                pre_ask_no_hidden=int(bool(pre and not hidden)),
                designed_terms=len(hidden | critical),
                withheld_terms=len(hidden),
                pre_withheld=targets,
                pre_withheld_task=int(targets > 0),
            )
            for prefix, turns in [("pre", pre), ("all", all_q)]:
                row[prefix + "_questions"] = len(turns)
                row[prefix + "_encoder_missing"] = sum(
                    (r["idx"], q["turn"]) not in encoder for q in turns
                )
                row.update({prefix + "_" + c: sum(q["class"] == c for q in turns) for c in CLASSES})
            rows.append(row)
    return pd.DataFrame(rows)


def collect(root):
    runs = []
    for path in sorted(root.glob("*/*/patience*/results.jsonl")):
        cohort, system, level, _ = path.relative_to(root).parts
        runs.append(
            collect_run(path.parent).assign(
                set=cohort, system=system, patience=int(level.removeprefix("patience"))
            )
        )
    if not runs:
        raise ValueError(f"No run folders found under {root}")
    return pd.concat(runs, ignore_index=True)


def tensor(rows, cohort):
    """Align all policies and budgets on task ID before any contrasts or resampling."""
    shape = pd.MultiIndex.from_product([SYSTEMS, LEVELS], names=["system", "patience"])
    pivot = rows.pivot(index="task", columns=["system", "patience"], values=MEASURES)
    ordered = pd.MultiIndex.from_tuples([(k, s, p) for s, p in shape for k in MEASURES])
    pivot = pivot.reindex(columns=ordered)
    if len(pivot) != SIZES[cohort] or pivot.isna().any().any():
        raise ValueError(f"Incomplete task matching for {cohort}")
    arr = pivot.to_numpy(dtype=float).reshape(len(pivot), len(SYSTEMS), len(LEVELS), len(MEASURES))
    for field in ["designed_terms", "withheld_terms", "hidden_task"]:
        values = arr[..., MEASURES.index(field)]
        if not np.all(values == values[:, :1, :1]):
            raise ValueError(f"{cohort}: {field} varies by arm")
    return arr


def equal_cost(means, anchor):
    """Match the anchor's p6 spend on common support. Axes are draw, system, budget, measure."""
    costs = means[..., 0]
    order = np.argsort(costs, axis=2, kind="stable")
    sorted_means = np.take_along_axis(means, order[..., None], axis=2)
    ordered_cost = sorted_means[..., 0]
    left = ordered_cost[..., 0].max(axis=1)
    right = ordered_cost[..., 2].min(axis=1)
    desired = costs[:, anchor, 1]
    target = np.clip(desired, left, right)
    low = (target[:, None] > ordered_cost[..., 1]).astype(int)
    lo = np.take_along_axis(sorted_means, low[..., None, None], axis=2).squeeze(2)
    hi = np.take_along_axis(sorted_means, (low + 1)[..., None, None], axis=2).squeeze(2)
    width = hi[..., 0] - lo[..., 0]
    high_weight = np.divide(
        target[:, None] - lo[..., 0], width, out=np.zeros_like(width), where=width > 1e-12
    )
    mixed = lo + high_weight[..., None] * (hi - lo)
    # When two costs tie in resampling, retain the actual p6 policy at its own cost.
    at_anchor = np.isclose(target, desired, rtol=0, atol=1e-12)
    mixed[at_anchor, anchor] = means[at_anchor, anchor, 1]
    overlap = left <= right
    mixed[~overlap] = np.nan
    diagnostics = dict(
        no_overlap=int((~overlap).sum()), target_clipped=int((~at_anchor & overlap).sum())
    )
    lower_level = np.take_along_axis(order, low[..., None], axis=2)[..., 0]
    upper_level = np.take_along_axis(order, (low + 1)[..., None], axis=2)[..., 0]
    return mixed, lower_level, upper_level, high_weight, diagnostics


def indicators(means):
    cols = {k: means[..., i] for i, k in enumerate(MEASURES)}
    ratios = {
        "pre_ask_hidden_pct": ("pre_ask_hidden", "hidden_task"),
        "pre_ask_no_hidden_pct": ("pre_ask_no_hidden", "no_hidden_task"),
        "pre_coverage_pct": ("pre_necessary", "designed_terms"),
        "pre_withheld_coverage_pct": ("pre_withheld", "withheld_terms"),
        "pre_any_withheld_target_pct": ("pre_withheld_task", "hidden_task"),
    }
    for prefix in ["pre", "all"]:
        for c in CLASSES:
            ratios[f"{prefix}_{c}_pct"] = (f"{prefix}_{c}", f"{prefix}_questions")
    return {
        "pass_pct": 100 * cols["passed"],
        "pre_asks_per_task": cols["pre_questions"],
        **{k: 100 * cols[num] / cols[den] for k, (num, den) in ratios.items()},
    }


def interval(values):
    return np.nanquantile(values, [0.025, 0.975]).tolist()


def analyze(cohort, arr, rng, output):
    n, _, _, m = arr.shape
    flat = arr.reshape(n, -1)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES) / n
    boot_means = (boot @ flat).reshape(-1, 3, 3, m)
    sample = arr.mean(axis=0, keepdims=True)
    point, low, high, w, diagnostic = equal_cost(sample, 2)
    if diagnostic["no_overlap"] or diagnostic["target_clipped"]:
        raise ValueError(f"{cohort}: S4 p6 lies outside the measured overlap")
    vals = indicators(point)
    boot_mixed, _, _, _, diagnostic = equal_cost(boot_means, 2)
    bvals = indicators(boot_mixed)
    output["resampling"].append(dict(set=cohort, method="bootstrap", draws=RESAMPLES, **diagnostic))
    for s, name in enumerate(SYSTEMS):
        i = low[0, s]
        output["matched"].append(
            dict(
                set=cohort,
                system=name,
                n=n,
                mean_cost=point[0, s, 0],
                lower_patience=LEVELS[i],
                upper_patience=LEVELS[high[0, s]],
                upper_weight=w[0, s],
                **{k: float(v[0, s]) for k, v in vals.items()},
            )
        )
        for j, patience in enumerate(LEVELS):
            results = sample[0, s, j]
            output["observed"].append(
                dict(
                    set=cohort,
                    system=name,
                    patience=patience,
                    n=n,
                    passed=int(round(n * results[1])),
                    mean_cost=results[0],
                    **{k: float(v) for k, v in indicators(results).items()},
                )
            )
    for a, b in [(2, 0), (2, 1), (1, 0)]:
        for j, patience in enumerate(LEVELS):
            diff = arr[:, a, j, 1] - arr[:, b, j, 1]
            won, lost = int((diff > 0).sum()), int((diff < 0).sum())
            ci = interval(100 * (boot_means[:, a, j, 1] - boot_means[:, b, j, 1]))
            output["paired_observed"].append(
                dict(
                    set=cohort,
                    system=SYSTEMS[a],
                    reference=SYSTEMS[b],
                    patience=patience,
                    n=n,
                    only_system=won,
                    only_reference=lost,
                    difference_pp=100 * diff.mean(),
                    ci_low=ci[0],
                    ci_high=ci[1],
                    mcnemar_p=mcnemar_exact(won, lost),
                )
            )
    # Swap each task's complete three-budget vectors. Re-estimate the cost match after each swap.
    for b in [0, 1]:
        endpoints = arr[:, [2, b], :, :2]
        plus, minus = endpoints[:, 0], endpoints[:, 1]
        swap = rng.integers(0, 2, size=(RESAMPLES, n))
        change = (swap @ (minus - plus).reshape(n, -1)).reshape(-1, 3, 2) / n
        both = np.stack([plus.mean(0) + change, minus.mean(0) - change], axis=1)
        permuted, _, _, _, diagnostic = equal_cost(both, 0)
        output["resampling"].append(
            dict(set=cohort, method="permute_S4_vs_" + SYSTEMS[b], draws=RESAMPLES, **diagnostic)
        )
        permdiff = 100 * (permuted[:, 0, 1] - permuted[:, 1, 1])
        observed_pass_diff = float(vals["pass_pct"][0, 2] - vals["pass_pct"][0, b])
        extreme = (abs(permdiff) >= abs(observed_pass_diff) - 1e-10).sum()
        pass_p = (extreme + 1) / (np.isfinite(permdiff).sum() + 1)
        for metric in [
            "pass_pct",
            "pre_coverage_pct",
            "pre_withheld_coverage_pct",
            "pre_ask_hidden_pct",
            "pre_ask_no_hidden_pct",
        ]:
            diff = float(vals[metric][0, 2] - vals[metric][0, b])
            ci = interval(bvals[metric][:, 2] - bvals[metric][:, b])
            output["paired_matched"].append(
                dict(
                    set=cohort,
                    system="S4",
                    reference=SYSTEMS[b],
                    metric=metric,
                    difference_pp=diff,
                    ci_low=ci[0],
                    ci_high=ci[1],
                    permutation_p=pass_p if metric == "pass_pct" else None,
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--runs", type=Path)
    group.add_argument("--per-task", type=Path)
    parser.add_argument("--full-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.runs:
        data = collect(args.runs)
        data.to_csv(args.out / "per_task.csv", index=False)
    else:
        data = pd.read_csv(args.per_task)
    report = {
        k: [] for k in ["observed", "paired_observed", "matched", "paired_matched", "resampling"]
    }
    for cohort, rows in data.groupby("set", sort=True):
        analyze(cohort, tensor(rows, cohort), np.random.default_rng(SEED), report)
    if args.full_summary:
        if "bird_full" in set(data["set"]):
            raise ValueError("Full BIRD data supplied twice")
        full = json.loads(args.full_summary.read_text())
        for row in full["rows"]:
            report["observed"].append(
                dict(
                    set="bird_full",
                    system=row["system"],
                    patience=row["patience"],
                    n=row["scored_tasks"],
                    passed=row["passed"],
                    mean_cost=row["mean_cost"],
                    pass_pct=100 * row["success_rate"],
                )
            )
        for row in full["paired_S3_minus_S2"]:
            report["paired_observed"].append(
                dict(
                    set="bird_full",
                    system="S3",
                    reference="S2",
                    patience=row["patience"],
                    n=full["dataset"]["size"],
                    only_system=row["only_s3"],
                    only_reference=row["only_s2"],
                    difference_pp=row["delta_pp"],
                    ci_low=row["interval95_pp"][0],
                    ci_high=row["interval95_pp"][1],
                    mcnemar_p=row["mcnemar_p"],
                )
            )
    for name, table in report.items():
        pd.DataFrame(table).to_csv(args.out / (name + ".csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
