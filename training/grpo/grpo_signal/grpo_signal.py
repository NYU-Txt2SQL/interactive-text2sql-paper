"""Tabulate the learning signal of the 48-step GRPO run from S3-interaction.

Reads the run's training logs, training rollouts and validation rows, and the BIRD training task
annotations, and writes per-step, per-group and per-episode tables plus the questions asked at
steps 0 and 48 for review. Task annotations are read here after training, for analysis only.

Usage, from the repo root:
  uv run python training/grpo/grpo_signal/grpo_signal.py
"""

import collections
import csv
import json
import re
import statistics
import sys
from pathlib import Path

from scipy.stats import binomtest, fisher_exact, wilcoxon

RUN = Path("outputs/burst_grpo48/grpo12/37858/grpo")
TASKS = Path("data/bird/train/bird_train_tasks.jsonl")
OUT = Path("outputs/j13_j16_analysis")
VAL_STEPS = (0, 6, 12, 24, 36, 48)
LOG_KEYS = (
    "critic/score/mean",
    "critic/score/min",
    "critic/score/max",
    "critic/advantages/min",
    "critic/advantages/max",
    "actor/kl_loss",
    "actor/grad_norm",
    "actor/pg_loss",
    "actor/entropy",
    "response_length/mean",
    "num_turns/mean",
    "timing_s/step",
)
ACTIONS = (
    "get_schema",
    "get_all_column_meanings",
    "get_column_meaning",
    "get_all_external_knowledge_names",
    "get_knowledge_definition",
    "get_all_knowledge_definitions",
    "execute",
    "ask",
    "submit",
)
LOOKUPS = (
    "get_all_column_meanings",
    "get_column_meaning",
    "get_all_external_knowledge_names",
    "get_knowledge_definition",
    "get_all_knowledge_definitions",
)
ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.S)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")
PASS_THRESHOLD = (
    0.5  # reward is 1[pass] - 0.25 * cost share, so passes sit above it and fails at or below 0
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def task_info() -> dict[str, dict]:
    """Return each training task's hidden facts, or an empty list for a control."""
    out = {}
    for row in read_jsonl(TASKS):
        out[row["instance_id"]] = {
            "hidden": [{"term": k["term"], "fact": k["fact"]} for k in row["knowledge_ambiguity"]],
            "question": row.get("amb_user_query", ""),
        }
    return out


def log_metrics() -> dict[int, dict]:
    """Return verl's logged metrics per training step from both training logs."""
    steps: dict[int, dict] = collections.defaultdict(dict)
    for path in (RUN / "train_steps1-12.log", RUN / "train.log"):
        for line in open(path, errors="ignore"):
            m = re.search(r"\bstep:(\d+) - (.*)", line)
            if not m:
                continue
            step = int(m.group(1))
            for part in m.group(2).split(" - "):
                key, _, value = part.partition(":")
                if key.strip() in LOG_KEYS:
                    num = NUMBER.search(value)
                    if num:
                        steps[step][key.strip()] = float(num.group())
    return {s: v for s, v in steps.items() if 1 <= s <= 48}


def action_name(output: str) -> str:
    m = ACTION_RE.search(output or "")
    return m.group(1).split("(", 1)[0].strip() if m else "unreadable"


def action_text(output: str) -> str:
    m = ACTION_RE.search(output or "")
    return m.group(1).strip() if m else ""


def episodes(rows: list[dict], depth: int) -> dict[str, list[dict]]:
    """Group turn rows into episodes by uid, dropping verl's padding rows, with turns in order."""
    out = collections.defaultdict(list)
    for row in rows:
        if row["uid"].startswith("pad"):
            continue
        parts = row["uid"].rsplit("_", depth)
        out["_".join(parts[:-1]) if depth == 1 else "_".join(parts[:2])].append(row)
    for turns in out.values():
        turns.sort(key=lambda r: int(r["uid"].rsplit("_", 1)[1]))
    return out


def training_groups() -> list[dict]:
    """Return one row per GRPO group per step with its rewards, passes and advantages."""
    rows = []
    for step in range(1, 49):
        eps = episodes(read_jsonl(RUN / "rollouts" / f"{step}.jsonl"), depth=2)
        groups = collections.defaultdict(list)
        for key, turns in eps.items():
            scores = {round(float(t["score"]), 6) for t in turns}
            if len(scores) != 1:
                sys.exit(f"step {step} episode {key}: turns carry different rewards {scores}")
            groups[key.rsplit("_", 1)[0]].append((turns[0]["gts"], scores.pop(), len(turns)))
        if len(groups) != 4 or any(len(g) != 8 for g in groups.values()):
            sys.exit(
                f"step {step}: expected 4 groups of 8 episodes, found {[len(g) for g in groups.values()]}"
            )
        for members in groups.values():
            rewards = [r for _, r, _ in members]
            passes = [r > PASS_THRESHOLD for r in rewards]
            mean = statistics.fmean(rewards)
            n_pass = sum(passes)
            # The advantage r - mean(r) splits exactly into a pass term and a cost term, because
            # r = pass - 0.25 * cost share.
            cost_terms = [
                0.25 * ((1.0 if p else 0.0) - r) for p, r in zip(passes, rewards, strict=False)
            ]
            pass_dev = [(1.0 if p else 0.0) - n_pass / len(passes) for p in passes]
            cost_dev = [c - statistics.fmean(cost_terms) for c in cost_terms]
            rows.append(
                {
                    "step": step,
                    "task": members[0][0],
                    "episodes": len(members),
                    "passed": n_pass,
                    "mixed": 0 < n_pass < len(members),
                    "rewards_differ": len(set(rewards)) > 1,
                    "mean_reward": mean,
                    "reward_sd": statistics.pstdev(rewards),
                    "mean_abs_advantage": statistics.fmean(abs(r - mean) for r in rewards),
                    "abs_pass_term": statistics.fmean(abs(d) for d in pass_dev),
                    "abs_cost_term": statistics.fmean(abs(d) for d in cost_dev),
                    "mean_turns": statistics.fmean(t for _, _, t in members),
                }
            )
    return rows


def validation_episodes(info: dict) -> list[dict]:
    """Return one row per measurement episode with its outcome and action counts."""
    out = []
    for step in VAL_STEPS:
        eps = episodes(read_jsonl(RUN / "validation" / f"{step}.jsonl"), depth=1)
        if len(eps) != 96:
            sys.exit(f"validation step {step}: expected 96 episodes, found {len(eps)}")
        for key, turns in eps.items():
            last = turns[-1]
            names = [action_name(t["output"]) for t in turns]
            first_submit = names.index("submit") if "submit" in names else len(names)
            hidden = info[last["gts"]]["hidden"]
            row = {
                "step": step,
                "episode": key,
                "task": last["gts"],
                "kind": "hidden" if hidden else "control",
                "passed": float(last["passed"]) > 0.5,
                "reward": float(last["reward"]),
                "cost_share": float(last["cost_share"]),
                "questions": int(float(last["questions"])),
                "turns": len(turns),
                "first_action": names[0],
                "ask_before_submit": "ask" in names[:first_submit],
                "lookup_before_submit": any(n in LOOKUPS for n in names[:first_submit]),
                "context_overflow": float(last["context_overflow"]) > 0,
                "format_errors": int(float(last["format_errors"])),
            }
            for name in ACTIONS:
                row[f"n_{name}"] = names.count(name)
            row["n_unreadable"] = names.count("unreadable")
            out.append(row)
    return out


def questions_for_review(info: dict) -> list[dict]:
    """Return every question asked at steps 0 and 48 with the user's reply and the hidden fact."""
    out = []
    for step in (0, 48):
        eps = episodes(read_jsonl(RUN / "validation" / f"{step}.jsonl"), depth=1)
        for key, turns in eps.items():
            for i, turn in enumerate(turns):
                if action_name(turn["output"]) != "ask":
                    continue
                reply = ""
                if i + 1 < len(turns):
                    nxt = turns[i + 1]["input"]
                    at = nxt.rfind(action_text(turn["output"])[:60])
                    m = (
                        re.search(r"Observation:\s*(.*?)\s*\[SYSTEM NOTE", nxt[at:], re.S)
                        if at >= 0
                        else None
                    )
                    reply = m.group(1).strip() if m else ""
                task = info[turn["gts"]]
                out.append(
                    {
                        "step": step,
                        "task": turn["gts"],
                        "episode": key,
                        "turn": i,
                        "kind": "hidden" if task["hidden"] else "control",
                        "passed": float(turns[-1]["passed"]) > 0.5,
                        "user_question": task["question"],
                        "hidden_facts": " | ".join(
                            f"{h['term']}: {h['fact']}" for h in task["hidden"]
                        ),
                        "agent_question": action_text(turn["output"]),
                        "user_reply": reply,
                        "seeks_hidden_fact": "",
                    }
                )
    return out


def mean(rows, key):
    return statistics.fmean(r[key] for r in rows) if rows else float("nan")


def share(rows, key):
    return sum(bool(r[key]) for r in rows), len(rows)


def tables(steps: dict, groups: list[dict], val: list[dict]) -> tuple[str, dict]:
    """Return the markdown tables and the summary numbers."""
    md, summary = [], {}

    md.append("## Training signal per step\n")
    md.append(
        "Groups exclude verl's padding rows (uid prefix `pad`, reward 0, empty output). The logged score mean "
        "is verl's mean over turn rows, which weights long episodes more, so it sits below the mean episode reward. "
        "The pass share splits each advantage into its pass term and its cost term.\n"
    )
    md.append(
        "| Step | Mean episode reward | Logged score mean | Groups with different rewards | Groups split pass and fail | Episodes passed (of 32) | Mean within-group reward SD | Mean abs advantage | Pass share of advantage | KL loss | Grad norm | Entropy |"
    )
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    per_step = []
    for step in range(1, 49):
        g = [r for r in groups if r["step"] == step]
        m = steps.get(step, {})
        pass_part = sum(r["abs_pass_term"] for r in g)
        cost_part = sum(r["abs_cost_term"] for r in g)
        row = {
            "step": step,
            "mean_reward": statistics.fmean(r["mean_reward"] for r in g),
            "logged_score_mean": m.get("critic/score/mean"),
            "groups_differ": sum(r["rewards_differ"] for r in g),
            "groups_mixed": sum(r["mixed"] for r in g),
            "passed": sum(r["passed"] for r in g),
            "within_sd": statistics.fmean(r["reward_sd"] for r in g),
            "abs_adv": statistics.fmean(r["mean_abs_advantage"] for r in g),
            "pass_share": pass_part / (pass_part + cost_part) if pass_part + cost_part else 0.0,
            "kl": m.get("actor/kl_loss"),
            "grad_norm": m.get("actor/grad_norm"),
            "entropy": m.get("actor/entropy"),
        }
        per_step.append(row)

        def fmt(v, d=3):
            return "" if v is None else f"{v:.{d}f}"

        md.append(
            f"| {step} | {row['mean_reward']:.3f} | {fmt(row['logged_score_mean'])} | {row['groups_differ']} | {row['groups_mixed']} | {row['passed']} | {row['within_sd']:.3f} | {row['abs_adv']:.3f} | {row['pass_share']:.2f} | {fmt(row['kl'])} | {fmt(row['grad_norm'])} | {fmt(row['entropy'])} |"
        )

    md.append("\n## Training signal by block of 12 steps\n")
    md.append(
        "| Steps | Mean episode reward | Groups split pass and fail (of 48) | Groups with cost-only differences | Groups with identical rewards | Mean within-group SD | Mean KL loss | Mean grad norm |"
    )
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    blocks = []
    for lo in (1, 13, 25, 37):
        s = [r for r in per_step if lo <= r["step"] < lo + 12]
        g = [r for r in groups if lo <= r["step"] < lo + 12]
        b = {
            "steps": f"{lo}-{lo + 11}",
            "mean_reward": statistics.fmean(r["mean_reward"] for r in s),
            "mixed": sum(r["mixed"] for r in g),
            "cost_only": sum(r["rewards_differ"] and not r["mixed"] for r in g),
            "identical": sum(not r["rewards_differ"] for r in g),
            "within_sd": statistics.fmean(r["reward_sd"] for r in g),
            "kl": statistics.fmean(r["kl"] for r in s if r["kl"] is not None),
            "grad_norm": statistics.fmean(r["grad_norm"] for r in s if r["grad_norm"] is not None),
        }
        blocks.append(b)
        md.append(
            f"| {b['steps']} | {b['mean_reward']:.3f} | {b['mixed']} | {b['cost_only']} | {b['identical']} | {b['within_sd']:.3f} | {b['kl']:.3f} | {b['grad_norm']:.3f} |"
        )
    md.append(
        "\n## Training tasks by epoch (each block of 12 steps plays the same 48 tasks once)\n"
    )
    md.append("| Epoch | Steps | Episodes passed (of 384) | Mean episode reward |")
    md.append("| --- | --- | --- | --- |")
    epochs = {}
    for e in range(4):
        g = [r for r in groups if e * 12 < r["step"] <= (e + 1) * 12]
        epochs[e + 1] = {r["task"]: r for r in g}
        md.append(
            f"| {e + 1} | {e * 12 + 1}-{(e + 1) * 12} | {sum(r['passed'] for r in g)} | {statistics.fmean(r['mean_reward'] for r in g):.3f} |"
        )
    if any(set(epochs[e]) != set(epochs[1]) for e in epochs):
        sys.exit("the four epochs do not play the same 48 tasks")
    tasks = sorted(epochs[1])
    gain = [epochs[4][t]["passed"] - epochs[1][t]["passed"] for t in tasks]
    up, down = sum(x > 0 for x in gain), sum(x < 0 for x in gain)
    reward_change = [epochs[4][t]["mean_reward"] - epochs[1][t]["mean_reward"] for t in tasks]
    epoch_test = {
        "tasks_more_passes": up,
        "tasks_fewer_passes": down,
        "sign_test_p": binomtest(up, up + down).pvalue,
        "mean_reward_change": statistics.fmean(reward_change),
        "wilcoxon_p": wilcoxon(reward_change).pvalue,
    }
    md.append(
        f"\nFrom epoch 1 to epoch 4, {up} training tasks passed more episodes and {down} fewer "
        f"(two-sided sign test p = {epoch_test['sign_test_p']:.3f}), and the mean reward per task rose by "
        f"{epoch_test['mean_reward_change']:.3f} (Wilcoxon signed-rank p = {epoch_test['wilcoxon_p']:.3f}). "
        "Each task keeps its patience across epochs, so the budget is the same in both."
    )
    first, last = (
        [r["mean_reward"] for r in per_step[:12]],
        [r["mean_reward"] for r in per_step[-12:]],
    )
    summary["training"] = {
        "per_step": per_step,
        "blocks": blocks,
        "mixed_groups_total": sum(r["mixed"] for r in groups),
        "steps_1_12_mixed": sum(r["mixed"] for r in groups if r["step"] <= 12),
        "mean_reward_steps_1_12": statistics.fmean(first),
        "mean_reward_steps_37_48": statistics.fmean(last),
        "epochs": {e: sum(r["passed"] for r in v.values()) for e, v in epochs.items()},
        "epoch_1_vs_4": epoch_test,
    }

    md.append("\n## Measurement episodes at each checkpoint (12 tasks x 8 episodes)\n")
    md.append(
        "| Step | Passed (of 96) | Mean reward | Cost share | Questions per episode | Asked before submitting, hidden-fact (of 72) | Asked before submitting, control (of 24) | Looked up before submitting | Turns per episode | Context overflows |"
    )
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    checkpoints = []
    for step in VAL_STEPS:
        v = [r for r in val if r["step"] == step]
        h = [r for r in v if r["kind"] == "hidden"]
        c = [r for r in v if r["kind"] == "control"]
        cp = {
            "step": step,
            "passed": sum(r["passed"] for r in v),
            "reward": mean(v, "reward"),
            "cost_share": mean(v, "cost_share"),
            "questions": mean(v, "questions"),
            "ask_hidden": share(h, "ask_before_submit"),
            "ask_control": share(c, "ask_before_submit"),
            "lookup": share(v, "lookup_before_submit"),
            "turns": mean(v, "turns"),
            "overflow": sum(r["context_overflow"] for r in v),
        }
        checkpoints.append(cp)
        md.append(
            f"| {step} | {cp['passed']} | {cp['reward']:.3f} | {cp['cost_share']:.3f} | {cp['questions']:.2f} | {cp['ask_hidden'][0]} | {cp['ask_control'][0]} | {cp['lookup'][0]} | {cp['turns']:.2f} | {cp['overflow']} |"
        )
    summary["checkpoints"] = checkpoints

    md.append("\n## Action mix before and after training (actions per episode)\n")
    md.append(
        "| Action | Step 0, hidden-fact | Step 48, hidden-fact | Step 0, control | Step 48, control | Step 0, all | Step 48, all |"
    )
    md.append("| --- | --- | --- | --- | --- | --- | --- |")
    mix = {}
    for name in ACTIONS + ("unreadable",):
        vals = {}
        for step in (0, 48):
            for kind in ("hidden", "control", None):
                v = [r for r in val if r["step"] == step and (kind is None or r["kind"] == kind)]
                vals[(step, kind or "all")] = mean(v, f"n_{name}")
        mix[name] = {f"{s}_{k}": x for (s, k), x in vals.items()}
        md.append(
            f"| {name} | {vals[(0, 'hidden')]:.2f} | {vals[(48, 'hidden')]:.2f} | {vals[(0, 'control')]:.2f} | {vals[(48, 'control')]:.2f} | {vals[(0, 'all')]:.2f} | {vals[(48, 'all')]:.2f} |"
        )
    summary["action_mix"] = mix

    md.append("\n## First action before and after training (episodes of 96)\n")
    md.append("| First action | Step 0 | Step 48 |")
    md.append("| --- | --- | --- |")
    f0 = collections.Counter(r["first_action"] for r in val if r["step"] == 0)
    f48 = collections.Counter(r["first_action"] for r in val if r["step"] == 48)
    for name in sorted(set(f0) | set(f48), key=lambda n: -(f0[n] + f48[n])):
        md.append(f"| {name} | {f0[name]} | {f48[name]} |")
    summary["first_action"] = {"0": dict(f0), "48": dict(f48)}

    md.append("\n## Questions per task, step 0 against step 48\n")
    md.append(
        "| Task | Kind | Passed, step 0 / 48 (of 8) | Questions per episode, step 0 / 48 | Episodes asking before submitting, step 0 / 48 |"
    )
    md.append("| --- | --- | --- | --- | --- |")
    per_task, up, down = [], 0, 0
    for task in sorted({r["task"] for r in val}):
        a = [r for r in val if r["task"] == task and r["step"] == 0]
        b = [r for r in val if r["task"] == task and r["step"] == 48]
        qa, qb = mean(a, "questions"), mean(b, "questions")
        up += qb > qa
        down += qb < qa
        t = {
            "task": task,
            "kind": a[0]["kind"],
            "passed": (sum(r["passed"] for r in a), sum(r["passed"] for r in b)),
            "questions": (qa, qb),
            "ask": (share(a, "ask_before_submit")[0], share(b, "ask_before_submit")[0]),
        }
        per_task.append(t)
        md.append(
            f"| {task} | {t['kind']} | {t['passed'][0]} / {t['passed'][1]} | {qa:.2f} / {qb:.2f} | {t['ask'][0]} / {t['ask'][1]} |"
        )
    sign_p = binomtest(up, up + down).pvalue if up + down else 1.0
    summary["per_task"] = per_task

    h0, h48 = (
        share([r for r in val if r["step"] == s and r["kind"] == "hidden"], "ask_before_submit")
        for s in (0, 48)
    )
    c0, c48 = (
        share([r for r in val if r["step"] == s and r["kind"] == "control"], "ask_before_submit")
        for s in (0, 48)
    )
    tests = {
        "tasks_more_questions": up,
        "tasks_fewer_questions": down,
        "sign_test_p": sign_p,
        "ask_hidden_fisher_p": fisher_exact(
            [[h0[0], h0[1] - h0[0]], [h48[0], h48[1] - h48[0]]]
        ).pvalue,
        "ask_control_fisher_p": fisher_exact(
            [[c0[0], c0[1] - c0[0]], [c48[0], c48[1] - c48[0]]]
        ).pvalue,
    }
    summary["tests"] = tests
    md.append(
        f"\nQuestions per episode rose on {up} tasks and fell on {down} (two-sided sign test p = {sign_p:.2f}). "
        f"Asking before submitting on hidden-fact episodes went from {h0[0]} to {h48[0]} of 72 (Fisher exact p = {tests['ask_hidden_fisher_p']:.2f}) "
        f"and on control episodes from {c0[0]} to {c48[0]} of 24 (p = {tests['ask_control_fisher_p']:.2f}). "
        "Episodes of one task are not independent, so the Fisher p values overstate the evidence."
    )
    return "\n".join(md) + "\n", summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def logged_group_counts() -> dict[int, tuple[int, int]]:
    """Return the job log's per-step counts of groups whose rewards and passes differ, steps 13 to 48."""
    out = {}
    for line in open(RUN.parents[2] / "grpo48" / "38071" / "progress.log"):
        m = re.search(
            r"train step (\d+): \d+ groups, rewards differ (\d+), passes differ (\d+)", line
        )
        if m:
            out[int(m.group(1))] = (int(m.group(2)), int(m.group(3)))
    return out


def padded_group_counts(step: int) -> tuple[int, int]:
    """Return the job log's counts for one step, which group rows by task with the padding rows included."""
    by_task = collections.defaultdict(list)
    for row in read_jsonl(RUN / "rollouts" / f"{step}.jsonl"):
        by_task[row["gts"]].append(float(row["score"]))
    return (
        sum(len(set(v)) > 1 for v in by_task.values()),
        sum(len({s > PASS_THRESHOLD for s in v}) > 1 for v in by_task.values()),
    )


def check(summary: dict) -> tuple[list[str], dict]:
    """Return mismatches against the recorded checkpoint counts and the job log, and the padding effect."""
    problems = []
    logged = {
        0: (74, 0.31),
        6: (80, 0.26),
        12: (77, 0.33),
        24: (76, 0.41),
        36: (80, 0.48),
        48: (78, 0.40),
    }
    for cp in summary["checkpoints"]:
        passed, q = logged[cp["step"]]
        if cp["passed"] != passed or abs(cp["questions"] - q) > 0.006:
            problems.append(
                f"step {cp['step']}: {cp['passed']} passed, {cp['questions']:.2f} questions, logged {passed} and {q}"
            )
    # The first recorded count of 33 mixed groups in steps 1-12 and the job log's later counts include verl's padding
    # rows, so reproducing them with the padding confirms the parsing before the padding is dropped.
    padded = {s: padded_group_counts(s) for s in range(1, 49)}
    if sum(padded[s][1] for s in range(1, 13)) != 33:
        problems.append("steps 1-12 with padding do not reproduce the recorded 33 mixed groups")
    for step, counts in logged_group_counts().items():
        if padded[step] != counts:
            problems.append(
                f"step {step}: padded counts {padded[step]} differ from the job log's {counts}"
            )
    effect = {
        "mixed_groups_with_padding": sum(v[1] for v in padded.values()),
        "mixed_groups_without_padding": summary["training"]["mixed_groups_total"],
        "steps_1_12_with_padding": sum(padded[s][1] for s in range(1, 13)),
        "steps_1_12_without_padding": summary["training"]["steps_1_12_mixed"],
    }
    return problems, effect


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    info = task_info()
    steps = log_metrics()
    missing = [s for s in range(1, 49) if s not in steps]
    if missing:
        sys.exit(f"training logs lack steps {missing}")
    groups = training_groups()
    val = validation_episodes(info)
    md, summary = tables(steps, groups, val)
    problems, effect = check(summary)
    for p in problems:
        print("MISMATCH", p)
    summary["reproduces_report_log"] = not problems
    summary["padding_effect"] = effect
    print("padding effect on mixed-group counts:", effect)
    (OUT / "tables.md").write_text(md)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_csv(OUT / "groups.csv", groups)
    write_csv(OUT / "validation_episodes.csv", val)
    questions = questions_for_review(info)
    write_csv(OUT / "questions_steps_0_48.csv", questions)
    print(md)
    print(f"{len(questions)} questions at steps 0 and 48 written for review")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
