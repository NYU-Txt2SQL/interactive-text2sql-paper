"""Ask the teacher-data judge whether S3's and S4's questions and lookups at GRPO steps 0 and 48 target the hidden fact.

Each measurement episode on a hidden-fact task becomes a record in the runner's shape, so the judge
in sft_data.py sees the same prompt it gave the teacher runs that were checked by hand. The judge
runs twice: once per episode on every question and lookup before the first submission, and once
per question on each ask() alone. Answers are cached, so a rerun makes no new calls.

Usage, from the repo root:
  uv run python training/grpo/grpo_signal/judge_questions.py --dry-run
  uv run --env-file .env python training/grpo/grpo_signal/judge_questions.py
"""

import argparse
import collections
import csv
import json
import re
from pathlib import Path

from scipy.stats import fisher_exact

from interactive_text2sql.sft_data import Judge, judge_prompt, targeting_actions

RUN = Path("outputs/burst_grpo48/grpo12/37858/grpo")
TASKS = Path("data/bird/train/bird_train_tasks.jsonl")
OUT = Path("outputs/j13_j16_analysis")
ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.S)


def episodes(step: int) -> dict[str, list[dict]]:
    """Return the measurement episodes of one checkpoint, with turns in order."""
    out = collections.defaultdict(list)
    for line in open(RUN / "validation" / f"{step}.jsonl"):
        row = json.loads(line)
        out[row["uid"].rsplit("_", 1)[0]].append(row)
    for turns in out.values():
        turns.sort(key=lambda r: int(r["uid"].rsplit("_", 1)[1]))
    return out


def record(task: dict, turns: list[dict]) -> dict:
    """Return an episode in the runner's record shape, holding the task and each turn's action."""
    history = []
    for i, turn in enumerate(turns):
        m = ACTION_RE.search(turn["output"] or "")
        history.append({"turn": i, "action": m.group(1).strip() if m else ""})
    return {
        "original_data": task,
        "interaction_history": history,
        "passed": float(turns[-1]["passed"]) > 0.5,
    }


def build() -> tuple[list[dict], list[dict]]:
    """Return the episode records and the one-question records for steps 0 and 48."""
    tasks = {json.loads(line)["instance_id"]: json.loads(line) for line in open(TASKS)}
    per_episode, per_question = [], []
    for step in (0, 48):
        for key, turns in episodes(step).items():
            task = tasks[turns[0]["gts"]]
            if not task["knowledge_ambiguity"]:
                continue
            rec = record(task, turns)
            rec.update(step=step, episode=key)
            per_episode.append(rec)
            for t in rec["interaction_history"]:
                if t["action"].startswith("ask("):
                    # The question alone, placed before a submit so the judge reads only it
                    one = {
                        "original_data": task,
                        "step": step,
                        "episode": key,
                        "turn": t["turn"],
                        "passed": rec["passed"],
                        "question": t["action"],
                        "interaction_history": [t, {"turn": t["turn"] + 1, "action": "submit()"}],
                    }
                    per_question.append(one)
    return per_episode, per_question


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run", action="store_true", help="count the calls and print one prompt"
    )
    args = parser.parse_args()
    per_episode, per_question = build()
    with_actions = [r for r in per_episode if targeting_actions(r)]
    prompts = {judge_prompt(r) for r in with_actions} | {judge_prompt(r) for r in per_question}
    judge = Judge(OUT / "judge_cache.jsonl")
    new = [p for p in prompts if judge.key(p) not in judge.cache]
    print(
        f"hidden-fact episodes: {len(per_episode)}, with a question or lookup before submitting: "
        f"{len(with_actions)}; questions: {len(per_question)}; distinct prompts {len(prompts)}, "
        f"not cached {len(new)}"
    )
    if args.dry_run:
        print(judge_prompt(per_question[0]))
        return 0

    episode_verdicts, question_verdicts = [], []
    for rec in per_episode:
        # judge_all keys by task id, so each episode is judged on its own
        v = judge.judge_all([rec])[rec["original_data"]["instance_id"]]
        episode_verdicts.append(
            {
                "step": rec["step"],
                "task": rec["original_data"]["instance_id"],
                "episode": rec["episode"],
                "passed": rec["passed"],
                "actions": len(targeting_actions(rec)),
                "targets_hidden_fact": v["targets_hidden_fact"],
                "evidence": v["evidence"],
                "reason": v["reason"],
            }
        )
    for rec in per_question:
        v = judge.judge_all([rec])[rec["original_data"]["instance_id"]]
        question_verdicts.append(
            {
                "step": rec["step"],
                "task": rec["original_data"]["instance_id"],
                "episode": rec["episode"],
                "turn": rec["turn"],
                "passed": rec["passed"],
                "question": rec["question"],
                "targets_hidden_fact": v["targets_hidden_fact"],
                "reason": v["reason"],
            }
        )

    for name, rows in (
        ("judge_episodes.csv", episode_verdicts),
        ("judge_questions.csv", question_verdicts),
    ):
        with open(OUT / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    md = [
        "## Judge verdicts on hidden-fact tasks, steps 0 and 48\n",
        "| Step | Hidden-fact episodes | With a question or lookup before submitting | Targeting the hidden fact | Targeting and passed | Questions asked | Questions targeting the hidden fact | Unreadable verdicts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    summary = {}
    for step in (0, 48):
        e = [r for r in episode_verdicts if r["step"] == step]
        q = [r for r in question_verdicts if r["step"] == step]
        s = {
            "episodes": len(e),
            "with_actions": sum(r["actions"] > 0 for r in e),
            "targeting": sum(r["targets_hidden_fact"] is True for r in e),
            "targeting_passed": sum(r["targets_hidden_fact"] is True and r["passed"] for r in e),
            "questions": len(q),
            "questions_targeting": sum(r["targets_hidden_fact"] is True for r in q),
            "unreadable": sum(r["targets_hidden_fact"] is None for r in e + q),
        }
        summary[step] = s
        md.append(
            f"| {step} | {s['episodes']} | {s['with_actions']} | {s['targeting']} | {s['targeting_passed']} | "
            f"{s['questions']} | {s['questions_targeting']} | {s['unreadable']} |"
        )
    a, b = summary[0], summary[48]
    p_ep = fisher_exact(
        [
            [a["targeting"], a["episodes"] - a["targeting"]],
            [b["targeting"], b["episodes"] - b["targeting"]],
        ]
    ).pvalue
    summary["targeting_episodes_fisher_p"] = p_ep
    summary["judge_calls"] = judge.calls
    md.append(
        f"\nEpisodes targeting the hidden fact: {a['targeting']} of {a['episodes']} at step 0 and "
        f"{b['targeting']} of {b['episodes']} at step 48 (Fisher exact p = {p_ep:.2f}; episodes of one task "
        f"are not independent, so this overstates the evidence). Judge calls this run: {judge.calls}."
    )
    (OUT / "judge_tables.md").write_text("\n".join(md) + "\n")
    (OUT / "judge_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
