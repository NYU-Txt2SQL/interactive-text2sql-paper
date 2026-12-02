"""Compare asking the quantity first, asking the condition first and S3's own choice on chain tasks.

Each audited task is a BIRD training task whose two hidden facts form a chain: a formula, such as a
percentage, that contains the condition the question names. From the task's opening state the
audit plays three branches under the evaluation rules, at patience 6:

  quantity   the first action is a fixed question about how the requested quantity is computed
  condition  the first action is a fixed question about the named condition
  natural    S3 chooses its own first action

After the first action, frozen S3 finishes every branch greedily (temperature 0, thinking off, the
runner's stop strings and 4,096-token reply limit) against the local 9B server, with Luna as the
user. Each branch is its own episode with its own ledger, built by the same Episode code GRPO
training uses, so the cost and the pass result are the benchmark's. The output is one JSON line
per branch and a paired summary.

Run from the repository root with the S3-interaction GGUF served on port 8082:
    LOCAL_OPENAI_API_KEY=... uv run --env-file .env python analysis/question_chains/branch_audit.py \
        --out outputs/qqueue/audit --limit 25 [--shard 0/3]
--fake replaces the server and Luna with canned replies, to test the mechanics offline.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from interactive_text2sql.bird_tasks import fact_entry, normalized
from interactive_text2sql.ledger import CONTEXT_OVERFLOW
from interactive_text2sql.rl.chat import STOPS
from interactive_text2sql.rl.episode import Episode
from interactive_text2sql.rl.toy import reply

TASKS = Path("data/bird/train/bird_train_tasks.jsonl")
DATA_ROOT = Path("data/bird/train")
PAIRS = Path("outputs/qqueue/pairs_train.csv")
PATIENCE = 6
REPLY_TOKENS = 4096
PER_DATABASE = 2
THOUGHT = "Before writing the SQL I need to clarify one point with the user."


def left_side(fact: str) -> str:
    """Return the quantity a formula hint defines, the text before its first equals sign."""
    return fact.split("=")[0].strip() if "=" in fact else ""


def candidates(tasks: dict[str, dict]) -> list[dict]:
    """Return the chain pairs whose question names the quantity the formula defines, or its term.

    At most PER_DATABASE tasks come from one database, picked by a fixed hash of the task id.
    """
    rows = []
    for row in csv.DictReader(PAIRS.open()):
        if row["link"] != "contains_condition_or_text" or row["settles"] != "b":
            continue
        question = normalized(tasks[row["instance_id"]]["amb_user_query"])
        quantity = left_side(row["other_fact"]) if "refers to" not in row["other_fact"] else ""
        if quantity and normalized(quantity) in question:
            row["quantity"], row["quantity_is_formula"] = quantity, True
        elif row["other_named"] == "True":
            row["quantity"], row["quantity_is_formula"] = (
                fact_entry(row["other_fact"])["term"],
                False,
            )
        else:
            continue
        row["condition"] = fact_entry(row["first_fact"])["term"]
        row["condition_snippet"] = fact_entry(row["first_fact"])["sql_snippet"]
        rows.append(row)
    rows.sort(key=lambda r: hashlib.sha256(r["instance_id"].encode()).hexdigest())
    picked, per_db = [], {}
    for row in rows:
        if per_db.get(row["database"], 0) < PER_DATABASE:
            per_db[row["database"]] = per_db.get(row["database"], 0) + 1
            picked.append(row)
    return picked


def states_condition(answer: str, snippet: str) -> bool:
    """Return whether a reply names every column and literal of the condition's SQL."""
    pieces = re.findall(r"'[^']*'|\"[^\"]*\"|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?", snippet)
    keywords = {"and", "or", "not", "in", "like", "is", "null", "between", "case", "when", "then"}
    pieces = [p.strip("'\"").lower() for p in pieces if p.lower() not in keywords]
    text = answer.lower()
    return bool(pieces) and all(p in text for p in pieces)


class Agent:
    """Send each turn's rebuilt prompt to the local S3 server and return its reply."""

    def __init__(self, fake: bool):
        self.fake = fake
        if not fake:
            from openai import OpenAI

            self.client = OpenAI(
                base_url=os.getenv("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:8082/v1"),
                api_key=os.environ["LOCAL_OPENAI_API_KEY"],
                timeout=600,
                max_retries=3,
            )
            self.model = self.client.models.list().data[0].id

    def __call__(self, prompt: str) -> tuple[str, bool]:
        """Return the reply to one prompt and whether it used the whole reply limit."""
        if self.fake:
            return reply("Try it.", "User", "submit('SELECT 1')"), False
        completion = self.client.chat.completions.create(
            model=self.model,
            # The runner sends each turn's rebuilt prompt as the only user message
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=REPLY_TOKENS,
            stop=STOPS,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        used = completion.usage.completion_tokens if completion.usage else 0
        return completion.choices[0].message.content or "", used >= REPLY_TOKENS


def fake_user(question: str, task: dict) -> str:
    """Answer every question with the task's first hidden fact, for the offline test."""
    return task["knowledge_ambiguity"][0]["fact"]


def play(task: dict, first: str | None, agent: Agent, user) -> dict:
    """Play one branch to the end and return its outcome and actions."""
    episode = Episode.start(
        task, DATA_ROOT, user, PATIENCE, context_mode="compact", reply_tokens=REPLY_TOKENS
    )
    started = time.monotonic()
    if first is not None:
        episode.step(first)
    while not episode.done:
        try:
            text, cut = agent(episode.prompt())
        except Exception as error:  # the server refuses a prompt past its context
            if "context" in str(error).lower():
                episode.overflow()
                break
            raise
        episode.step(text, cut)
    history = episode.status.interaction_history
    ledger = episode.ledger
    asks = [turn for turn in history if str(turn.get("action", "")).startswith("ask(")]
    return {
        "passed": bool(ledger.passed),
        "first_submission_passed": ledger.first_submission_passed,
        "cost": round(ledger.cost, 2),
        "budget": ledger.budget,
        "reward": round(ledger.reward(), 4),
        "questions": ledger.questions,
        "submissions": ledger.submissions,
        "turns": len(history),
        "ended_by": ledger.ended_by,
        "context_overflow": ledger.ended_by == CONTEXT_OVERFLOW,
        "actions": [str(turn.get("action", ""))[:300] for turn in history],
        "first_reply": str(asks[0].get("observation", ""))[:1500] if asks else "",
        "asks": [str(turn.get("action", ""))[:300] for turn in asks],
        "seconds": round(time.monotonic() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--shard", default="0/1", help="i/n: play every n-th task from the i-th")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split("/"))
    tasks = {json.loads(line)["instance_id"]: json.loads(line) for line in TASKS.open()}
    chosen = candidates(tasks)[: args.limit][index::count]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"branches_{index}of{count}.jsonl"
    done = (
        {(r["instance_id"], r["branch"]) for r in map(json.loads, out.open())}
        if out.exists()
        else set()
    )
    agent = Agent(args.fake)
    if args.fake:
        user = fake_user
    else:
        from interactive_text2sql.rl.simulator import LanguageModelUser

        user = LanguageModelUser(data_root=DATA_ROOT)
    print(f"{len(chosen)} tasks in shard {args.shard}", flush=True)
    for row in chosen:
        task = tasks[row["instance_id"]]
        branches = {
            # A formula is asked about as a calculation, a defined term by its meaning
            "quantity": reply(
                THOUGHT, "User", f'ask("How should the {row["quantity"]} be calculated?")'
            )
            if row["quantity_is_formula"]
            else reply(THOUGHT, "User", f'ask("What does \\"{row["quantity"]}\\" mean here?")'),
            "condition": reply(
                THOUGHT, "User", f'ask("What does \\"{row["condition"]}\\" mean here?")'
            ),
            "natural": None,
        }
        for branch, first in branches.items():
            if (row["instance_id"], branch) in done:
                continue
            result = play(task, first, agent, user)
            result.update(
                instance_id=row["instance_id"],
                database=row["database"],
                branch=branch,
                quantity=row["quantity"],
                condition=row["condition"],
                reply_states_condition=states_condition(
                    result["first_reply"], row["condition_snippet"]
                )
                if branch == "quantity"
                else None,
            )
            with out.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
            print(
                f"{row['instance_id']} {branch}: passed={result['passed']} cost={result['cost']} "
                f"questions={result['questions']} turns={result['turns']} {result['seconds']}s",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
