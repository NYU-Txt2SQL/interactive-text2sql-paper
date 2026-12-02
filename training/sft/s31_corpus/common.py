"""Shared pieces of the S3.1 asking-data pipeline: tasks, the model client and episode replay.

The pipeline targets the decision S3 gets wrong: a definition lookup for a term returns nothing,
because the fact is withheld, and S3 then guesses. harvest.py collects those states from S3's own
episodes, continue_ask.py replays each one, forces a question about the term and lets the teacher
finish, and build.py turns the passing continuations into SFT examples.
"""

import json
import os
from pathlib import Path

from interactive_text2sql.rl.chat import STOPS
from interactive_text2sql.rl.episode import Episode

TASKS = Path("data/bird/train/bird_train_tasks.jsonl")
DATA_ROOT = Path("data/bird/train")
REPLY_TOKENS = 4096
MISS = "No definition is available to you for the knowledge name"
# Tasks already used for S3's SFT data, GRPO or evaluation of training behaviour
EXCLUDE = [
    "bird_train_teacher_p0.jsonl",
    "bird_train_teacher_p6.jsonl",
    "bird_train_teacher_p14.jsonl",
    "bird_train_teacher50.jsonl",
    "bird_train_j4_smoke.jsonl",
    "bird_train_j4_main.jsonl",
    "bird_train_grpo50.jsonl",
    "bird_train_j7measure12.jsonl",
]


def load_tasks() -> dict[str, dict]:
    """Return the BIRD training tasks by instance id."""
    return {json.loads(line)["instance_id"]: json.loads(line) for line in TASKS.open()}


def excluded_ids() -> set[str]:
    """Return the ids of training tasks earlier work already used."""
    ids = set()
    for name in EXCLUDE:
        path = DATA_ROOT / name
        if path.exists():
            ids |= {json.loads(line)["instance_id"] for line in path.open()}
    return ids


def read_jsonl(path: Path) -> list[dict]:
    """Return the rows of a JSON Lines file, or an empty list when it does not exist."""
    return [json.loads(line) for line in path.open()] if path.exists() else []


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row and flush it, so a crash loses at most the row being written."""
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class Model:
    """Send each turn's rebuilt prompt to an OpenAI-compatible server and return the reply."""

    def __init__(self, base_url: str, temperature: float = 0.0, fake: bool = False):
        self.fake = fake
        # The offline test's fake model looks this term up on its first turn
        self.fake_term = ""
        self.temperature = temperature
        if not fake:
            from openai import OpenAI

            self.client = OpenAI(
                base_url=base_url,
                api_key=os.getenv("LOCAL_OPENAI_API_KEY", "local-no-key"),
                timeout=600,
                max_retries=3,
            )
            self.name = self.client.models.list().data[0].id

    def __call__(self, prompt: str) -> tuple[str, bool]:
        """Return the reply to one prompt and whether it used the whole reply limit."""
        if self.fake:
            return fake_reply(prompt, self.fake_term), False
        completion = self.client.chat.completions.create(
            model=self.name,
            # The runner sends each turn's rebuilt prompt as the only user message
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=REPLY_TOKENS,
            stop=STOPS,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        used = completion.usage.completion_tokens if completion.usage else 0
        return completion.choices[0].message.content or "", used >= REPLY_TOKENS


def fake_reply(prompt: str, term: str) -> str:
    """Look the hidden term up on the first turn and submit after, for the offline test."""
    from interactive_text2sql.rl.toy import reply

    if "Remaining budget" not in prompt:
        return reply("Check the term.", "Environment", f"get_knowledge_definition('{term}')")
    return reply("Try it.", "User", "submit('SELECT 1')")


def fake_user(question: str, task: dict) -> str:
    """Answer every question with the task's first hidden fact, for the offline test."""
    hidden = task.get("knowledge_ambiguity") or [{"fact": "no hidden fact"}]
    return hidden[0]["fact"]


def start(task: dict, patience: int, user) -> Episode:
    """Return a new episode of the task in the compact layout the evaluation uses."""
    return Episode.start(
        task, DATA_ROOT, user, patience, context_mode="compact", reply_tokens=REPLY_TOKENS
    )


def lookup_argument(action: str) -> str:
    """Return the knowledge name a definition lookup asked for."""
    return action[action.find("(") + 1 : action.rfind(")")].strip().strip("'\"")
