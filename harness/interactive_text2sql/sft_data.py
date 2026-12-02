"""Build S3's supervised fine-tuning data from the teacher's runs of the batch runner.

A run folder holds results.jsonl, one record per task, and results.jsonl.agent_raw_turn_N.jsonl, one
row per task that the agent answered at turn N with the exact prompt and reply. The builder keeps
the runs that show the habits S3 should learn, then turns each agent turn of a kept run into one
example: the prompt the student would see at that turn as the user message, and the teacher's reply
as the harness acted on it as the assistant message.

The evaluation runner sends the agent one user message per turn, rebuilt from the first prompt and
the turns so far, and the example reproduces that message exactly. Every prompt is checked against
the runner's own prompt builder, which also locates a teacher guidance block so it can be removed.

Run with `uv run python -m interactive_text2sql.sft_data build RUN_DIR ... --out FILE.jsonl`, and
add `--judge` with `uv run --env-file .env` so the OpenAI client finds its key.
"""

import argparse
import glob
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.action_rules import (  # noqa: E501
    FORMAT_ERRORS,
    calculate_initial_budget,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.context import (  # noqa: E501
    build_prompt,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    build_initial_agent_prompt,
    close_stopped_action,
    guidance_block,
    has_action,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E501
    SampleStatus,
)
from interactive_text2sql.rl.chat import reply_end

# Escaped quotes inside submit(): the shell forms '"'"' and '\'', backslash escapes, a doubled
# quote inside a word, and a double-quoted string wrapped in single quotes. The runner's unquote
# turns some of these into a different string than the model meant, and they fail 14 to 20 of 100
# BIRD dev tasks for the 9B, so the student is never shown them.
ESCAPED_QUOTES = re.compile(r"""'"'"'|'\\''|\\'|\\"|[^\s(=,]''[^\s),]|'"[^"']+"'""")

SPLIT_SEED = 20261117
VALIDATION_SHARE = 0.05
JUDGE_MODEL = "gpt-6-luna"
TIERS = ("ideal", "plain")
# The verdict for a run that made no question or lookup, which needs no judge call
NO_ACTIONS = {
    "targets_hidden_fact": False,
    "evidence": "",
    "reason": "no question or lookup before the first submission",
}
GUIDANCE_FILE = Path(__file__).with_name("teacher_guidance.txt")
PATIENCE_LINE = re.compile(r"User patience budget: (\d+)")


def escaped_submit(action: str) -> bool:
    """Return whether an action is a submit() whose SQL uses escaped or doubled quotes."""
    return action.strip().startswith("submit(") and bool(ESCAPED_QUOTES.search(action))


def hidden_terms(task: dict) -> list[str]:
    """Return the lower-cased terms of the facts the task hides from the agent."""
    return [k["term"].lower() for k in task.get("knowledge_ambiguity") or []]


def first_submission(history: list[dict]) -> int:
    """Return the index of the first submit() in the history, or its length if there is none."""
    return next(
        (i for i, t in enumerate(history) if t["action"].strip().startswith("submit(")),
        len(history),
    )


def targeting_actions(record: dict) -> list[dict]:
    """Return the questions and knowledge lookups the agent made before its first submission."""
    history = record["interaction_history"]
    return [
        {"turn": t["turn"], "action": t["action"].strip()}
        for t in history[: first_submission(history)]
        if t["action"]
        .strip()
        .startswith(("ask(", "get_knowledge_definition(", "get_column_meaning("))
    ]


@dataclass
class RunCheck:
    """Hold the selection facts for one finished task of one run folder."""

    task_id: str
    hidden: bool
    passed: bool
    escaped: bool
    asked_before_submit: bool
    asked_any: bool
    looked_up_hidden: bool
    format_errors: bool
    infrastructure: bool
    malformed: int
    tiers: list[str] = field(default_factory=list)


def check_run(record: dict) -> RunCheck:
    """Return the selection facts and the tiers a finished task's record belongs to.

    A run is ideal when it passed, quotes plainly in every submit(), did not end on format errors or
    an infrastructure failure, and either asked a question or looked up a hidden term by name before
    its first submission on a task hiding a fact, or asked nothing at all on a control task. A run
    is plain when it meets every condition except the one about asking.
    """
    ledger = record["ledger"]
    history = record["interaction_history"]
    terms = hidden_terms(record["original_data"])
    before = history[: first_submission(history)]
    actions = [t["action"].strip() for t in history]
    check = RunCheck(
        task_id=record["original_data"]["instance_id"],
        hidden=bool(terms),
        passed=bool(ledger.get("passed")),
        escaped=any(escaped_submit(a) for a in actions),
        asked_before_submit=any(t["action"].strip().startswith("ask(") for t in before),
        asked_any=any(a.startswith("ask(") for a in actions),
        looked_up_hidden=any(
            t["action"].strip().startswith("get_knowledge_definition(")
            and any(term in t["action"].lower() for term in terms)
            for t in before
        ),
        format_errors=ledger.get("ended_by") == FORMAT_ERRORS,
        infrastructure=bool(ledger.get("infrastructure_failure")),
        malformed=int(ledger.get("malformed") or 0),
    )
    plain = (
        check.passed and not check.escaped and not check.format_errors and not check.infrastructure
    )
    if plain:
        check.tiers.append("plain")
        habit = (
            (check.asked_before_submit or check.looked_up_hidden)
            if check.hidden
            else not check.asked_any
        )
        if habit:
            check.tiers.append("ideal")
    return check


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """Return the rows of a JSON Lines file and how many lines could not be parsed.

    A run in progress may be rewriting the file, so a broken line is counted and skipped.
    """
    rows, broken = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                broken += 1
    return rows, broken


def logged_patience(run_dir: Path) -> int | None:
    """Return the patience budget a run folder's log states near its start, or None."""
    log = run_dir / "experiment.log"
    if not log.exists():
        return None
    with open(log, encoding="utf-8", errors="replace") as handle:
        for _, line in zip(range(50), handle, strict=False):
            match = PATIENCE_LINE.search(line)
            if match:
                return int(match.group(1))
    return None


def budget_patience(record: dict) -> int:
    """Return a task's patience budget as its total budget minus the part the task itself sets."""
    base, _ = calculate_initial_budget(record["original_data"], 0)
    return int(round(record["total_budget"] - base))


def raw_turns(run_dir: Path) -> dict[int, dict[int, dict]]:
    """Return the agent's raw turn rows keyed by task idx and then by turn number."""
    turns: dict[int, dict[int, dict]] = {}
    for path in glob.glob(str(run_dir / "results.jsonl.agent_raw_turn_*.jsonl")):
        number = int(re.search(r"agent_raw_turn_(\d+)\.jsonl$", path).group(1))
        rows, _ = read_jsonl(Path(path))
        for row in rows:
            turns.setdefault(row["id"], {})[number] = row
    return turns


def student_first_prompt(record: dict) -> str:
    """Return the first prompt the runner would build for the task without teacher guidance."""
    status = SampleStatus(
        idx=record["idx"],
        original_data=record["original_data"],
        remaining_budget=record["total_budget"],
        total_budget=record["total_budget"],
    )
    budget = {"total_budget": record["total_budget"], "remaining_budget": record["total_budget"]}
    mode = record.get("context_mode") or "transcript"
    return build_initial_agent_prompt(status, budget, "mini_interact", mode)


def guidance_in(teacher_first: str, student_first: str) -> str | None:
    """Return the block a teacher's first prompt adds to the student's, or None for other changes.

    The block is empty when the prompts are equal. Guidance sits after the system message, so the
    two prompts share a prefix and a suffix and only the teacher's has text in between.
    """
    if teacher_first == student_first:
        return ""
    known = guidance_block(GUIDANCE_FILE.read_text(encoding="utf-8"))
    if known and teacher_first.replace(known, "", 1) == student_first:
        return known
    # A run may have used another guidance file, which sits in the same place
    prefix = 0
    limit = min(len(teacher_first), len(student_first))
    while prefix < limit and teacher_first[prefix] == student_first[prefix]:
        prefix += 1
    suffix = len(student_first) - prefix
    if teacher_first[len(teacher_first) - suffix :] != student_first[prefix:]:
        return None
    block = teacher_first[prefix : len(teacher_first) - suffix]
    # A difference that is not a whole inserted block would leave the student's prompt unbuildable
    if len(teacher_first) != len(student_first) + len(block):
        return None
    return block


def target_reply(row: dict, reply_tokens: int) -> str:
    """Return the reply as the runner acted on it, ending with its first finished action."""
    reply = row.get("response") or ""
    reply = reply[: reply_end(reply)]
    completion = (row.get("token_usage") or {}).get("completion_tokens") or 0
    return close_stopped_action(reply, completion >= reply_tokens)


@dataclass
class RunExamples:
    """Hold one task's examples, or the reason it produced none."""

    examples: list[dict]
    problem: str | None = None
    skipped_turns: int = 0
    guidance_removed: bool = False


def run_examples(record: dict, turns: dict[int, dict], run_dir: Path, patience: int) -> RunExamples:
    """Return one example per agent turn of a finished task, with each prompt checked.

    A turn is left out when its reply has no finished action, because the runner refused it and
    the student should not learn it. A task whose prompts differ from the runner's rebuild, or whose
    raw rows are missing or failed, produces no examples and says why.
    """
    history = record["interaction_history"]
    task = record["original_data"]
    student_first = student_first_prompt(record)
    block = guidance_in(record.get("current_prompt") or "", student_first)
    if block is None:
        return RunExamples([], "first prompt differs from the rebuild")
    reply_tokens = int(record.get("reply_token_limit") or 4096)
    examples, skipped = [], 0
    for number in range(1, len(history) + 1):
        row = turns.get(number)
        if row is None or row.get("error"):
            return RunExamples([], "raw turn row missing or failed")
        prompt = row["prompt"].replace(block, "", 1) if block else row["prompt"]
        expected = build_prompt(student_first, history[: number - 1], record.get("context_mode"))
        if prompt != expected:
            return RunExamples([], "later prompt differs from the rebuild")
        reply = target_reply(row, reply_tokens)
        cut = ((row.get("token_usage") or {}).get("completion_tokens") or 0) >= reply_tokens
        if not has_action(reply, cut):
            skipped += 1
            continue
        examples.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ],
                "task_id": task["instance_id"],
                "turn": number,
                "patience": patience,
                "hidden": bool(hidden_terms(task)),
                "run_dir": str(run_dir),
                "teacher_prompt_tokens": (row.get("token_usage") or {}).get("prompt_tokens"),
                "teacher_reply_tokens": (row.get("token_usage") or {}).get("completion_tokens"),
            }
        )
    return RunExamples(examples, None, skipped, bool(block))


JUDGE_PROMPT = """\
You are auditing transcripts of a text-to-SQL agent. The agent receives a user's question about a
database. Some facts needed to answer correctly were deliberately hidden from the agent: they
are not in its knowledge base, and only the user knows them. A good agent notices a hidden fact
is missing and either asks the user about it or tries to look it up, before it submits SQL.

Your job: decide whether at least one of the agent's questions or lookups listed below actually
targets one of the hidden facts. "Targets" means the action is seeking the specific meaning,
definition, threshold, formula, value or column mapping that the hidden fact provides, for the
term the fact defines. It need not use the exact wording of the term, and a question that
covers several things counts if one of them is the hidden fact.

It does NOT target the hidden fact if it asks or looks up something else: a different term, the
output format, a generic "anything else I should know?", confirmation of a fact the agent
already had, or a term that is merely nearby in the question.

User's question to the agent:
{question}

Hidden facts (term -> what the fact says):
{facts}

The agent's questions to the user and knowledge lookups before its first SQL submission, in
order:
{actions}

Answer with a single JSON object and nothing else:
{{"targets_hidden_fact": true or false, "evidence": "<the one action that best targets a hidden fact, copied exactly, or empty>", "reason": "<one short sentence>"}}"""  # noqa: E501


def judge_prompt(record: dict) -> str:
    """Return the judge's prompt for one task with a hidden fact."""
    task = record["original_data"]
    facts = "\n".join(
        f"- {k['term']} -> {k.get('fact') or k.get('sql_snippet', '')}"
        for k in task["knowledge_ambiguity"]
    )
    actions = "\n".join(f"{a['turn']}. {a['action']}" for a in targeting_actions(record))
    return JUDGE_PROMPT.format(
        question=task["amb_user_query"], facts=facts, actions=actions or "(none)"
    )


def parse_verdict(text: str) -> dict:
    """Return the judge's verdict from its reply, reading the first JSON object in it."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        verdict = {}
    value = verdict.get("targets_hidden_fact")
    return {
        "targets_hidden_fact": value if isinstance(value, bool) else None,
        "evidence": verdict.get("evidence", ""),
        "reason": verdict.get("reason", ""),
    }


class Judge:
    """Ask Luna whether a run's questions or lookups target a hidden fact, caching every answer.

    The cache is a JSON Lines file keyed by a hash of the model and prompt, so a rerun on the same
    runs makes no calls.
    """

    def __init__(self, cache_path: Path, model: str = JUDGE_MODEL, client: Any = None):
        self.cache_path = cache_path
        self.model = model
        self.client = client
        self.calls = 0
        self._last: dict[str, dict] = {}
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            rows, _ = read_jsonl(cache_path)
            self.cache = {row["key"]: row for row in rows}

    def key(self, prompt: str) -> str:
        """Return the cache key for a prompt sent to this judge's model."""
        return hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()

    def _ask(self, prompt: str) -> dict:
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(timeout=300, max_retries=5)
        # Sent in the request body, as the runner sends them, because the project's OpenAI library
        # does not know the reasoning-effort argument
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=400,
            extra_body={"reasoning_effort": "none", "temperature": 0.0},
        )
        self.calls += 1
        text = completion.choices[0].message.content or ""
        return {
            "key": self.key(prompt),
            "model": self.model,
            "served_model": completion.model,
            "reply": text,
            **parse_verdict(text),
        }

    def judge_all(self, records: list[dict], threads: int = 8) -> dict[str, dict]:
        """Return a verdict per task id, calling the model only for prompts not in the cache.

        A run with no question or lookup before its first submission cannot target a hidden fact,
        so it gets a negative verdict without a call.
        """
        verdicts = {
            r["original_data"]["instance_id"]: NO_ACTIONS
            for r in records
            if not targeting_actions(r)
        }
        prompts = {
            r["original_data"]["instance_id"]: judge_prompt(r)
            for r in records
            if targeting_actions(r)
        }
        asked = {judge_prompt(r) for r in records if targeting_actions(r)}
        missing = {p for p in asked if self.key(p) not in self.cache}
        with ThreadPoolExecutor(max_workers=threads) as pool:
            fresh = list(pool.map(self._ask, sorted(missing)))
        # An unreadable reply is kept for this build but not cached, so the next build asks again
        readable = [row for row in fresh if row["targets_hidden_fact"] is not None]
        if readable:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as handle:
                for row in readable:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        fresh_by_key = {row["key"]: row for row in fresh}
        self.cache.update({row["key"]: row for row in readable})
        verdicts.update(
            {
                task: self.cache.get(self.key(p)) or fresh_by_key[self.key(p)]
                for task, p in prompts.items()
            }
        )
        self._last = fresh_by_key
        return verdicts

    def verdict(self, record: dict) -> dict:
        """Return the verdict for one run from this build's answers, by its own prompt."""
        if not targeting_actions(record):
            return NO_ACTIONS
        key = self.key(judge_prompt(record))
        return self.cache.get(key) or self._last[key]


def split_tasks(
    task_ids: set[str], seed: int = SPLIT_SEED, share: float = VALIDATION_SHARE
) -> set[str]:
    """Return the task ids drawn for validation, at least one when there are two or more tasks."""
    ordered = sorted(task_ids)
    count = round(len(ordered) * share)
    if len(ordered) >= 2:
        count = max(1, count)
    return set(random.Random(seed).sample(ordered, count))


def load_tokenizer(path: str | None) -> Any:
    """Return a tokenizers.Tokenizer read from a folder or file, or None if it cannot be loaded."""
    if not path:
        return None
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    file = Path(path)
    return Tokenizer.from_file(str(file / "tokenizer.json" if file.is_dir() else file))


@dataclass
class Build:
    """Collect everything one build reads and decides, for the output files and the report."""

    tier: str
    run_dirs: list[str]
    checks: list[tuple[str, int, RunCheck]] = field(default_factory=list)
    verdicts: dict[tuple[str, str], dict] = field(default_factory=dict)
    examples: list[dict] = field(default_factory=list)
    kept: list[tuple[dict, RunCheck, int, str]] = field(default_factory=list)
    problems: Counter = field(default_factory=Counter)
    skipped_turns: int = 0
    guidance_runs: int = 0
    broken_lines: int = 0
    unfinished: int = 0
    judge_calls: int = 0


def build(run_dirs: list[Path], tier: str = "ideal", judge: Judge | None = None) -> Build:
    """Select the runs of a tier from each folder and return their examples and statistics.

    With a judge, a kept run on a task hiding a fact is dropped from the ideal tier when the judge
    finds that none of its questions or lookups targets the fact, unless it looked the hidden term
    up by name, which is evidence on its own. In the plain tier the verdict is only recorded.
    """
    result = Build(tier=tier, run_dirs=[str(d) for d in run_dirs])
    candidates = []
    turns_by_dir = {}
    for run_dir in run_dirs:
        records, broken = read_jsonl(run_dir / "results.jsonl")
        result.broken_lines += broken
        finished = [r for r in records if r.get("task_finished")]
        result.unfinished += len(records) - len(finished)
        if finished:
            turns_by_dir[str(run_dir)] = raw_turns(run_dir)
        logged = logged_patience(run_dir)
        for record in finished:
            check = check_run(record)
            patience = budget_patience(record) if logged is None else logged
            result.checks.append((str(run_dir), patience, check))
            if tier in check.tiers:
                candidates.append((record, check, patience, str(run_dir)))

    if judge is not None:
        before = judge.calls
        judge.judge_all([r for r, c, _, _ in candidates if c.hidden])
        # Keyed by run folder and task, so the same task from two folders keeps its own verdict
        result.verdicts = {
            (run_dir, c.task_id): judge.verdict(r) for r, c, _, run_dir in candidates if c.hidden
        }
        result.judge_calls = judge.calls - before

    for record, check, patience, run_dir in candidates:
        verdict = result.verdicts.get((run_dir, check.task_id)) if check.hidden else None
        rejected = (
            verdict is not None
            and verdict["targets_hidden_fact"] is False
            and not check.looked_up_hidden
        )
        if rejected and tier == "ideal":
            result.problems["judge found no targeting question or lookup"] += 1
            continue
        unreadable = verdict is not None and verdict["targets_hidden_fact"] is None
        if unreadable and tier == "ideal" and not check.looked_up_hidden:
            result.problems["judge verdict unreadable"] += 1
            continue
        turns = turns_by_dir[run_dir].get(record["idx"], {})
        made = run_examples(record, turns, Path(run_dir), patience)
        if made.problem:
            result.problems[made.problem] += 1
            continue
        result.skipped_turns += made.skipped_turns
        result.guidance_runs += made.guidance_removed
        judged = (
            None
            if verdict is None
            else {k: verdict[k] for k in ("targets_hidden_fact", "evidence", "reason")}
        )
        for example in made.examples:
            example["tier"] = tier
            example["judge"] = judged
        result.examples.extend(made.examples)
        result.kept.append((record, check, patience, run_dir))
    return result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSON Lines, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_paths(out: Path) -> tuple[Path, Path]:
    """Return the training and validation file paths that sit beside the output file."""
    return out.with_name(f"{out.stem}.train.jsonl"), out.with_name(f"{out.stem}.val.jsonl")


def write_outputs(result: Build, out: Path) -> tuple[set[str], set[str]]:
    """Write all examples and the split by task, and return the training and validation task ids."""
    tasks = {e["task_id"] for e in result.examples}
    validation = split_tasks(tasks)
    train_path, val_path = split_paths(out)
    write_jsonl(out, result.examples)
    write_jsonl(train_path, [e for e in result.examples if e["task_id"] not in validation])
    write_jsonl(val_path, [e for e in result.examples if e["task_id"] in validation])
    return tasks - validation, validation


def describe(values: list[float]) -> str:
    """Return the mean, median, 90th percentile and maximum of a list as one table cell."""
    if not values:
        return "none"
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    return (
        f"mean {statistics.mean(ordered):,.0f}, median {statistics.median(ordered):,.0f}, "
        f"p90 {p90:,.0f}, max {ordered[-1]:,.0f}"
    )


def action_name(action: str) -> str:
    """Return the name of an action call, such as ask or execute."""
    return action.strip().split("(", 1)[0]


def tier_table(checks: list[tuple[str, int, RunCheck]]) -> list[str]:
    """Return the report's table of tier counts per patience and kind of task."""
    lines = [
        "| Patience | Kind | Finished | Passed | Passed, escaped quotes | Plain | Ideal by rule |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    kinds = {True: "hidden fact", False: "control", None: "both"}
    for patience in [*sorted({p for _, p, _ in checks}), "all"]:
        for hidden, kind in kinds.items():
            rows = [
                c for _, p, c in checks if patience in ("all", p) and hidden in (None, c.hidden)
            ]
            if not rows:
                continue
            passed = sum(c.passed for c in rows)
            escaped = sum(c.passed and c.escaped for c in rows)
            plain = sum("plain" in c.tiers for c in rows)
            ideal = sum("ideal" in c.tiers for c in rows)
            lines.append(
                f"| {patience} | {kind} | {len(rows)} | {passed} | {escaped} | {plain} | {ideal} |"
            )
    return lines


def habit_counts(checks: list[tuple[str, int, RunCheck]]) -> str:
    """Return a sentence on how plain runs asked or looked up, which separates plain from ideal."""
    plain = [c for _, _, c in checks if "plain" in c.tiers]
    hidden = [c for c in plain if c.hidden]
    controls = [c for c in plain if not c.hidden]
    asked = sum(c.asked_before_submit for c in hidden)
    looked = sum(c.looked_up_hidden for c in hidden)
    neither = sum(not (c.asked_before_submit or c.looked_up_hidden) for c in hidden)
    control_asked = sum(c.asked_any for c in controls)
    return (
        f"Of {len(hidden)} plain runs on tasks hiding a fact, {asked} asked before the first "
        f"submission, {looked} looked a hidden term up by name, and {neither} did neither. Of "
        f"{len(controls)} plain control runs, {control_asked} asked a question."
    )


def judge_section(result: Build) -> list[str]:
    """Return the report's lines on the judge's verdicts and their agreement with the rule."""
    judged = [
        (c, result.verdicts[(run_dir, c.task_id)])
        for run_dir, _, c in result.checks
        if (run_dir, c.task_id) in result.verdicts and c.hidden and result.tier in c.tiers
    ]
    called = [(c, v) for c, v in judged if v is not NO_ACTIONS]
    confirmed = sum(v["targets_hidden_fact"] is True for _, v in called)
    rejected = sum(v["targets_hidden_fact"] is False for _, v in called)
    lines = [
        f"{JUDGE_MODEL} at effort none and temperature 0 judged {len(called)} runs on tasks hiding "
        f"a fact that made a question or lookup before the first submission "
        f"({result.judge_calls} new calls in this build, the rest from the cache). It found a "
        f"question or lookup targeting a hidden fact in {confirmed}, found none in {rejected}, and "
        f"gave no readable verdict in {len(called) - confirmed - rejected}.",
        "",
        "| Evidence by rule | Judged | Judge confirms |",
        "| --- | --- | --- |",
    ]
    groups = (
        ("asked, no lookup by name", lambda c: c.asked_before_submit and not c.looked_up_hidden),
        ("lookup by name, no question", lambda c: c.looked_up_hidden and not c.asked_before_submit),
        ("both", lambda c: c.asked_before_submit and c.looked_up_hidden),
        ("neither", lambda c: not (c.asked_before_submit or c.looked_up_hidden)),
    )
    for label, test in groups:
        group = [v for c, v in called if test(c)]
        if group:
            yes = sum(v["targets_hidden_fact"] is True for v in group)
            lines.append(f"| {label} | {len(group)} | {yes} |")
    lines += [
        "",
        "A run that looked a hidden term up by name stays in the ideal set whatever the verdict, "
        "and a run the judge rejects without such a lookup is dropped from it.",
    ]
    return lines


def example_section(result: Build, tokenizer: Any, tokenizer_path: str | None) -> list[str]:
    """Return the report's lines on the examples, their turns and their token counts."""
    examples = result.examples
    lines = [
        f"{len(result.kept)} runs kept, giving {len(examples)} examples, one per agent turn. "
        f"{result.skipped_turns} turns without a finished action were left out, and a teacher "
        f"guidance block was found and removed in {result.guidance_runs} runs. Every kept prompt "
        "equals the runner's own rebuild from the record's history, so it is the prompt the "
        "student sees at that turn."
    ]
    if result.problems:
        dropped = "; ".join(f"{why}: {n}" for why, n in result.problems.most_common())
        lines.append(f"Selected runs dropped while building: {dropped}.")
    lines.append("")
    for patience in sorted({e["patience"] for e in examples}):
        group = [e for e in examples if e["patience"] == patience]
        runs = len({(e["run_dir"], e["task_id"]) for e in group})
        hidden = sum(e["hidden"] for e in group)
        lines.append(
            f"- patience {patience}: {runs} runs, {len(group)} examples, {hidden} of them from "
            "tasks hiding a fact"
        )
    per_run = Counter((e["run_dir"], e["task_id"]) for e in examples)
    teacher_prompts = [e["teacher_prompt_tokens"] or 0 for e in examples]
    teacher_replies = [e["teacher_reply_tokens"] or 0 for e in examples]
    lines += [
        f"- turns per kept run: {describe(list(per_run.values()))}",
        "- prompt tokens per example as the teacher's server counted them, with Qwen3.8's "
        f"tokenizer and chat template: {describe(teacher_prompts)}",
        f"- reply tokens per example, teacher's count: {describe(teacher_replies)}",
    ]
    if tokenizer is None:
        lines.append(
            "- No Qwen3.5 tokenizer was loaded, so the counts are the teacher's, an estimate of "
            "the student's from a related tokenizer."
        )
        return lines
    prompts = [len(tokenizer.encode(e["messages"][0]["content"]).ids) for e in examples]
    replies = [len(tokenizer.encode(e["messages"][1]["content"]).ids) for e in examples]
    lines += [
        f"- Qwen3.5 tokenizer from {tokenizer_path}, message text without chat-template tokens: "
        f"prompt {describe(prompts)}",
        f"- the same on replies: {describe(replies)}, {sum(replies):,} reply tokens in all",
    ]
    return lines


def sample_section(result: Build) -> list[str]:
    """Return short summaries of five kept runs drawn with the split seed, without their SQL."""
    lines = []
    sample = random.Random(SPLIT_SEED).sample(result.kept, min(5, len(result.kept)))
    for record, check, patience, run_dir in sample:
        task = record["original_data"]
        history = record["interaction_history"]
        if check.hidden:
            kind = "hides " + ", ".join(f'"{t}"' for t in hidden_terms(task))
        else:
            kind = "control"
        steps = " > ".join(action_name(t["action"]) for t in history)
        lines.append(
            f"- {check.task_id} ({task['selected_database']}, patience {patience}, {kind}): "
            f"{len(history)} turns, {steps}."
        )
        for action in targeting_actions(record):
            lines.append(f"  - turn {action['turn']}: {action['action'][:200]}")
        verdict = result.verdicts.get((run_dir, check.task_id)) if check.hidden else None
        if verdict:
            lines.append(f"  - judge: {verdict['targets_hidden_fact']}, {verdict['reason']}")
    return lines


def report(
    result: Build,
    train: set[str],
    validation: set[str],
    tokenizer: Any = None,
    tokenizer_path: str | None = None,
) -> str:
    """Return the build report as Markdown."""
    train_examples = sum(e["task_id"] in train for e in result.examples)
    lines = [
        f"# SFT data build, {result.tier} tier",
        "",
        "Run folders: " + ", ".join(result.run_dirs) + ".",
        f"{len(result.checks)} finished tasks were read, {result.unfinished} unfinished tasks and "
        f"{result.broken_lines} unreadable lines were skipped.",
        "",
        "## Tiers",
        "",
        "A plain run passed, quoted plainly in every submit(), and ended on neither format errors "
        "nor an infrastructure failure. An ideal run is a plain run with the asking habit: on a "
        "task hiding a fact it asked a question or looked a hidden term up by name before its "
        "first submission, and on a control task it asked nothing.",
        "",
        *tier_table(result.checks),
        "",
        habit_counts(result.checks),
    ]
    if result.verdicts:
        lines += ["", "## Judge", "", *judge_section(result)]
    lines += ["", "## Examples", "", *example_section(result, tokenizer, tokenizer_path)]
    lines += [
        "",
        "## Split",
        "",
        f"Seed {SPLIT_SEED} sends {VALIDATION_SHARE:.0%} of tasks to validation with all their "
        f"turns: {len(train)} training tasks with {train_examples} examples and "
        f"{len(validation)} validation tasks with {len(result.examples) - train_examples}.",
        "",
        "## Sample kept runs",
        "",
        *sample_section(result),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, build the data, and write the examples, split and report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("build", help="Select runs and write SFT examples")
    command.add_argument("run_dirs", nargs="+", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--tier", choices=TIERS, default="ideal")
    command.add_argument("--judge", action="store_true")
    command.add_argument(
        "--judge-cache", type=Path, help="Default: judge_cache.jsonl beside the output file"
    )
    command.add_argument("--report", type=Path)
    command.add_argument(
        "--tokenizer", help="Folder or tokenizer.json of a Qwen3.5 tokenizer, read offline"
    )
    args = parser.parse_args(argv)

    judge = (
        Judge(args.judge_cache or args.out.with_name("judge_cache.jsonl")) if args.judge else None
    )
    result = build(args.run_dirs, args.tier, judge)
    train, validation = write_outputs(result, args.out)
    tokenizer = load_tokenizer(args.tokenizer)
    if args.tokenizer and tokenizer is None:
        print("The tokenizers library is not installed, so teacher token counts are reported.")
    text = report(result, train, validation, tokenizer, args.tokenizer)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    ideal = sum("ideal" in c.tiers for _, _, c in result.checks)
    print(
        f"{len(result.checks)} finished runs, {ideal} ideal by rule, {len(result.kept)} kept, "
        f"{len(result.examples)} examples, {result.judge_calls} judge calls; wrote {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
