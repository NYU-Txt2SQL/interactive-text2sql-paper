"""Compare two simulator models on the same agent questions against a person's blind labels.

The plan runs the simulator on Luna only if it holds up against GPT-4o. Agreement between two
models does not show that either is right, so a person labels every disagreement and a sample
of agreed cases without seeing which model chose what, and both models are scored against those
labels. Everything written here embeds the answer key, so it stays under outputs/.

Usage, from the repo root:
    uv run python -m interactive_text2sql.simulator_check sample RUN_DIR [RUN_DIR ...]
    uv run --env-file .env python -m interactive_text2sql.simulator_check judge
    uv run python -m interactive_text2sql.simulator_check review
    uv run python -m interactive_text2sql.simulator_check serve
    uv run python -m interactive_text2sql.simulator_check report
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORK_DIR = Path("outputs/h3_simulator_check")
QUESTIONS = WORK_DIR / "questions.jsonl"
JUDGMENTS = WORK_DIR / "judgments.jsonl"
REVIEW = WORK_DIR / "review.json"
LABELS = WORK_DIR / "labels.json"
PAGE = Path(__file__).with_name("simulator_check_page.html")

SAMPLE_SIZE = 50
AGREED_SAMPLE = 10
SEED = 20261107
# GPT-4o must beat Luna by this many labeled questions before the simulator changes
SWITCH_MARGIN = 5
PRIMARY = "gpt-6-luna"
REFERENCE = "gpt-4o-2024-11-20"
MODELS = (PRIMARY, REFERENCE)
MAX_OUTPUT_TOKENS = 2000
PORT = 8770
CANNOT_TELL = "cannot_tell"
FORMATTING_TYPES = {"decimal", "sort", "null", "join", "distinct"}

AMBIGUITY_START = "<|The Start of All Labeled Ambiguity Points (Not visible to the AI)|>"
SEGMENTS_START = "<|The Start of Ground-truth SQL Segments (Not visible to the AI)|>"
QUESTION_START = "<|The Start of Question from AI Collaborator|>"
ACTION = re.compile(r"^(labeled|unlabeled|unanswerable)\((.*)\)$", re.DOTALL)


def read_jsonl(path: Path) -> list[dict]:
    """Return the records of a JSON Lines file."""
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write records to a JSON Lines file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def section(prompt: str, start: str) -> str:
    """Return the text of one marked section of an encoder prompt."""
    return prompt.split(start, 1)[1].split("<|The End", 1)[0].strip()


def ambiguities(prompt: str) -> dict:
    """Return the labeled ambiguity points an encoder prompt shows the simulator."""
    block = section(prompt, AMBIGUITY_START).removeprefix("```json").removesuffix("```")
    return json.loads(block)


def labeled_terms(points: dict) -> list[dict]:
    """Return each labeled ambiguity's term and SQL snippet, once per term."""
    query = points.get("user_query_ambiguity", {})
    entries = [
        *query.get("critical_ambiguity", []),
        *query.get("non_critical_ambiguity", []),
        *points.get("knowledge_ambiguity", []),
    ]
    terms = {entry["term"]: entry.get("sql_snippet", "") for entry in entries if entry.get("term")}
    return [{"term": term, "sql_snippet": snippet} for term, snippet in terms.items()]


def collect_questions(run_dirs: list[Path]) -> list[dict]:
    """Return the distinct first-phase agent questions the runs sent to the simulator."""
    seen = set()
    questions = []
    for run_dir in run_dirs:
        results = read_jsonl(run_dir / "results.jsonl")
        tasks = {str(row["idx"]): row["original_data"] for row in results}
        for path in sorted(run_dir.glob("results.jsonl.user_encoder_raw_turn_*.jsonl")):
            for record in read_jsonl(path):
                prompt = record["prompt"]
                task = tasks[str(record["id"])]
                question = section(prompt, QUESTION_START)
                key = (task["instance_id"], " ".join(question.casefold().split()))
                # The second phase shows the simulator no ambiguity points, so it tests nothing
                if key in seen or not ambiguities(prompt):
                    continue
                seen.add(key)
                questions.append(
                    {
                        "instance_id": task["instance_id"],
                        "database": task["selected_database"],
                        "user_query": task.get("amb_user_query", ""),
                        "question": question,
                        "prompt": prompt,
                    }
                )
    return questions


def spread_sample(questions: list[dict], size: int, seed: int = SEED) -> list[dict]:
    """Return a fixed sample that takes databases in turn and each task's questions in turn."""
    shuffled = questions[:]
    random.Random(seed).shuffle(shuffled)
    asked = Counter()
    by_database = defaultdict(list)
    for question in shuffled:
        task = question["instance_id"]
        by_database[question["database"]].append((asked[task], question))
        asked[task] += 1
    queues = [
        [question for _, question in sorted(by_database[name], key=lambda pair: pair[0])]
        for name in sorted(by_database)
    ]
    sample = []
    while len(sample) < size and any(queues):
        for queue in queues:
            if queue and len(sample) < size:
                sample.append(queue.pop(0))
    return [{"id": index, **question} for index, question in enumerate(sample)]


def parse_action(response: str) -> dict:
    """Return the action and term a simulator response chose, or the action invalid."""
    text = response.split("</s>", 1)[0]
    text = text.rsplit("<s>", 1)[-1].strip().strip("*`").strip()
    match = ACTION.match(text)
    if not match:
        return {"action": "invalid", "term": ""}
    action, argument = match.groups()
    term = argument.strip().strip("\"'") if action == "labeled" else ""
    return {"action": action, "term": term}


def normalize(text: str) -> str:
    """Return text in lower case with runs of whitespace collapsed."""
    return " ".join(text.casefold().split())


def term_groups(points: dict) -> dict[str, str]:
    """Return a map from each labeled term to a key shared by terms that name the same thing.

    Tasks often list one ambiguity twice, such as "profit ratio" and "Profit Factor" with the
    same SQL, and either term gives the agent the same reply. Formatting ambiguities such as
    rounding reuse a metric's snippet while asking something different, so they keep their own.
    """
    query = points.get("user_query_ambiguity", {})
    entries = [
        *query.get("critical_ambiguity", []),
        *query.get("non_critical_ambiguity", []),
        *points.get("knowledge_ambiguity", []),
    ]
    groups = {}
    for entry in entries:
        term = normalize(entry.get("term", ""))
        snippet = normalize(entry.get("sql_snippet", ""))
        formatting = entry.get("type", "").split("_")[0] in FORMATTING_TYPES
        groups.setdefault(term, term if formatting or not snippet else "sql:" + snippet)
    return groups


def decision(choice: dict, groups: dict[str, str] | None = None) -> str:
    """Return the comparable form of a choice, where only a labeled action carries a term."""
    if choice["action"] == "labeled":
        term = normalize(choice["term"])
        return "labeled:" + (groups or {}).get(term, term)
    return choice["action"]


def record_decision(record: dict, model: str) -> str:
    """Return one model's comparable decision on a question, merging terms for the same thing."""
    return decision(record["judgments"][model], term_groups(ambiguities(record["prompt"])))


def request_settings(model: str) -> dict:
    """Return the fixed request settings for a model, the same for every question."""
    if model.startswith(("gpt-5", "gpt-6")):
        return {
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0,
            "extra_body": {"reasoning_effort": "none"},
        }
    return {"max_tokens": MAX_OUTPUT_TOKENS, "temperature": 0}


def judge_one(client: Any, model: str, prompt: str) -> dict:
    """Return one model's parsed choice, raw response, served model and token counts."""
    completion = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], **request_settings(model)
    )
    response = completion.choices[0].message.content or ""
    return {
        **parse_action(response),
        "response": response,
        "served_model": completion.model,
        "input_tokens": completion.usage.prompt_tokens,
        "output_tokens": completion.usage.completion_tokens,
    }


def judge_all(questions: list[dict], client: Any, threads: int = 8) -> list[dict]:
    """Return every question with the choices of both models."""

    def judge(question: dict) -> dict:
        models = {model: judge_one(client, model, question["prompt"]) for model in MODELS}
        return {**question, "judgments": models}

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(judge, questions))


def agrees(record: dict) -> bool:
    """Return whether both models made the same decision on a question."""
    first, second = (record_decision(record, model) for model in MODELS)
    return first == second


def review_items(records: list[dict], agreed_sample: int = AGREED_SAMPLE) -> list[dict]:
    """Return every disagreement plus a random sample of agreed cases in a shuffled order.

    Items carry no model output and no sign of how they were chosen, so labels stay blind.
    """
    rng = random.Random(SEED)
    agreed = [record for record in records if agrees(record)]
    chosen = [record for record in records if not agrees(record)]
    chosen += rng.sample(agreed, min(agreed_sample, len(agreed)))
    rng.shuffle(chosen)
    return [
        {
            "id": record["id"],
            "instance_id": record["instance_id"],
            "user_query": record["user_query"],
            "question": record["question"],
            "terms": labeled_terms(ambiguities(record["prompt"])),
            "segments": section(record["prompt"], SEGMENTS_START),
        }
        for record in chosen
    ]


def cohen_kappa(first: list[str], second: list[str]) -> float:
    """Return Cohen's kappa for two equally long lists of categories."""
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    first_counts, second_counts = Counter(first), Counter(second)
    expected = sum(first_counts[c] * second_counts[c] for c in first_counts) / total**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def accepted(label: dict) -> list[dict]:
    """Return the answers a person accepted, reading labels saved before several were allowed."""
    return label.get("answers") or [{"action": label["action"], "term": label.get("term", "")}]


def summarize(records: list[dict], labels: dict[str, dict]) -> dict:
    """Return agreement between the models, each model's score and the switch decision.

    A model is right when its decision is among the answers the person accepted, because a
    question that asks two things can fairly be filed under either.
    """
    actions = {m: [r["judgments"][m]["action"] for r in records] for m in MODELS}
    decisions = {m: [record_decision(r, m) for r in records] for m in MODELS}
    scored = {}
    for r in records:
        answers = accepted(labels[str(r["id"])]) if str(r["id"]) in labels else []
        if answers and all(a["action"] != CANNOT_TELL for a in answers):
            groups = term_groups(ambiguities(r["prompt"]))
            scored[r["id"]] = {decision(a, groups) for a in answers}
    correct = {
        m: sum(record_decision(r, m) in scored[r["id"]] for r in records if r["id"] in scored)
        for m in MODELS
    }
    return {
        "questions": len(records),
        "action_agreement": sum(a == b for a, b in zip(*actions.values(), strict=True))
        / len(records),
        "decision_agreement": sum(a == b for a, b in zip(*decisions.values(), strict=True))
        / len(records),
        "action_kappa": cohen_kappa(*actions.values()),
        "decision_kappa": cohen_kappa(*decisions.values()),
        "invalid": {m: actions[m].count("invalid") for m in MODELS},
        "labeled": len(scored),
        "cannot_tell": len(labels) - len(scored),
        "correct": correct,
        "switch": correct[REFERENCE] - correct[PRIMARY] >= SWITCH_MARGIN,
    }


def load_labels() -> dict[str, dict]:
    """Return the labels saved so far."""
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}


class ReviewHandler(BaseHTTPRequestHandler):
    """Serve the labeling page and save each label as it is chosen."""

    def send(self, body: bytes, content_type: str) -> None:
        """Send a successful response."""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Return the page, or the review items with the labels saved so far."""
        if self.path == "/data":
            items = json.loads(REVIEW.read_text(encoding="utf-8"))
            body = json.dumps({"items": items, "labels": load_labels()})
            self.send(body.encode(), "application/json")
        else:
            self.send(PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        """Save one item's accepted answers through a temporary file so a crash loses nothing."""
        length = int(self.headers.get("Content-Length", 0))
        label = json.loads(self.rfile.read(length))
        labels = load_labels()
        answers = [{"action": a["action"], "term": a.get("term", "")} for a in label["answers"]]
        if answers:
            labels[str(label["id"])] = {"answers": answers}
        else:
            labels.pop(str(label["id"]), None)
        temporary = LABELS.with_suffix(".tmp")
        temporary.write_text(json.dumps(labels, indent=1), encoding="utf-8")
        temporary.replace(LABELS)
        self.send(b"{}", "application/json")

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the terminal quiet."""


def main(argv: list[str]) -> int:
    """Run one step of the check and return the exit code."""
    step = argv[0] if argv else ""
    if step == "sample" and len(argv) >= 2:
        questions = collect_questions([Path(run) for run in argv[1:]])
        sample = spread_sample(questions, SAMPLE_SIZE)
        write_jsonl(QUESTIONS, sample)
        print(
            f"{len(sample)} of {len(questions)} questions:", Counter(q["database"] for q in sample)
        )
    elif step == "judge":
        from openai import OpenAI

        write_jsonl(JUDGMENTS, judge_all(read_jsonl(QUESTIONS), OpenAI()))
        print(f"Wrote {JUDGMENTS}")
    elif step == "review":
        items = review_items(read_jsonl(JUDGMENTS))
        REVIEW.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        print(f"{len(items)} items to label")
    elif step == "serve":
        print(f"Open http://127.0.0.1:{PORT}/ (VS Code forwards this port to the Mac)")
        ThreadingHTTPServer(("127.0.0.1", PORT), ReviewHandler).serve_forever()
    elif step == "report":
        print(json.dumps(summarize(read_jsonl(JUDGMENTS), load_labels()), indent=2))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
