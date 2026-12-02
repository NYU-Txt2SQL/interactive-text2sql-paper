"""Answer the agent's questions from a template instead of a language model.

The official simulator asks a language model to file each question under one labeled ambiguity and
then write a reply. Training asks far more questions than an API budget allows, so this simulator
matches the question's words against each ambiguity's term and returns the held fact of the best
match, with no model call. It reveals at most one fact per question, refuses requests for the SQL
itself, and answers anything else with the official simulator's out-of-scope reply. Its labels are
checked against the official simulator's on the simulator-check questions, and optionally on more
runs, by the `check` command, which needs no API key.

Usage, from the repo root:
    uv run python -m interactive_text2sql.template_simulator check
    uv run python -m interactive_text2sql.template_simulator check --h3-dir DIR \\
        --runs RUN_DIR [RUN_DIR ...] --out DIR
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from interactive_text2sql.simulator_check import (
    CANNOT_TELL,
    MODELS,
    PRIMARY,
    QUESTION_START,
    accepted,
    ambiguities,
    cohen_kappa,
    decision,
    parse_action,
    read_jsonl,
    record_decision,
    section,
    term_groups,
    write_jsonl,
)

# Saved as the run's simulator prompt version, so results from different templates are never mixed
VERSION = "template-v1"
# A term matches when the question uses at least this share of its content words
MATCH_THRESHOLD = 0.5
# The official simulator's fixed reply for a question no labeled term covers
OUT_OF_SCOPE = "Sorry, this question is out of scope, so I can not answer your question."
REFUSAL = (
    "Sorry, I can't give you the query itself. Please ask about one specific term in my request."
)
SQL_REQUEST = re.compile(
    r"\b(?:full|complete|entire|whole|final|exact|correct|reference|ground[- ]truth)\s+"
    r"(?:sql|query)\b"
    r"|\b(?:give|show|send|write|provide|share|tell)\s+(?:me\s+)?(?:the|your)\s+(?:sql|query)\b"
    r"|\bwhat\s+(?:is|'s)\s+the\s+(?:sql|query)\b",
    re.IGNORECASE,
)
WORD = re.compile(r"[a-z0-9]+")
ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
STOPWORDS = frozenset(
    "a an the of for in on to by and or is are be do does you your i me my we our should which "
    "what how it its this that these those with as at from mean means meant use used want would "
    "like please any there can could will about into than then if per each".split()
)
DEFAULT_H3_DIR = Path("outputs/h3_simulator_check")
DEFAULT_OUT_DIR = Path("outputs/h2_template_check")


def stem(word: str) -> str:
    """Return a word without a plural ending, so "results" matches "result"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    """Return the stemmed lower-case words of a text in order."""
    return [stem(word) for word in WORD.findall(text.lower())]


def entries(task: dict) -> list[dict]:
    """Return a task's labeled ambiguities, critical ones first, once per term."""
    query = task.get("user_query_ambiguity") or {}
    seen, result = set(), []
    for entry in (
        *query.get("critical_ambiguity", []),
        *query.get("non_critical_ambiguity", []),
        *task.get("knowledge_ambiguity", []),
    ):
        term = (entry.get("term") or "").strip()
        if term and term.casefold() not in seen:
            seen.add(term.casefold())
            result.append(entry)
    return result


def match_score(question: str, term: str) -> tuple[float, int]:
    """Return how much of a term the question uses and where the match starts.

    The score is the share of the term's content words found in the question, raised above 1 when
    the question holds the whole term as a phrase or names its acronym, so an exact mention beats
    a partial one. The position is the index of the first matched word, or a large number.
    """
    asked = words(question)
    sequence = words(term)
    content = [word for word in sequence if word not in STOPWORDS] or sequence
    if not content:
        return 0.0, len(asked)
    positions = [asked.index(word) for word in content if word in asked]
    score = len(positions) / len(content)
    width = len(sequence)
    phrase = any(asked[i : i + width] == sequence for i in range(len(asked) - width + 1))
    acronyms = {stem(a.lower()) for a in ACRONYM.findall(term)}
    if phrase or acronyms & set(asked):
        score += 0.5
        positions += [asked.index(a) for a in acronyms if a in asked]
    return score, min(positions, default=len(asked))


def classify(question: str, task: dict) -> dict:
    """Return the official simulator's kind of choice for a question: labeled or unanswerable.

    A request for the SQL itself is unanswerable. Otherwise the term the question covers best is
    labeled, preferring the earlier mention and then the earlier entry when scores tie, and a
    question that covers no term well enough is unanswerable.
    """
    if SQL_REQUEST.search(question):
        return {"action": "unanswerable", "term": "", "refused": True}
    best = None
    for order, entry in enumerate(entries(task)):
        score, position = match_score(question, entry["term"])
        key = (score, -position, -order)
        if score >= MATCH_THRESHOLD and (best is None or key > best[0]):
            best = (key, entry["term"])
    if best is None:
        return {"action": "unanswerable", "term": "", "refused": False}
    return {"action": "labeled", "term": best[1], "refused": False}


def held_fact(entry: dict, knowledge: dict | None = None) -> str:
    """Return the text a user would give for one ambiguity.

    BIRD tasks carry the hint itself as `fact`. A mini-interact entry whose knowledge was removed
    gets that knowledge's definition when the knowledge base is given, and otherwise its SQL
    snippet, the same material the official simulator writes its reply from.
    """
    if entry.get("fact"):
        return entry["fact"]
    item = (knowledge or {}).get(entry.get("deleted_knowledge"))
    if item:
        return f"{item.get('knowledge', entry['term'])}: {item.get('definition', '')}".strip()
    return f"it corresponds to {entry.get('sql_snippet', '')}".strip()


def reply(choice: dict, task: dict, knowledge: dict | None = None) -> str:
    """Return the template reply for a choice made by classify()."""
    if choice["action"] != "labeled":
        return REFUSAL if choice.get("refused") else OUT_OF_SCOPE
    entry = next(e for e in entries(task) if e["term"] == choice["term"])
    fact = held_fact(entry, knowledge).rstrip()
    sentence = fact[:1].upper() + fact[1:] + ("" if fact.endswith(".") else ".")
    # A BIRD hint with no "X refers to Y" form is its own term, and naming it would say it twice
    if entry["term"].strip() == fact:
        return sentence
    return f'About "{entry["term"]}": {sentence}'


def respond(question: str, task: dict, knowledge: dict | None = None) -> dict:
    """Return the choice and the reply for one question, for the runner to log."""
    choice = classify(question, task)
    return {**choice, "reply": reply(choice, task, knowledge)}


def answer(question: str, task: dict, knowledge: dict | None = None) -> str:
    """Return the reply to one question, the callable form an RL episode takes as its simulator."""
    return respond(question, task, knowledge)["reply"]


def knowledge_by_id(kb: dict | list) -> dict:
    """Return knowledge entries keyed by id, from the runner's cache or a list of entries."""
    items = kb.values() if isinstance(kb, dict) else kb
    return {item["id"]: item for item in items if isinstance(item, dict) and "id" in item}


def template_decision(question: str, points: dict) -> str:
    """Return the template's comparable decision on a question, merging terms for one thing."""
    return decision(classify(question, points), term_groups(points))


def compare(records: list[dict]) -> dict:
    """Return how often the template's decisions match the official simulator's on the records.

    Each record holds the question, the ambiguity points the simulator saw and the official
    decision under `official`.
    """
    template = [r["template"] for r in records]
    official = [r["official"] for r in records]
    action = [d.split(":", 1)[0] for d in template]
    official_action = [d.split(":", 1)[0] for d in official]
    total = len(records)
    return {
        "questions": total,
        "decision_agreement": sum(a == b for a, b in zip(template, official, strict=True)) / total,
        "decision_kappa": cohen_kappa(template, official),
        "action_agreement": sum(a == b for a, b in zip(action, official_action, strict=True))
        / total,
        "official_actions": dict(Counter(official_action)),
        "template_actions": dict(Counter(action)),
    }


def h3_records(h3_dir: Path) -> tuple[list[dict], dict]:
    """Return the simulator-check questions with both simulators' decisions and the hand labels."""
    judgments = h3_dir / "judgments.jsonl"
    labels_path = h3_dir / "labels.json"
    for path in (judgments, labels_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Put the simulator-check labels in {DEFAULT_H3_DIR} "
                "or pass --h3-dir."
            )
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    records = []
    for row in read_jsonl(judgments):
        points = ambiguities(row["prompt"])
        records.append(
            {
                "id": row["id"],
                "instance_id": row["instance_id"],
                "question": row["question"],
                "template": template_decision(row["question"], points),
                "official": record_decision(row, PRIMARY),
                "others": {m: record_decision(row, m) for m in MODELS if m != PRIMARY},
                "groups": term_groups(points),
            }
        )
    return records, labels


def score_labels(records: list[dict], labels: dict) -> dict:
    """Return how many of the person's labels the template, Luna and GPT-4o each match."""
    correct = Counter()
    labeled = 0
    for r in records:
        answers = accepted(labels[str(r["id"])]) if str(r["id"]) in labels else []
        if not answers or any(a["action"] == CANNOT_TELL for a in answers):
            continue
        labeled += 1
        right = {decision(a, r["groups"]) for a in answers}
        correct["template"] += r["template"] in right
        correct[PRIMARY] += r["official"] in right
        for model, chosen in r["others"].items():
            correct[model] += chosen in right
    return {"labeled": labeled, "correct": dict(correct)}


def run_records(run_dirs: list[Path]) -> list[dict]:
    """Return each distinct first-phase question in the runs with both simulators' decisions."""
    seen, records = set(), []
    for run_dir in run_dirs:
        results = run_dir / "results.jsonl"
        if not results.is_file():
            raise FileNotFoundError(f"Missing {results}; pass a run folder made by the runner.")
        tasks = {str(row["idx"]): row["original_data"] for row in read_jsonl(results)}
        for path in sorted(run_dir.glob("results.jsonl.user_encoder_raw_turn_*.jsonl")):
            for row in read_jsonl(path):
                points = ambiguities(row["prompt"])
                question = section(row["prompt"], QUESTION_START)
                task = tasks[str(row["id"])]
                key = (task["instance_id"], " ".join(question.casefold().split()))
                # The second phase shows the simulator no ambiguity points, so it tests nothing
                if key in seen or not points:
                    continue
                seen.add(key)
                official = parse_action(row.get("response", ""))
                records.append(
                    {
                        "run": run_dir.name,
                        "instance_id": task["instance_id"],
                        "question": question,
                        "template": template_decision(question, points),
                        "official": decision(official, term_groups(points)),
                    }
                )
    return [r for r in records if not r["official"].startswith("invalid")]


def check(h3_dir: Path, run_dirs: list[Path], out_dir: Path) -> dict:
    """Compare the template with the official simulator, write the decisions, return the report."""
    h3, labels = h3_records(h3_dir)
    report = {"version": VERSION, "h3": {**compare(h3), **score_labels(h3, labels)}}
    rows = [{**r, "set": "h3"} for r in h3]
    if run_dirs:
        runs = run_records(run_dirs)
        report["runs"] = {**compare(runs), "folders": [str(d) for d in run_dirs]}
        rows += [{**r, "set": "runs"} for r in runs]
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row.pop("groups", None)
    write_jsonl(out_dir / "decisions.jsonl", rows)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Run the agreement check and print its report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("check", help="Compare the template with the official simulator")
    run.add_argument("--h3-dir", type=Path, default=DEFAULT_H3_DIR, help="Simulator check folder")
    run.add_argument("--runs", type=Path, nargs="*", default=[], help="Run folders to add")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Where to write results")
    args = parser.parse_args(argv)
    try:
        report = check(args.h3_dir, args.runs, args.out)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=1))
    print(f"Wrote {args.out / 'report.json'} and {args.out / 'decisions.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
