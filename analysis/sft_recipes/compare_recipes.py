"""Compare S2 and the two S3 recipes on the 100-task BIRD dev sample by question class, ambiguity label, asking and failure cause.

The runs are three systems at patience 0, 6 and 14, read from a results folder given by --root
with one subfolder per run as RUNS lists them. Each run folder holds results.jsonl and the
simulator's raw label files. A run without label files falls back to each record's
last_encoder_action, which holds the label of the task's last question sent to the simulator,
and its earlier questions count as unknown.

The tables cover:
  passes       pass counts with exact McNemar tests between each pair of systems
  asking       tasks with a question before the first submission, on hidden-fact tasks and controls
  classes      the question classes from the simulator's labels
  labels       the ambiguity labeler's asked, looked up, guessed or missed for every hidden fact
  causes       the failure causes, with escaped quotes in place of the old runner's quote bug

The labeler's judge layer is off unless --judge is given, and then calls the simulator model through .env
once per pending hidden fact, caching each answer. Without it those facts stay pending.

The task annotations and simulator labels are read here after the runs, for analysis only.

Usage, from the repo root:
  uv run python analysis/sft_recipes/compare_recipes.py --root RESULTS
  uv run --env-file .env python analysis/sft_recipes/compare_recipes.py --root RESULTS --judge
"""

import argparse
import collections
import csv
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

from scipy.stats import fisher_exact

from interactive_text2sql.sft_data import escaped_submit
from interactive_text2sql.stats import mcnemar_exact

# The ambiguity labeler's matching and judge helpers, shared with it rather than copied
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ambiguity_labels"))
import label as a9  # noqa: E402

SAMPLE = Path("data/bird/dev/bird_dev_sample100.jsonl")
SAMPLE_SHA = "0eda05bd"
OUT = Path("outputs/j17_analysis")
SYSTEMS = ("S2", "S3-interaction", "S3-plus-sql")
LEVELS = (0, 6, 14)
RUNS = {
    ("S2", 0): "BIRD Dev Patience Sweep/s2/patience0",
    ("S2", 6): "A11 Rerun One Hint",
    ("S2", 14): "BIRD Dev Patience Sweep/s2/patience14",
    ("S3-interaction", 0): "BIRD Dev Patience Sweep/interaction/patience0",
    ("S3-interaction", 6): "S3 Dev Check/interaction",
    ("S3-interaction", 14): "BIRD Dev Patience Sweep/interaction/patience14",
    ("S3-plus-sql", 0): "BIRD Dev Patience Sweep/plus_sql/patience0",
    ("S3-plus-sql", 6): "S3 Dev Check/plus_sql",
    ("S3-plus-sql", 14): "BIRD Dev Patience Sweep/plus_sql/patience14",
}
# Recorded pass counts of each run on the 100-task sample, checked before any table is written
EXPECTED = {
    ("S2", 0): 52,
    ("S2", 6): 52,
    ("S2", 14): 59,
    ("S3-interaction", 0): 63,
    ("S3-interaction", 6): 74,
    ("S3-interaction", 14): 73,
    ("S3-plus-sql", 0): 64,
    ("S3-plus-sql", 6): 69,
    ("S3-plus-sql", 14): 74,
}
LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
LAST_LABEL = re.compile(r'^\s*(?:<s>)?\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
# Replies the runner gives in place of the simulator, so the question was never labeled
NOT_SENT = ("[SYSTEM NOTE: Budget depleted", "Error: ask() could not be read")
CLASSES = ("necessary", "redundant", "avoidable", "refused", "unannotated", "not sent", "unknown")
A9_LABELS = ("asked", "looked up", "guessed", "missed", "pending")
CAUSES = (
    "never submitted",
    "SQL error",
    "wrong result, escaped quotes in the final SQL",
    "wrong result, hidden fact never asked",
    "wrong result, hidden fact asked",
    "wrong result, no hidden fact",
)
# Luna's list prices in dollars per million tokens
PRICE_PER_MILLION = {"input": 0.10, "output": 0.50}
PAIRS = (("S3-interaction", "S2"), ("S3-plus-sql", "S2"), ("S3-interaction", "S3-plus-sql"))


def norm(text: str) -> str:
    return re.sub(r"\W+", "", (text or "").lower())


def is_ask(turn: dict) -> bool:
    return (turn.get("action") or "").strip().startswith("ask(")


def label_files(run: Path) -> dict | None:
    """Return the simulator's label for each question keyed by task index and turn, or None without label files."""
    paths = glob.glob(str(run / "*user_encoder_raw_turn_*.jsonl"))
    if not paths:
        return None
    out = {}
    for path in paths:
        turn = int(re.search(r"turn_(\d+)", path).group(1))
        for line in open(path):
            if line.strip():
                record = json.loads(line)
                match = LABEL.search(record.get("response") or "")
                out[(int(record["id"]), turn)] = (
                    (match.group(1).lower(), match.group(2).strip()) if match else ("none", "")
                )
    return out


def question_labels(record: dict, files: dict | None) -> list[tuple[int, str, str, str]]:
    """Return each question's turn, label kind, labeled term and the source of the label."""
    asks = [t for t in record["interaction_history"] if is_ask(t)]
    sent = [t for t in asks if not (t.get("observation") or "").startswith(NOT_SENT)]
    out = []
    for turn in asks:
        if (turn.get("observation") or "").startswith(NOT_SENT):
            out.append((turn["turn"], "not sent", "", "runner"))
        elif files is not None:
            kind, term = files.get((record["idx"], turn["turn"]), ("unknown", ""))
            out.append((turn["turn"], kind, term, "label file"))
        elif turn is sent[-1]:
            match = LAST_LABEL.search(record.get("last_encoder_action") or "")
            kind, term = (match.group(1).lower(), match.group(2).strip()) if match else ("none", "")
            out.append((turn["turn"], kind, term, "last_encoder_action"))
        else:
            out.append((turn["turn"], "unknown", "", "missing"))
    return out


def classify(questions: list[tuple], terms: set[str]) -> list[str]:
    """Return the question class for each question, in order."""
    seen, out = set(), []
    for _, kind, term, _ in questions:
        key = norm(term)
        if kind == "labeled" and key in terms:
            out.append("redundant" if key in seen else "necessary")
            seen.add(key)
        elif kind == "unlabeled":
            out.append("avoidable")
        elif kind == "unanswerable":
            out.append("refused")
        elif kind in ("not sent", "unknown"):
            out.append(kind)
        else:
            out.append("unannotated")
    return out


def asked_before_submit(history: list[dict]) -> bool:
    """Return whether a question came before the first submission, as the ask counters count it."""
    for turn in history:
        action = (turn.get("action") or "").strip()
        if action.startswith("submit("):
            return False
        if action.startswith("ask("):
            return True
    return False


def failure_cause(record: dict, asked: set[str]) -> str:
    """Return the failure cause for a failed task, judged from its last graded submission."""
    graded = None
    for turn in record["interaction_history"]:
        action, observation = (turn.get("action") or "").strip(), turn.get("observation") or ""
        if action.startswith("submit(") and (
            "Correct" in observation
            or "failed test case" in observation
            or "Error executing submitted SQL" in observation
        ):
            graded = (action, observation)
    if graded is None:
        return "never submitted"
    if "Error executing submitted SQL" in graded[1]:
        return "SQL error"
    if escaped_submit(graded[0]):
        return "wrong result, escaped quotes in the final SQL"
    hidden = [norm(k["term"]) for k in record["original_data"].get("knowledge_ambiguity") or []]
    if not hidden:
        return "wrong result, no hidden fact"
    if any(h not in asked for h in hidden):
        return "wrong result, hidden fact never asked"
    return "wrong result, hidden fact asked"


def judge_key(term: str, snippet: str, sql: str) -> str:
    return hashlib.sha256(json.dumps([term, snippet, sql]).encode()).hexdigest()[:16]


def ambiguity_rows(record: dict, asked: set[str], judgments: dict) -> list[dict]:
    """Return the ambiguity label for each annotated ambiguity of one task, as label.py decides it."""
    data, history = record["original_data"], record["interaction_history"]
    passed = bool(record.get("phase1_completed"))
    sql = a9.final_sql(history)
    submit_turn = max(
        (t["turn"] for t in history if (t.get("action") or "").strip().startswith("submit(")),
        default=10**6,
    )
    items = [
        ("critical", a) for a in data.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
    ]
    items += [("knowledge", a) for a in data.get("knowledge_ambiguity") or []]
    rows = []
    for index, (kind, item) in enumerate(items):
        term, snippet = item.get("term", ""), item.get("sql_snippet", "")
        key = judge_key(term, snippet, sql or "")
        if passed:
            right, layer, reason = True, "execution", ""
        elif sql is None:
            right, layer, reason = False, "none", ""
        elif a9.matches(snippet, sql):
            right, layer, reason = True, "match", ""
        elif key in judgments:
            right, reason = judgments[key]
            layer = "judge"
        else:
            right, layer, reason = None, "pending", ""
        if norm(term) in asked:
            label = "asked"
        elif right is None:
            label = "pending"
        elif right:
            label = "looked up" if a9.named_in_lookup(term, history, submit_turn) else "guessed"
        else:
            label = "missed"
        rows.append(
            {
                "task": data["instance_id"],
                "index": index,
                "kind": kind,
                "term": term,
                "label": label,
                "layer": layer,
                "right_meaning": right,
                "judge_key": key,
                "judge_reason": reason,
                "snippet": snippet,
                "final_sql": sql or "",
            }
        )
    return rows


def load_sample() -> list[str]:
    """Return the sample's task ids after checking the file's hash."""
    digest = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    if not digest.startswith(SAMPLE_SHA):
        raise SystemExit(f"{SAMPLE} has SHA-256 {digest[:8]}, expected {SAMPLE_SHA}")
    return [json.loads(line)["instance_id"] for line in open(SAMPLE)]


def load_run(path: Path, sample: set[str]) -> dict[str, dict]:
    """Return a run's records on the sample's tasks, keyed by task id."""
    records = {}
    for line in open(path / "results.jsonl"):
        if line.strip():
            record = json.loads(line)
            task = record["original_data"]["instance_id"]
            if task in sample:
                if task in records:
                    raise SystemExit(f"{path} holds {task} twice")
                records[task] = record
    if set(records) != sample:
        raise SystemExit(f"{path} covers {len(records)} of the {len(sample)} sample tasks")
    return records


def analyze_run(records: dict[str, dict], files: dict | None, judgments: dict):
    """Return one row per task, per question and per ambiguity for one run."""
    tasks, questions, ambiguities = [], [], []
    for task, record in records.items():
        data, history = record["original_data"], record["interaction_history"]
        hidden = bool(data.get("knowledge_ambiguity"))
        terms = {norm(a["term"]) for a in data.get("knowledge_ambiguity") or []}
        terms |= {
            norm(a["term"])
            for a in data.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
        }
        labels = question_labels(record, files)
        classes = classify(labels, terms)
        asked = {norm(term) for _, kind, term, _ in labels if kind == "labeled"}
        passed = bool(record.get("phase1_completed"))
        tasks.append(
            {
                "task": task,
                "hidden_fact": hidden,
                "passed": passed,
                "cost": record["ledger"]["cost"],
                "questions": len(labels),
                "asked_before_submit": asked_before_submit(history),
                "cause": "" if passed else failure_cause(record, asked),
            }
        )
        for (turn, kind, term, source), cls in zip(labels, classes, strict=True):
            questions.append(
                {
                    "task": task,
                    "turn": turn,
                    "class": cls,
                    "label": kind,
                    "term": term,
                    "source": source,
                    "hidden_fact": hidden,
                    "passed": passed,
                }
            )
        ambiguities += ambiguity_rows(record, asked, judgments)
    return tasks, questions, ambiguities


def pct(a: int, b: int) -> str:
    return f"{a} of {b} ({100 * a / b:.0f}%)" if b else "0 of 0"


def tables(results: dict) -> tuple[str, dict]:
    """Return the markdown tables and the summary numbers."""
    md, summary = [], {"runs": {}, "pairs": {}}
    md += [
        "## Runs\n",
        "| System | Patience | Run folder | Passed of 100 | Questions | Label source | Questions without a label |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (system, level), r in results.items():
        q = r["questions"]
        sources = sorted(
            {row["source"] for row in q if row["source"] in ("label file", "last_encoder_action")}
        )
        missing = sum(row["class"] in ("not sent", "unknown") for row in q)
        passed = sum(t["passed"] for t in r["tasks"])
        md.append(
            f"| {system} | {level} | {RUNS[system, level]} | {passed} | {len(q)} | {', '.join(sources) or '-'} | {missing} |"
        )

    md += [
        "\n## Passes and paired tests\n",
        "| Patience | S2 | S3-interaction | S3-plus-sql | "
        + " | ".join(f"{a} against {b}" for a, b in PAIRS)
        + " |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in PAIRS) + " |",
    ]
    for level in LEVELS:
        passed = {s: {t["task"]: t["passed"] for t in results[s, level]["tasks"]} for s in SYSTEMS}
        cells = []
        for a, b in PAIRS:
            only_a = sum(passed[a][t] and not passed[b][t] for t in passed[a])
            only_b = sum(passed[b][t] and not passed[a][t] for t in passed[a])
            p = mcnemar_exact(only_a, only_b)
            summary["pairs"][f"{a} vs {b}, patience {level}, passes"] = [only_a, only_b, p]
            cells.append(f"{only_a} against {only_b}, p = {p:.2g}")
        md.append(
            f"| {level} | "
            + " | ".join(str(sum(passed[s].values())) for s in SYSTEMS)
            + " | "
            + " | ".join(cells)
            + " |"
        )
    md.append(
        "\nEach paired cell gives the tasks only the first system passed against those only the second passed, with the exact McNemar p."
    )

    md += [
        "\n## Asking on hidden-fact tasks and controls\n",
        "| System | Patience | Hidden-fact tasks with a question before submitting | Controls with a question before submitting | Fisher p | Tasks with any question | Questions per task | Mean cost |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (system, level), r in results.items():
        t = r["tasks"]
        hid = [x for x in t if x["hidden_fact"]]
        con = [x for x in t if not x["hidden_fact"]]
        ah, ac = (
            sum(x["asked_before_submit"] for x in hid),
            sum(x["asked_before_submit"] for x in con),
        )
        p = fisher_exact([[ah, len(hid) - ah], [ac, len(con) - ac]]).pvalue
        anyq = sum(x["questions"] > 0 for x in t)
        run = summary["runs"].setdefault(f"{system}, patience {level}", {})
        run.update(
            passed=sum(x["passed"] for x in t),
            hidden_tasks=len(hid),
            hidden_asked=ah,
            control_tasks=len(con),
            control_asked=ac,
            hidden_vs_control_fisher_p=p,
            any_question=anyq,
            questions=sum(x["questions"] for x in t),
            mean_cost=sum(x["cost"] for x in t) / len(t),
        )
        md.append(
            f"| {system} | {level} | {pct(ah, len(hid))} | {pct(ac, len(con))} | {p:.2g} | {anyq} | {run['questions'] / len(t):.2f} | {run['mean_cost']:.2f} |"
        )
    md += [
        "\nPaired on the same hidden-fact tasks, asking before submitting:\n",
        "| Patience | " + " | ".join(f"{a} against {b}" for a, b in PAIRS) + " |",
        "| --- | " + " | ".join("---" for _ in PAIRS) + " |",
    ]
    for level in LEVELS:
        asked = {
            s: {
                t["task"]: t["asked_before_submit"]
                for t in results[s, level]["tasks"]
                if t["hidden_fact"]
            }
            for s in SYSTEMS
        }
        cells = []
        for a, b in PAIRS:
            only_a = sum(asked[a][t] and not asked[b][t] for t in asked[a])
            only_b = sum(asked[b][t] and not asked[a][t] for t in asked[a])
            p = mcnemar_exact(only_a, only_b)
            summary["pairs"][f"{a} vs {b}, patience {level}, hidden-fact asking"] = [
                only_a,
                only_b,
                p,
            ]
            cells.append(f"{only_a} against {only_b}, p = {p:.2g}")
        md.append(f"| {level} | " + " | ".join(cells) + " |")

    md += [
        "\n## Question classes\n",
        "| System | Patience | Questions | " + " | ".join(CLASSES) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in CLASSES) + " |",
    ]
    for (system, level), r in results.items():
        counts = collections.Counter(q["class"] for q in r["questions"])
        summary["runs"][f"{system}, patience {level}"]["classes"] = {c: counts[c] for c in CLASSES}
        md.append(
            f"| {system} | {level} | {len(r['questions'])} | "
            + " | ".join(str(counts[c]) for c in CLASSES)
            + " |"
        )
    md.append(
        "\nNecessary asks about an annotated hidden fact for the first time, redundant asks about one again, avoidable is a question the simulator answered though it is not an annotated fact, refused is one the simulator declined, unannotated has a label that names no annotated fact, not sent came after the budget ran out or could not be read, and unknown has no saved label."
    )

    md += [
        "\n## Hidden facts by how the agent got them\n",
        "| System | Patience | Hidden facts | "
        + " | ".join(A9_LABELS)
        + " | Decided by the judge |",
        "| --- | --- | --- | " + " | ".join("---" for _ in A9_LABELS) + " | --- |",
    ]
    for (system, level), r in results.items():
        facts = [a for a in r["ambiguities"] if a["kind"] == "knowledge"]
        counts = collections.Counter(a["label"] for a in facts)
        judged = sum(a["layer"] == "judge" for a in facts)
        summary["runs"][f"{system}, patience {level}"]["a9"] = {x: counts[x] for x in A9_LABELS}
        md.append(
            f"| {system} | {level} | {len(facts)} | "
            + " | ".join(str(counts[x]) for x in A9_LABELS)
            + f" | {judged} |"
        )
    md.append(
        "\nPending facts belong to failed tasks whose final SQL neither matches the fact's snippet nor has a judge verdict yet; `--judge` decides them."
    )

    md += [
        "\n## Failure causes\n",
        "| System | Patience | Failed | " + " | ".join(CAUSES) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in CAUSES) + " |",
    ]
    for (system, level), r in results.items():
        failed = [t for t in r["tasks"] if not t["passed"]]
        counts = collections.Counter(t["cause"] for t in failed)
        summary["runs"][f"{system}, patience {level}"]["causes"] = {c: counts[c] for c in CAUSES}
        md.append(
            f"| {system} | {level} | {len(failed)} | "
            + " | ".join(str(counts[c]) for c in CAUSES)
            + " |"
        )
    return "\n".join(md) + "\n", summary


class CountingClient:
    """Pass chat completions through to an OpenAI client while counting calls and tokens."""

    def __init__(self, client):
        self.client, self.calls, self.input_tokens, self.output_tokens = client, 0, 0, 0
        self.chat = self.completions = self

    def create(self, **kwargs):
        response = self.client.chat.completions.create(**kwargs)
        self.calls += 1
        if response.usage:
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
        return response


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, required=True, help="results folder holding the run subfolders in RUNS"
    )
    parser.add_argument(
        "--judge", action="store_true", help="judge pending hidden facts with the simulator model"
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sample = set(load_sample())
    cache_path = OUT / "a9_judgments.json"
    cache = (
        {k: tuple(v) for k, v in json.loads(cache_path.read_text()).items()}
        if cache_path.exists()
        else {}
    )

    runs = {key: load_run(args.root / path, sample) for key, path in RUNS.items()}
    for key, records in runs.items():
        passed = sum(bool(r.get("phase1_completed")) for r in records.values())
        if passed != EXPECTED[key]:
            raise SystemExit(f"{key} passes {passed} of 100, expected {EXPECTED[key]}")
    files = {key: label_files(args.root / RUNS[key]) for key in RUNS}

    results = {}
    for key in RUNS:
        tasks, questions, ambiguities = analyze_run(runs[key], files[key], cache)
        results[key] = {"tasks": tasks, "questions": questions, "ambiguities": ambiguities}

    pending = {
        a["judge_key"]: a
        for r in results.values()
        for a in r["ambiguities"]
        if a["label"] == "pending"
    }
    print(f"Facts pending a judge verdict: {len(pending)} distinct (term, snippet, SQL) prompts")
    if args.judge and pending:
        from openai import OpenAI

        client = CountingClient(OpenAI())
        for key, a in pending.items():
            cache[key] = a9.ask_judge(client, a["term"], a["snippet"], a["final_sql"])
            cache_path.write_text(json.dumps(cache, indent=1))
        cost = (
            client.input_tokens * PRICE_PER_MILLION["input"]
            + client.output_tokens * PRICE_PER_MILLION["output"]
        ) / 1e6
        usage_path = OUT / "judge_usage.json"
        usage = json.loads(usage_path.read_text()) if usage_path.exists() else []
        usage.append(
            {
                "model": a9.JUDGE_MODEL,
                "calls": client.calls,
                "input_tokens": client.input_tokens,
                "output_tokens": client.output_tokens,
                "estimated_usd": round(cost, 5),
            }
        )
        usage_path.write_text(json.dumps(usage, indent=1))
        print(
            f"judged {client.calls} prompts with {a9.JUDGE_MODEL}: {client.input_tokens} input and "
            f"{client.output_tokens} output tokens, about ${cost:.4f}"
        )
        for key in RUNS:
            tasks, questions, ambiguities = analyze_run(runs[key], files[key], cache)
            results[key] = {"tasks": tasks, "questions": questions, "ambiguities": ambiguities}

    md, summary = tables(results)
    (OUT / "tables.md").write_text(md)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, part in (
        ("tasks.csv", "tasks"),
        ("questions.csv", "questions"),
        ("ambiguities.csv", "ambiguities"),
    ):
        write_csv(
            OUT / name,
            [
                {"system": s, "patience": p, **row}
                for (s, p), r in results.items()
                for row in r[part]
            ],
        )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
