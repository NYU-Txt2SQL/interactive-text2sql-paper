"""Table how S4's actions differ by turn from S2's, S3's and S3.1's on the mini-interact test runs.

The runs are S2, S3, S3.1 and S4, each at patience 0, 6 and 14 on the 220 test tasks, read from a
results folder given by --root with one subfolder per run as RUNS lists them. The script checks
the task file's hash, that every run scored all 220 tasks once, and that the pass counts and S4's
paired counts match the recorded results before writing anything.

The tables cover:
  outcomes      passes, cost, turns, endings, replies cut at the token limit and repeated actions,
                with exact McNemar tests on passes
  actions       mean actions per episode by kind
  by turn       the share of each action kind at each turn, over the episodes still running
  asking        questions before the first submission on hidden-fact tasks and controls, when the
                first question comes, and questions sent after the budget ran out
  classes       the question classes from the simulator's labels
  after lookup  what the agent did next after a knowledge lookup found no definition

Every test task has a critical ambiguity in its question, and 199 of 220 also hide a fact, so the
21 controls are tasks with no hidden fact, not tasks with nothing to ask.

The task annotations and simulator labels are read here after the runs, for analysis only, and
the script makes no API calls.

Usage, from the repo root:
  uv run python analysis/test_actions/turn_actions.py --root RESULTS
"""

import argparse
import collections
import csv
import glob
import hashlib
import json
import re
import statistics
from pathlib import Path

from scipy.stats import fisher_exact

from interactive_text2sql.stats import mcnemar_exact

TASKS = Path("data/mini-interact/mini_interact_test.jsonl")
TASKS_SHA = "19cc1cbb"
OUT = Path("outputs/j19_analysis")
SYSTEMS = ("S2", "S3", "S3.1", "S4")
LEVELS = (0, 6, 14)
RUNS = {
    "S2": "Test Burst S2 and S0/Runs/S2_minitest_p{p}/patience{p}",
    "S3": "Test Local S3 S3.1 S4/s3/patience{p}",
    "S3.1": "Test Local S3 S3.1 S4/s31/patience{p}",
    "S4": "Test Local S3 S3.1 S4/s4/patience{p}",
}
# Recorded passes of 220 at patience 0, 6 and 14, and the recorded paired counts
EXPECTED_PASSES = {"S2": (21, 18, 20), "S3": (19, 21, 24), "S4": (17, 24, 26)}
EXPECTED_PAIRS = {
    ("S4", "S2"): ((7, 11), (16, 10), (18, 12)),
    ("S4", "S3"): ((6, 8), (10, 7), (13, 11)),
    ("S3", "S2"): ((10, 12), (12, 9), (14, 10)),
}
PAIRS = (("S4", "S3"), ("S4", "S2"), ("S3", "S2"), ("S3.1", "S3"))
KINDS = {
    "get_schema": "schema",
    "get_all_external_knowledge_names": "knowledge lookup",
    "get_knowledge_definition": "knowledge lookup",
    "get_all_knowledge_definitions": "knowledge lookup",
    "get_column_meaning": "column lookup",
    "get_all_column_meanings": "column lookup",
    "execute": "execute",
    "ask": "ask",
    "submit": "submit",
}
KIND_ORDER = (
    "schema",
    "knowledge lookup",
    "column lookup",
    "execute",
    "ask",
    "submit",
    "no action",
)
BUCKETS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 10**6))
LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
NOT_SENT = ("[SYSTEM NOTE: Budget depleted", "Error: ask() could not be read")
CUT = "Error: Your reply reached"
REPEAT = "You already ran this exact action"
NO_DEFINITION = "No definition is available"
CLASSES = ("necessary", "redundant", "avoidable", "refused", "unannotated", "not sent", "unknown")
NEXT_AFTER_LOOKUP = (
    "ask",
    "knowledge lookup",
    "column lookup",
    "execute",
    "submit",
    "schema",
    "no action",
    "nothing",
)


def norm(text: str) -> str:
    return re.sub(r"\W+", "", (text or "").lower())


def kind(action: str) -> str:
    """Return an action's kind, or no action when the reply had none the runner could read."""
    match = re.match(r"\s*([A-Za-z_]+)\(", action or "")
    return KINDS.get(match.group(1), "no action") if match else "no action"


def bucket(turn: int) -> str:
    for low, high in BUCKETS:
        if low <= turn <= high:
            return str(low) if low == high else (f"{low}-{high}" if high < 10**6 else f"{low}+")
    raise ValueError(turn)


def label_files(run: Path) -> dict:
    """Return the simulator's label for each question, keyed by task index and turn."""
    out = {}
    for path in glob.glob(str(run / "*user_encoder_raw_turn_*.jsonl")):
        turn = int(re.search(r"turn_(\d+)", path).group(1))
        for line in open(path):
            if line.strip():
                record = json.loads(line)
                match = LABEL.search(record.get("response") or "")
                out[(int(record["id"]), turn)] = (
                    (match.group(1).lower(), match.group(2).strip()) if match else ("none", "")
                )
    return out


def classify(record: dict, labels: dict) -> list[dict]:
    """Return each question's turn, simulator label and question class, in order."""
    data = record["original_data"]
    terms = {
        norm(a["term"]): "critical"
        for a in data.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
    }
    terms.update({norm(a["term"]): "hidden" for a in data.get("knowledge_ambiguity") or []})
    seen, out = set(), []
    for turn in record["interaction_history"]:
        if kind(turn.get("action")) != "ask":
            continue
        if (turn.get("observation") or "").startswith(NOT_SENT):
            label, term = "not sent", ""
        else:
            label, term = labels.get((record["idx"], turn["turn"]), ("unknown", ""))
        key = norm(term)
        if label == "labeled" and key in terms:
            cls = "redundant" if key in seen else "necessary"
            seen.add(key)
        elif label == "unlabeled":
            cls = "avoidable"
        elif label == "unanswerable":
            cls = "refused"
        elif label in ("not sent", "unknown"):
            cls = label
        else:
            cls = "unannotated"
        out.append(
            {
                "turn": turn["turn"],
                "label": label,
                "term": term,
                "class": cls,
                "ambiguity": terms.get(key, ""),
            }
        )
    return out


def episode(record: dict, labels: dict) -> tuple[dict, list[dict], list[dict]]:
    """Return one episode's summary row, its per-turn actions and its questions."""
    data, history = record["original_data"], record["interaction_history"]
    kinds = [kind(t.get("action")) for t in history]
    first_submit = next((i for i, k in enumerate(kinds) if k == "submit"), len(kinds))
    before = kinds[:first_submit]
    first_ask = next((history[i]["turn"] for i, k in enumerate(kinds) if k == "ask"), None)
    after_lookup = ""
    for i, turn in enumerate(history[:first_submit]):
        if kinds[i] == "knowledge lookup" and (turn.get("observation") or "").startswith(
            NO_DEFINITION
        ):
            after_lookup = kinds[i + 1] if i + 1 < len(kinds) else "nothing"
            break
    graded = [
        t
        for t in history
        if kind(t.get("action")) == "submit"
        and any(
            s in (t.get("observation") or "")
            for s in ("Correct", "failed test case", "Error executing")
        )
    ]
    passed = bool(record.get("phase1_completed"))
    counts = collections.Counter(kinds)
    row = {
        "task": data["instance_id"],
        "hidden_fact": bool(data.get("knowledge_ambiguity")),
        "passed": passed,
        "cost": record["ledger"]["cost"],
        "turns": len(history),
        "ending": "passed" if passed else ("wrong submission" if graded else "never submitted"),
        "asked_before_submit": "ask" in before,
        "first_ask_turn": first_ask,
        "first_submit_turn": history[first_submit]["turn"] if first_submit < len(history) else None,
        "cut_replies": sum((t.get("observation") or "").startswith(CUT) for t in history),
        "repeated_actions": sum((t.get("observation") or "").startswith(REPEAT) for t in history),
        "after_failed_lookup": after_lookup,
        **{k: counts[k] for k in KIND_ORDER},
    }
    turns = [
        {"task": data["instance_id"], "turn": t["turn"], "bucket": bucket(t["turn"]), "kind": k}
        for t, k in zip(history, kinds, strict=True)
    ]
    questions = [
        {"task": data["instance_id"], "hidden_fact": row["hidden_fact"], "passed": passed, **q}
        for q in classify(record, labels)
    ]
    return row, turns, questions


def load_tasks() -> set[str]:
    digest = hashlib.sha256(TASKS.read_bytes()).hexdigest()
    if not digest.startswith(TASKS_SHA):
        raise SystemExit(f"{TASKS} has SHA-256 {digest[:8]}, expected {TASKS_SHA}")
    return {json.loads(line)["instance_id"] for line in open(TASKS)}


def load_run(path: Path, tasks: set[str]) -> list[dict]:
    records = [json.loads(line) for line in open(path / "results.jsonl") if line.strip()]
    ids = [r["original_data"]["instance_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != tasks:
        raise SystemExit(f"{path} does not hold each of the {len(tasks)} test tasks exactly once")
    return records


def paired(a: dict, b: dict) -> tuple[int, int, float]:
    only_a = sum(a[t] and not b[t] for t in a)
    only_b = sum(b[t] and not a[t] for t in a)
    return only_a, only_b, mcnemar_exact(only_a, only_b)


def check(results: dict) -> None:
    """Stop unless the pass counts and paired counts match the recorded results."""
    for system, expected in EXPECTED_PASSES.items():
        got = tuple(sum(e["passed"] for e in results[system, p]["episodes"]) for p in LEVELS)
        if got != expected:
            raise SystemExit(f"{system} passes {got}, recorded {expected}")
    for (a, b), expected in EXPECTED_PAIRS.items():
        for level, want in zip(LEVELS, expected, strict=True):
            pa = {e["task"]: e["passed"] for e in results[a, level]["episodes"]}
            pb = {e["task"]: e["passed"] for e in results[b, level]["episodes"]}
            if paired(pa, pb)[:2] != want:
                raise SystemExit(
                    f"{a} against {b} at patience {level}: {paired(pa, pb)[:2]}, recorded {want}"
                )


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def tables(results: dict) -> tuple[str, dict]:
    """Return the markdown tables and the summary numbers."""
    md, summary = [], {"runs": {}, "pairs": {}}

    md += [
        "## Outcomes\n",
        "| System | Patience | Passed of 220 | Mean cost | Mean turns | Never submitted | Episodes with a reply cut at the token limit | Cut replies | Repeated actions |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for level in LEVELS:
        for system in SYSTEMS:
            e = results[system, level]["episodes"]
            s = summary["runs"].setdefault(f"{system}, patience {level}", {})
            s.update(
                passed=sum(x["passed"] for x in e),
                mean_cost=mean(x["cost"] for x in e),
                mean_turns=mean(x["turns"] for x in e),
                never_submitted=sum(x["ending"] == "never submitted" for x in e),
                episodes_with_cut_reply=sum(x["cut_replies"] > 0 for x in e),
                cut_replies=sum(x["cut_replies"] for x in e),
                repeated_actions=sum(x["repeated_actions"] for x in e),
            )
            md.append(
                f"| {system} | {level} | {s['passed']} | {s['mean_cost']:.2f} | {s['mean_turns']:.1f} | {s['never_submitted']} | {s['episodes_with_cut_reply']} | {s['cut_replies']} | {s['repeated_actions']} |"
            )

    md += [
        "\nPaired on the same tasks, tasks only the first system passed against only the second, with the exact McNemar p:\n",
        "| Patience | " + " | ".join(f"{a} against {b}" for a, b in PAIRS) + " |",
        "| --- | " + " | ".join("---" for _ in PAIRS) + " |",
    ]
    for level in LEVELS:
        cells = []
        for a, b in PAIRS:
            pa = {e["task"]: e["passed"] for e in results[a, level]["episodes"]}
            pb = {e["task"]: e["passed"] for e in results[b, level]["episodes"]}
            x, y, p = paired(pa, pb)
            summary["pairs"][f"{a} vs {b}, patience {level}, passes"] = [x, y, p]
            cells.append(f"{x} against {y}, p = {p:.2g}")
        md.append(f"| {level} | " + " | ".join(cells) + " |")

    md += [
        "\n## Actions per episode\n",
        "| System | Patience | " + " | ".join(KIND_ORDER) + " |",
        "| --- | --- | " + " | ".join("---" for _ in KIND_ORDER) + " |",
    ]
    for level in LEVELS:
        for system in SYSTEMS:
            e = results[system, level]["episodes"]
            means = {k: mean(x[k] for x in e) for k in KIND_ORDER}
            summary["runs"][f"{system}, patience {level}"]["actions_per_episode"] = means
            md.append(
                f"| {system} | {level} | "
                + " | ".join(f"{means[k]:.2f}" for k in KIND_ORDER)
                + " |"
            )
    md.append(
        "\nNo action is a reply the runner could not read, mostly one cut at the 4,096-token limit before its action."
    )

    labels = [bucket(low) for low, _ in BUCKETS]
    for level in LEVELS:
        md += [
            f"\n## Action share by turn, patience {level}\n",
            "| System | Turn | Episodes still running | " + " | ".join(KIND_ORDER) + " |",
            "| --- | --- | --- | " + " | ".join("---" for _ in KIND_ORDER) + " |",
        ]
        for system in SYSTEMS:
            turns = results[system, level]["turns"]
            for b in labels:
                rows = [t for t in turns if t["bucket"] == b]
                running = len({t["task"] for t in rows})
                counts = collections.Counter(t["kind"] for t in rows)
                cells = " | ".join(
                    f"{100 * counts[k] / len(rows):.0f}%" if rows else "-" for k in KIND_ORDER
                )
                md.append(f"| {system} | {b} | {running} | {cells} |")
    md.append(
        "\nEach row is the share of all actions taken at those turns, so turns 4-5 and later pool several turns per episode."
    )

    md += [
        "\n## Asking on hidden-fact tasks and controls\n",
        "| System | Patience | Hidden-fact tasks with a question before submitting | Controls with a question before submitting | Fisher p | Tasks with any question | Questions per task | Median turn of the first question | Questions sent after the budget ran out |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for level in LEVELS:
        for system in SYSTEMS:
            e, q = results[system, level]["episodes"], results[system, level]["questions"]
            hid = [x for x in e if x["hidden_fact"]]
            con = [x for x in e if not x["hidden_fact"]]
            ah, ac = (
                sum(x["asked_before_submit"] for x in hid),
                sum(x["asked_before_submit"] for x in con),
            )
            p = fisher_exact([[ah, len(hid) - ah], [ac, len(con) - ac]]).pvalue
            firsts = [x["first_ask_turn"] for x in e if x["first_ask_turn"] is not None]
            s = summary["runs"][f"{system}, patience {level}"]
            s.update(
                hidden_tasks=len(hid),
                hidden_asked=ah,
                control_tasks=len(con),
                control_asked=ac,
                hidden_vs_control_fisher_p=p,
                any_question=sum(x["ask"] > 0 for x in e),
                questions=len(q),
                median_first_ask_turn=float(statistics.median(firsts)) if firsts else None,
                not_sent=sum(x["class"] == "not sent" for x in q),
            )
            md.append(
                f"| {system} | {level} | {ah} of {len(hid)} | {ac} of {len(con)} | {p:.2g} | {s['any_question']} | {len(q) / len(e):.2f} | {s['median_first_ask_turn']:g} | {s['not_sent']} |"
            )
    md += [
        "\nPaired on the same hidden-fact tasks, asking before submitting:\n",
        "| Patience | " + " | ".join(f"{a} against {b}" for a, b in PAIRS) + " |",
        "| --- | " + " | ".join("---" for _ in PAIRS) + " |",
    ]
    for level in LEVELS:
        cells = []
        for a, b in PAIRS:
            pa = {
                e["task"]: e["asked_before_submit"]
                for e in results[a, level]["episodes"]
                if e["hidden_fact"]
            }
            pb = {
                e["task"]: e["asked_before_submit"]
                for e in results[b, level]["episodes"]
                if e["hidden_fact"]
            }
            x, y, p = paired(pa, pb)
            summary["pairs"][f"{a} vs {b}, patience {level}, hidden-fact asking"] = [x, y, p]
            cells.append(f"{x} against {y}, p = {p:.2g}")
        md.append(f"| {level} | " + " | ".join(cells) + " |")

    md += [
        "\n## Question classes\n",
        "| System | Patience | Questions | "
        + " | ".join(CLASSES)
        + " | Necessary on the critical ambiguity | Necessary on a hidden fact |",
        "| --- | --- | --- | " + " | ".join("---" for _ in CLASSES) + " | --- | --- |",
    ]
    for level in LEVELS:
        for system in SYSTEMS:
            q = results[system, level]["questions"]
            counts = collections.Counter(x["class"] for x in q)
            crit = sum(x["class"] == "necessary" and x["ambiguity"] == "critical" for x in q)
            hidden = sum(x["class"] == "necessary" and x["ambiguity"] == "hidden" for x in q)
            summary["runs"][f"{system}, patience {level}"]["classes"] = {
                c: counts[c] for c in CLASSES
            }
            md.append(
                f"| {system} | {level} | {len(q)} | "
                + " | ".join(str(counts[c]) for c in CLASSES)
                + f" | {crit} | {hidden} |"
            )
    md.append(
        "\nNecessary asks about an annotated ambiguity for the first time, redundant asks about one again, avoidable is a question the simulator answered though it is not annotated, refused is one the simulator declined, unannotated has a label that names no annotated ambiguity, not sent came after the budget ran out or could not be read, and unknown has no saved label."
    )

    md += [
        "\n## The next action after a knowledge lookup found no definition\n",
        "| System | Patience | Episodes with such a lookup before submitting | "
        + " | ".join(NEXT_AFTER_LOOKUP)
        + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in NEXT_AFTER_LOOKUP) + " |",
    ]
    for level in LEVELS:
        for system in SYSTEMS:
            e = [x for x in results[system, level]["episodes"] if x["after_failed_lookup"]]
            counts = collections.Counter(x["after_failed_lookup"] for x in e)
            summary["runs"][f"{system}, patience {level}"]["after_failed_lookup"] = dict(counts)
            md.append(
                f"| {system} | {level} | {len(e)} | "
                + " | ".join(str(counts[k]) for k in NEXT_AFTER_LOOKUP)
                + " |"
            )
    md.append("\nOnly each episode's first failed lookup before its first submission counts.")
    return "\n".join(md) + "\n", summary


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
    args = parser.parse_args()
    tasks = load_tasks()
    results = {}
    for system, template in RUNS.items():
        for level in LEVELS:
            run = args.root / template.format(p=level)
            labels = label_files(run)
            episodes, turns, questions = [], [], []
            for record in load_run(run, tasks):
                row, t, q = episode(record, labels)
                episodes.append(row)
                turns += t
                questions += q
            results[system, level] = {"episodes": episodes, "turns": turns, "questions": questions}
    check(results)

    OUT.mkdir(parents=True, exist_ok=True)
    md, summary = tables(results)
    (OUT / "tables.md").write_text(md)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for name, part in (
        ("episodes.csv", "episodes"),
        ("turns.csv", "turns"),
        ("questions.csv", "questions"),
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
