"""Count and classify the question chains among BIRD tasks that hide two or three facts.

A task hides a second fact when hiding its chosen hint also deleted another of its own hints from
the knowledge base. The builder links two hints when they share a term, when one contains the
other's SQL condition, or when one contains the other's whole text. This script records which link
applies to each pair, which hint's answer would settle the other, whether the question names each
hint, and whether the settling hint has a clean term or is a bare "X = formula" line.

Run from the repository root with the project environment:
    uv run python analysis/question_chains/chain_count.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

from interactive_text2sql.bird_tasks import CONDITION, fact_entry, normalized, spaced

OUT = Path("outputs/qqueue")
SETS = {
    "train": Path("data/bird/train/bird_train_tasks.jsonl"),
    "dev": Path("data/bird/dev/bird_dev_tasks.jsonl"),
}


def parts(fact: str) -> tuple[str, str, str]:
    """Return a hint's normalized term, its SQL condition if it has one, and its spaced text."""
    parsed = fact_entry(fact)
    snippet = parsed["sql_snippet"]
    condition = spaced(snippet) if CONDITION.search(snippet) else ""
    return normalized(parsed["term"]), condition, spaced(fact)


def link(a: str, b: str) -> tuple[str, str]:
    """Return how two hints are linked and which one's answer settles the other.

    The second value is "a", "b", "both" or "neither": the hint whose text, if the user gave it,
    also states the other hint's condition or text.
    """
    term_a, cond_a, text_a = parts(a)
    term_b, cond_b, text_b = parts(b)
    b_covers_a = bool((cond_a and cond_a in text_b) or (text_a.strip() and text_a in text_b))
    a_covers_b = bool((cond_b and cond_b in text_a) or (text_b.strip() and text_b in text_a))
    if term_a and term_a == term_b:
        kind = "same_term"
    elif b_covers_a or a_covers_b:
        kind = "contains_condition_or_text"
    else:
        kind = "other"
    settles = {(True, True): "both", (True, False): "b", (False, True): "a"}.get(
        (b_covers_a, a_covers_b), "neither"
    )
    return kind, settles


def formula_only(entry: dict) -> bool:
    """Return whether a hint is a bare "X = formula" line with no clean term to ask about."""
    return "refers to" not in entry["fact"] and "=" in entry["term"]


def classify(task: dict) -> list[dict]:
    """Return one row per pair of a task's hidden facts, first hidden fact against each other."""
    hidden = task["knowledge_ambiguity"]
    first = hidden[0]
    rows = []
    for other in hidden[1:]:
        kind, settles = link(first["fact"], other["fact"])
        settler = {"a": first, "b": other}.get(settles)
        rows.append(
            {
                "instance_id": task["instance_id"],
                "database": task["selected_database"],
                "hidden_facts": len(hidden),
                "link": kind,
                "settles": settles,
                "first_named": first["term_in_question"],
                "other_named": other["term_in_question"],
                "settler_named": settler["term_in_question"] if settler else "",
                "settler_formula_only": formula_only(settler) if settler else "",
                "first_fact": first["fact"],
                "other_fact": other["fact"],
            }
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, path in SETS.items():
        tasks = [json.loads(line) for line in path.open()]
        multi = [t for t in tasks if len(t["knowledge_ambiguity"]) >= 2]
        rows = [row for task in multi for row in classify(task)]
        with (OUT / f"pairs_{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        directional = [
            r for r in rows if r["link"] == "contains_condition_or_text" and r["settles"] in "ab"
        ]
        askable = [r for r in directional if r["settler_named"] and not r["settler_formula_only"]]
        summary[name] = {
            "tasks": len(tasks),
            "tasks_hiding_2_or_more": len(multi),
            "hidden_count": dict(Counter(len(t["knowledge_ambiguity"]) for t in multi)),
            "pairs": len(rows),
            "pairs_by_link": dict(Counter(r["link"] for r in rows)),
            "pairs_by_settler": dict(Counter(r["settles"] for r in rows)),
            "directional_pairs": len(directional),
            "directional_settler_is_formula_only": sum(
                bool(r["settler_formula_only"]) for r in directional
            ),
            "directional_settler_named_in_question": sum(
                bool(r["settler_named"]) for r in directional
            ),
            "directional_settler_named_with_clean_term": len(askable),
            "databases_with_directional_pairs": len({r["database"] for r in directional}),
            "databases_with_askable_pairs": len({r["database"] for r in askable}),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
