"""Label every priced ambiguity in an S2 sweep as asked, looked up, guessed or missed.

Each task's critical and knowledge ambiguities are labeled. Whether the agent used the right
meaning is decided in layers, and each label records the layer that decided it:

  execution  the task passed, so the grader confirmed the result and every meaning was right
  match      the task failed, and the annotated SQL snippet appears in the final SQL once both are
             parsed with sqlglot and aliases, table prefixes, case and spacing are removed
  judge      the task failed and nothing matched, so a model compares the meaning with the SQL
  none       the agent never made a graded submission, so the meaning was not used

Labels:
  asked      the simulator labeled one of the agent's questions with this term
  looked up  not asked, a lookup before the final submission returned text naming the term, and
             the final SQL used the right meaning
  guessed    not asked, no lookup named the term, and the final SQL used the right meaning
  missed     not asked, and the final SQL did not use the right meaning or there was none

The task annotations and simulator labels are read here after the runs, for analysis only.

Usage, from the repo root:
  uv run python analysis/ambiguity_labels/label.py outputs/a6_rerun
  uv run --env-file .env python analysis/ambiguity_labels/label.py outputs/a6_rerun --judge
  uv run --env-file .env python analysis/ambiguity_labels/label.py SWEEP --judge --out DIR

The judge cache is keyed by patience level, task and ambiguity, so each sweep needs its own --out
folder; the default, outputs/a9_analysis, holds the prompted-agent rerun's labels and verdicts.
"""

import csv
import glob
import json
import re
import sys
from pathlib import Path

import sqlglot
from sqlglot import exp

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.context import (  # noqa: E501
    unquote,
)

LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
LOOKUPS = (
    "get_knowledge_definition",
    "get_all_knowledge_definitions",
    "get_column_meaning",
    "get_all_column_meanings",
)
NOT_FOUND = ("not found", "not accessible")
LEADING_CLAUSE = re.compile(r"^\s*(select|where|and|or|on|having|group\s+by|order\s+by)\s+", re.I)
OUT = Path("outputs/a9_analysis")
JUDGE_MODEL = "gpt-6-luna"
JUDGE_PROMPT = """You are checking whether a SQL query implements one specific interpretation of an ambiguous term.

Term: {term}
Intended meaning, as a SQL fragment: {snippet}

Query the analyst wrote:
```sql
{sql}
```

Does the query implement the intended meaning of this term? Judge only this term, not whether the whole query is correct. Count it as implemented if the query expresses the same logic in different SQL, for example a different alias or table prefix, an equivalent comparison (x > 100 and x >= 101 for integers), reordered conditions, or the same calculation inlined instead of named. Count it as not implemented if the query uses a different threshold, column, formula, filter or aggregation for this term, or leaves it out.

Answer with exactly one word on the first line: YES or NO. On the second line give a reason in at most 20 words."""


def norm(text: str) -> str:
    return re.sub(r"\W+", "", (text or "").lower())


def simulator_labels(run_dir: Path) -> dict:
    """Return the simulator's label for each question, keyed by task index and turn."""
    out = {}
    for path in glob.glob(str(run_dir / "*user_encoder_raw_turn_*.jsonl")):
        turn = int(re.search(r"turn_(\d+)", path).group(1))
        for line in open(path):
            if line.strip():
                record = json.loads(line)
                match = LABEL.search(record.get("response") or "")
                if match:
                    out[(int(record["id"]), turn)] = (
                        match.group(1).lower(),
                        match.group(2).strip(),
                    )
    return out


def canonical(node: exp.Expression) -> str:
    """Return a node's SQL with aliases, table prefixes, case and spacing removed."""
    node = node.copy()
    if isinstance(node, exp.Alias):
        node = node.this
    for alias in list(node.find_all(exp.Alias)):
        alias.replace(alias.this)
    for column in node.find_all(exp.Column):
        column.set("table", None)
    return node.sql(dialect="sqlite", normalize=True).lower()


def snippet_parts(snippet: str) -> list[str] | None:
    """Return the canonical forms of a snippet's conditions or expressions, or None if unparsable."""
    text = LEADING_CLAUSE.sub("", snippet.strip().rstrip(";"))
    try:
        parsed = sqlglot.parse_one(f"SELECT {text}", read="sqlite")
    except sqlglot.errors.SqlglotError:
        try:
            parsed = sqlglot.parse_one(text, read="sqlite")
        except sqlglot.errors.SqlglotError:
            return None
        return [canonical(parsed)]
    parts = []
    for expression in parsed.expressions:
        inner = expression.this if isinstance(expression, exp.Alias) else expression
        # A conjunction is matched condition by condition, since the query may order them differently
        conditions = list(inner.flatten()) if isinstance(inner, exp.And) else [inner]
        parts += [canonical(condition) for condition in conditions]
    return parts


def query_forms(sql: str) -> set[str] | None:
    """Return the canonical form of every sub-expression of a query, or None if it does not parse."""
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    forms = set()
    for node in parsed.find_all(exp.Expression):
        # sqlglot parses some JSON paths it cannot write back as SQL, so those parts are skipped
        try:
            forms.add(canonical(node))
        except (ValueError, sqlglot.errors.SqlglotError):
            continue
    return forms


def matches(snippet: str, sql: str) -> bool:
    """Return whether every part of the snippet appears in the query after normalization."""
    parts = snippet_parts(snippet)
    forms = query_forms(sql)
    if not parts or forms is None:
        return False
    return all(part in forms for part in parts)


def final_sql(history: list[dict]) -> str | None:
    """Return the SQL of the last graded submission, or None when there was none."""
    for turn in reversed(history):
        action = turn["action"].strip()
        observation = turn.get("observation") or ""
        if (
            action.startswith("submit(")
            and action.endswith(")")
            and turn["interaction_object"] == "User"
        ):
            if (
                "Correct" in observation
                or "failed" in observation
                or "Error executing" in observation
            ):
                return unquote(action[len("submit(") : -1], sql=True)
    return None


def named_in_lookup(term: str, history: list[dict], until: int) -> bool:
    """Return whether a successful lookup before the given turn returned text naming the term."""
    key = norm(term)
    for turn in history:
        if turn["turn"] >= until:
            break
        action, observation = turn["action"].strip(), turn.get("observation") or ""
        if action.startswith(LOOKUPS) and not any(
            text in observation.lower() for text in NOT_FOUND
        ):
            if key and key in norm(observation):
                return True
    return False


def ask_judge(client, term: str, snippet: str, sql: str) -> tuple[bool, str]:
    """Return the judge's decision on whether the SQL implements the meaning, and its reason."""
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "user", "content": JUDGE_PROMPT.format(term=term, snippet=snippet, sql=sql)}
        ],
        max_completion_tokens=80,
        # Sent in the request body, as the runner sends the simulator's settings
        extra_body={"reasoning_effort": "none", "temperature": 0},
    )
    text = (response.choices[0].message.content or "").strip()
    first, _, rest = text.partition("\n")
    return first.strip().upper().startswith("YES"), rest.strip() or first.strip()


def label_level(run_dir: Path, judgments: dict) -> list[dict]:
    """Return one row per priced ambiguity in one patience level's run."""
    found = simulator_labels(run_dir)
    rows = []
    for line in open(run_dir / "results.jsonl"):
        record = json.loads(line)
        data, history = record["original_data"], record["interaction_history"]
        passed = bool(record.get("ledger", {}).get("passed"))
        asked = {
            norm(term)
            for (idx, _), (kind, term) in found.items()
            if idx == record["idx"] and kind == "labeled"
        }
        sql = final_sql(history)
        submit_turn = max(
            (t["turn"] for t in history if t["action"].strip().startswith("submit(")), default=10**6
        )
        ambiguities = [
            ("critical", a)
            for a in data.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
        ]
        ambiguities += [("knowledge", a) for a in data.get("knowledge_ambiguity", [])]
        for index, (kind, item) in enumerate(ambiguities):
            term, snippet = item.get("term", ""), item.get("sql_snippet", "")
            key = (data["instance_id"], index)
            if passed:
                right, layer, reason = True, "execution", ""
            elif sql is None:
                right, layer, reason = False, "none", ""
            elif matches(snippet, sql):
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
                label = "looked up" if named_in_lookup(term, history, submit_turn) else "guessed"
            else:
                label = "missed"
            rows.append(
                {
                    "level": run_dir.name,
                    "task": data["instance_id"],
                    "index": index,
                    "kind": kind,
                    "term": term,
                    "label": label,
                    "right_meaning": right,
                    "layer": layer,
                    "task_passed": passed,
                    "judge_reason": reason,
                    "snippet": snippet,
                    "final_sql": sql or "",
                }
            )
    return rows


def main() -> None:
    global OUT
    sweep = Path(
        sys.argv[1]
        if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
        else "outputs/a6_rerun"
    )
    use_judge = "--judge" in sys.argv
    if "--out" in sys.argv:
        OUT = Path(sys.argv[sys.argv.index("--out") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "judgments.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    levels = sorted(sweep.glob("patience*"), key=lambda p: int(p.name[8:]))
    all_rows = []
    for run in levels:
        judgments = {
            tuple(json.loads(k))[1:]: tuple(v)
            for k, v in cache.items()
            if json.loads(k)[0] == run.name
        }
        rows = label_level(run, judgments)
        # An asked ambiguity keeps its label whatever the meaning, so only unasked ones are judged
        pending = [r for r in rows if r["layer"] == "pending" and r["label"] != "asked"]
        if use_judge and pending:
            from openai import OpenAI

            client = OpenAI()
            for row in pending:
                decision = ask_judge(client, row["term"], row["snippet"], row["final_sql"])
                cache[json.dumps([run.name, row["task"], row["index"]])] = list(decision)
            cache_path.write_text(json.dumps(cache, indent=1))
            judgments = {
                tuple(json.loads(k))[1:]: tuple(v)
                for k, v in cache.items()
                if json.loads(k)[0] == run.name
            }
            rows = label_level(run, judgments)
        all_rows += rows
        labels = {
            name: sum(r["label"] == name for r in rows)
            for name in ("asked", "looked up", "guessed", "missed", "pending")
        }
        layers = {
            name: sum(r["layer"] == name for r in rows)
            for name in ("execution", "match", "judge", "none", "pending")
        }
        print(f"{run.name}: {len(rows)} ambiguities | labels {labels} | layers {layers}")
    with open(OUT / "labels.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {OUT / 'labels.csv'}")


if __name__ == "__main__":
    main()
