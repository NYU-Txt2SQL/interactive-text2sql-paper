"""Build the S0 and S0-oracle prompts from a task's public and hidden information.

The prompt never contains the reference SQL. S0 gets only what the S2 agent can look up, and
S0-oracle adds the hidden facts the user simulator holds: each ambiguity's resolving snippet and
the knowledge-base entries deleted from this task's public knowledge base.
"""

import json
from pathlib import Path

from interactive_text2sql.single_shot.vendored import KNOWLEDGE_VISIBLE_FIELDS, env_action

# Bump when the prompt text changes, so runs made with different prompts are never mixed
PROMPT_VERSION = "s0-v1"

SYSTEM_PROMPT = (
    "You are an expert SQLite developer. You receive a database schema, a knowledge base of "
    "domain definitions and a user's question. Write exactly one SQLite query that answers the "
    "question. You cannot ask the user anything, so when the question is ambiguous, choose the "
    "most reasonable interpretation using the knowledge base. Reply with the query in a single "
    "```sql code block."
)


def database_files(task: dict, data_dir: Path) -> dict[str, Path]:
    """Return the paths of the files a task's prompt and grading read, checking they exist."""
    name = task["selected_database"]
    folder = data_dir / name
    files = {
        "sqlite": folder / f"{name}.sqlite",
        "schema": folder / f"{name}_schema.txt",
        "knowledge": folder / f"{name}_kb.jsonl",
        "column_meanings": folder / f"{name}_column_meaning_base.json",
    }
    # The vendored loader logs a missing file and carries on, which would silently send the
    # model a prompt saying "Schema not available"
    for kind in ("sqlite", "schema", "knowledge"):
        if not files[kind].is_file():
            raise FileNotFoundError(
                f"{files[kind]} does not exist. Download mini-interact into {data_dir} "
                "with Git LFS, as the README describes."
            )
    return files


def public_context(task: dict, data_dir: Path, column_meanings: bool = False) -> str:
    """Return the schema and public knowledge base, as the S2 agent's lookups return them."""
    files = database_files(task, data_dir)
    sections = [
        f"## Database schema\n{env_action('get_schema()', task, data_dir)}",
        f"## Knowledge base\n{env_action('get_all_knowledge_definitions()', task, data_dir)}",
    ]
    if column_meanings:
        if not files["column_meanings"].is_file():
            raise FileNotFoundError(f"{files['column_meanings']} does not exist.")
        meanings = env_action("get_all_column_meanings()", task, data_dir)
        sections.append(f"## Column meanings\n{meanings}")
    return "\n\n".join(sections)


def priced_ambiguities(task: dict) -> list[dict]:
    """Return the ambiguities that set the task's budget, its critical and knowledge ones.

    These are the facts the agent pays to ask about, so the withheld-ambiguity runs withhold
    each of them in turn, in this order.
    """
    ambiguity = task.get("user_query_ambiguity") or {}
    return [*ambiguity.get("critical_ambiguity", []), *task.get("knowledge_ambiguity", [])]


def deleted_knowledge(task: dict, data_dir: Path, withheld: dict | None = None) -> list[dict]:
    """Return the knowledge-base entries hidden from this task, with the fields the agent sees."""
    ids = {
        ambiguity["deleted_knowledge"]
        for ambiguity in task.get("knowledge_ambiguity", [])
        if ambiguity.get("deleted_knowledge") is not None
    }
    if withheld is not None:
        ids.discard(withheld.get("deleted_knowledge"))
    path = database_files(task, data_dir)["knowledge"]
    entries = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("id") in ids:
                entries.append({k: entry[k] for k in KNOWLEDGE_VISIBLE_FIELDS if k in entry})
    return entries


def ambiguity_pair(item: dict) -> tuple[str, str]:
    """Return an ambiguity's term and resolving SQL snippet, stripped of surrounding space."""
    return (item.get("term", "").strip(), item.get("sql_snippet", "").strip())


def clarifications(task: dict, withheld: dict | None = None) -> list[tuple[str, str]]:
    """Return each annotated ambiguity's term and the SQL snippet that resolves it.

    A withheld ambiguity is left out wherever its term and snippet appear, since the same pair
    is often annotated under two kinds of ambiguity.
    """
    skip = ambiguity_pair(withheld) if withheld is not None else None
    ambiguity = task.get("user_query_ambiguity") or {}
    annotated = [
        *ambiguity.get("critical_ambiguity", []),
        *ambiguity.get("non_critical_ambiguity", []),
        *task.get("knowledge_ambiguity", []),
    ]
    pairs = []
    for item in annotated:
        pair = ambiguity_pair(item)
        # A knowledge ambiguity often repeats a query ambiguity's snippet under another name
        if all(pair) and pair not in pairs and pair != skip:
            pairs.append(pair)
    return pairs


def hidden_facts(task: dict, data_dir: Path, withheld: dict | None = None) -> str:
    """Return the oracle section, with the user's clarifications and deleted knowledge entries.

    A withheld ambiguity's clarification and deleted knowledge entry are left out, so the
    prompt holds every hidden fact but that one.
    """
    lines = [
        "## Clarifications from the user",
        "The user has already answered these questions about the request. Follow them exactly.",
    ]
    lines += [
        f'- By "{term}" the user means: {snippet}'
        for term, snippet in clarifications(task, withheld)
    ]
    entries = deleted_knowledge(task, data_dir, withheld)
    if entries:
        lines += ["", "## Additional knowledge", json.dumps(entries, indent=2)]
    return "\n".join(lines)


def build_messages(
    task: dict,
    data_dir: Path,
    oracle: bool = False,
    column_meanings: bool = False,
    withheld: dict | None = None,
) -> list[dict]:
    """Return the chat messages for one task, with the question last.

    The long, shared parts come first, so consecutive tasks on one database start with the same
    text, which local servers can reuse from their prompt cache.
    """
    parts = [public_context(task, data_dir, column_meanings)]
    if oracle:
        parts.append(hidden_facts(task, data_dir, withheld))
    parts.append(f"## Question\n{task['amb_user_query']}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
