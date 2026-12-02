"""Build the agent's prompt from a task's history and shape what each lookup returns.

Four layouts present the same facts. `transcript` replays every turn in full, as the authors' runner
does. `compact` keeps every turn and thought and shortens the schema and the two bulk lookups.
`trimmed` is `compact` with only the latest thought. `memory` lists each result once, in the order it
was learned, followed by the actions taken and the last turn.
"""

import json
import re
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

CONTEXT_MODES = ("transcript", "compact", "trimmed", "memory")
BULK_LOOKUPS = {
    "get_schema()": "Schema",
    "get_all_column_meanings()": "All column meanings",
    "get_all_knowledge_definitions()": "All knowledge definitions",
}
KNOWLEDGE_NOT_FOUND = "Knowledge not found or not accessible."
NO_DEFINITION = "No definition is available to you for the knowledge name"
REPEATED_ACTION = (
    "You already ran this exact action earlier in this task, and running it again returns the same "
    "result. That result is shown above."
)
COLUMN_MEANING_NOT_FOUND = "Column meaning not found"
PLAN_LINE = re.compile(r"^\s*Plan:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
MAX_PLAN_LENGTH = 300
ENVIRONMENT_ACTION_NAMES = frozenset({
    "execute", "get_schema", "get_all_column_meanings", "get_column_meaning",
    "get_all_external_knowledge_names", "get_knowledge_definition", "get_all_knowledge_definitions",
})
MAX_ECHOED_ACTION_LENGTH = 200
BUDGET_NOTE = re.compile(r"\n\n\[SYSTEM NOTE:.*$", re.S)

_sample_rows: Dict[str, Dict[str, Tuple]] = {}


def split_budget_note(observation: str) -> Tuple[str, str]:
    """Split an observation into its result and the budget note the runner appended."""
    match = BUDGET_NOTE.search(observation)
    if not match:
        return observation, ""
    return observation[: match.start()], observation[match.start():]


def action_name(action: str) -> str:
    """Return the name of an action such as `execute` from its call text."""
    return action.split("(", 1)[0].strip() if "(" in action else action.strip()


def unquote(argument: str, sql: bool = False) -> str:
    """Return an action argument without the quotes that wrap it, keeping every quote of its own.

    The wrapper is the run of identical quote characters the argument starts with, and the same
    number is removed from its end when they are there. A quote at the end alone belongs to the
    argument, as in SQL that ends with `= 'Full'`. For SQL, which never starts with a quote, an
    opening wrapper with no closing one is also removed, and so is a final quote that leaves the
    statement with an odd number of them, which is a closing wrapper whose opening one is missing.
    Inside a wrapper, a backslash before the wrapper's own quote character is an escape the agent
    wrote to keep the string whole, so the backslash is removed. An argument that opens with a
    wrapper and ends with a quote is read as wrapped, which is wrong only for SQL that has an
    opening wrapper, no closing one and a quoted value at its very end.
    """
    text = argument.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        opening = len(text) - len(text.lstrip(quote))
        closing = len(text) - len(text.rstrip(quote))
        if opening == len(text):
            # Nothing but quotes, so an even run is an empty wrapped string
            text = "" if opening % 2 == 0 else text
        else:
            shared = min(opening, closing)
            if shared:
                text = text[shared:len(text) - shared].replace("\\" + quote, quote)
            elif sql:
                text = text[opening:].replace("\\" + quote, quote)
    if sql and text[-1:] in ("'", '"') and text.count(text[-1]) % 2 == 1:
        text = text[:-1]
    return text.strip() if sql else text


def action_argument(action: str) -> str:
    """Return the text between an action's parentheses."""
    match = re.search(r"\((.*)\)", action, re.S)
    return match.group(1).strip() if match else ""


def no_definition_note(knowledge_name: str, costs: Mapping[str, float]) -> str:
    """Return what the agent is told when a knowledge name has no definition it can read.

    The same note covers a misspelled name and a definition the task withholds, and it lists the
    agent's options without choosing one, because whether to ask the user is what the project measures.
    """
    return (
        f"{NO_DEFINITION} '{knowledge_name}'. Repeating this lookup returns this same result. "
        "Your options, each charged to your budget: "
        f"get_all_external_knowledge_names() to check the spelling of the name ({costs['get_all_external_knowledge_names']}); "
        f"look for the meaning in get_schema() ({costs['get_schema']}), "
        f"get_column_meaning(table_name, column_name) ({costs['get_column_meaning']}), "
        f"get_all_column_meanings() ({costs['get_all_column_meanings']}) "
        f"or an execute(sql) query ({costs['execute']}); "
        f"or ask(question) to ask the user ({costs['ask']}). "
        "Weigh these against your remaining budget."
    )


def earlier_identical_action(history: List[Dict[str, Any]], action: str) -> Optional[Dict[str, Any]]:
    """Return the first earlier turn that ran this exact Environment action, or None."""
    wanted = action.strip()
    for turn in history:
        if (
            turn.get("interaction_object") == "Environment"
            and turn.get("action", "").strip() == wanted
            and "repeat_of" not in turn
        ):
            return turn
    return None


def repeated_observation(earlier: Dict[str, Any]) -> str:
    """Return the observation for an action that repeats an earlier turn, without running it again."""
    result, _ = split_budget_note(earlier["observation"])
    # A failed lookup or an error is short and is not kept in the memory layout, so it is shown again
    if result.startswith(NO_DEFINITION) or result.startswith("Error"):
        return result
    return REPEATED_ACTION


def echo_action(action: str) -> str:
    """Return an action for an error message, cut to a length that cannot flood the context."""
    if len(action) <= MAX_ECHOED_ACTION_LENGTH:
        return action
    return f"{action[:MAX_ECHOED_ACTION_LENGTH]}... ({len(action)} characters in all)"


def missing_action_error(cut: bool, token_limit: int, cost: float) -> str:
    """Return the error for a reply with no finished action, saying whether it reached the limit."""
    reason = (
        f"Your reply reached the {token_limit}-token limit before any <action>, so nothing was done. "
        "Write a shorter thought and end your reply with"
        if cut else
        "Your reply had no <action>...</action>, so nothing was done. End your reply with"
    )
    return (
        f"Error: {reason} <interaction_object>...</interaction_object><action>...</action>. "
        f"A format error costs {cost}."
    )


def environment_observation(
    history: List[Dict[str, Any]], action: str, execute: Callable[[str], str],
    costs: Mapping[str, float], mode: str = "transcript", db_path: Optional[str] = None,
) -> Tuple[str, Optional[int]]:
    """Return what the agent is shown for an Environment action and the turn it repeats, if any.

    `history` is the task's earlier turns, each with `turn`, `interaction_object`, `action` and
    `observation`, and `execute` runs the action and returns the raw result. An action identical to
    an earlier one is not run again, a knowledge name with no readable definition gets the options
    note, and other results are shaped for the layout. Any loop that keeps such a history can call
    this, whatever form its prompt takes.
    """
    name = action_name(action)
    if name in ENVIRONMENT_ACTION_NAMES:
        earlier = earlier_identical_action(history, action)
        if earlier is not None:
            return repeated_observation(earlier), earlier["turn"]
    observation = execute(action)
    observation = observation if isinstance(observation, str) else str(observation)
    if name == "get_knowledge_definition" and observation == KNOWLEDGE_NOT_FOUND:
        return no_definition_note(unquote(action_argument(action)), costs), None
    return present_observation(action, observation, mode, db_path), None


def _read_only(db_path: str) -> sqlite3.Connection:
    """Open a database for reading, also when it is in WAL mode in a folder that cannot be written."""
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        return connection
    except sqlite3.OperationalError:
        # A WAL-mode database needs side files beside it unless it is opened as immutable
        return sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)


def sample_rows(db_path: str) -> Dict[str, Tuple]:
    """Return the first row of every table in a SQLite database, keyed by lowercase table name."""
    if db_path not in _sample_rows:
        rows: Dict[str, Tuple] = {}
        connection = _read_only(db_path)
        try:
            tables = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            for (table,) in tables:
                row = connection.execute(f'SELECT * FROM "{table}" LIMIT 1').fetchone()
                if row is not None:
                    rows[table.lower()] = row
        finally:
            connection.close()
        _sample_rows[db_path] = rows
    return _sample_rows[db_path]


def schema_from_database(db_path: str) -> Optional[str]:
    """Return the compact schema listing read from the database itself, or None if it cannot be read.

    It serves schema files the text parser does not fully understand, such as CREATE statements
    written on one line or with backquoted names, so that no table is ever left out of the listing.
    """
    try:
        connection = _read_only(db_path)
    except sqlite3.Error:
        return None
    try:
        names = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        )]
        tables, foreign_keys = [], []
        for table in names:
            columns = []
            for _, column, declared, _, _, primary in connection.execute(f'PRAGMA table_info("{table}")'):
                column_type = re.sub(r"\(.*?\)", "", declared or "").strip().lower()
                columns.append(f"{column} {column_type}".strip() + (" PK" if primary else ""))
            tables.append(f"{table}({', '.join(columns)})")
            row = connection.execute(f'SELECT * FROM "{table}" LIMIT 1').fetchone()
            if row is not None:
                tables.append("  row: " + " | ".join(_sample_cell(value) for value in row))
            for key in connection.execute(f'PRAGMA foreign_key_list("{table}")'):
                foreign_keys.append(f"{table}.{key[3]} -> {key[2]}.{key[4] or key[3]}")
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    return _schema_listing(tables, foreign_keys) if tables else None


def _sample_cell(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return str(value).strip()


def _schema_listing(tables: List[str], foreign_keys: List[str]) -> str:
    listing = (
        "Tables as name(column type, ...), where PK marks the primary key, each with one sample row:\n"
        + "\n".join(tables)
    )
    if foreign_keys:
        listing += "\nForeign keys:\n" + "\n".join(foreign_keys)
    return listing


def compact_schema(schema_text: str, rows: Optional[Mapping[str, Tuple]] = None) -> str:
    """Return a schema file as one line per table with every column, type and key, plus one sample row.

    Column widths and NULL markers are dropped. The sample row keeps the keys of JSON stored in text
    columns visible, which appear nowhere else in the schema. Padding around a value is removed. The
    text is returned unchanged unless every CREATE TABLE statement in it is understood, so a table is
    never left out.
    """
    tables, foreign_keys, parsed = [], [], 0
    for block in re.split(r"(?=CREATE TABLE)", schema_text):
        match = re.match(r'CREATE TABLE "?(\w+)"?\s*\((.*?)\n\);', block, re.S)
        if not match:
            continue
        table, body = match.group(1), match.group(2)
        primary = re.search(r"PRIMARY KEY \((.*?)\)", body)
        primary_keys = {c.strip().strip('"') for c in primary.group(1).split(",")} if primary else set()
        columns = []
        for line in body.split("\n"):
            line = line.strip().rstrip(",")
            if not line or line.startswith("PRIMARY KEY"):
                continue
            foreign = re.match(r"FOREIGN KEY \((.*?)\) REFERENCES (\w+)\((.*?)\)", line)
            if foreign:
                foreign_keys.append(f"{table}.{foreign.group(1)} -> {foreign.group(2)}.{foreign.group(3)}")
                continue
            parts = line.split()
            column = parts[0].strip('"')
            column_type = re.sub(r"\(.*?\)", "", parts[1]).lower() if len(parts) > 1 else ""
            columns.append(f"{column} {column_type}".strip() + (" PK" if column in primary_keys else ""))
        tables.append(f"{table}({', '.join(columns)})")
        parsed += 1
        row = (rows or {}).get(table.lower())
        if row is not None:
            tables.append("  row: " + " | ".join(_sample_cell(value) for value in row))
    if not parsed or parsed != len(re.findall(r"CREATE TABLE", schema_text, re.IGNORECASE)):
        return schema_text
    return _schema_listing(tables, foreign_keys)


def compact_json(observation: str) -> str:
    """Return a bulk lookup's indented JSON as one line per entry, or the text unchanged if not JSON."""
    try:
        data = json.loads(observation)
    except ValueError:
        return observation
    if isinstance(data, dict):
        return "\n".join(f"{key.split('|', 1)[-1].replace('|', '.')}: {value}" for key, value in data.items())
    if isinstance(data, list):
        return "\n".join(json.dumps(entry, ensure_ascii=False) for entry in data)
    return observation


def present_observation(action: str, observation: str, mode: str, db_path: Optional[str] = None) -> str:
    """Return a lookup's result in the form the layout shows, compact outside the transcript layout."""
    if mode == "transcript":
        return observation
    action = action.strip()
    if action == "get_schema()":
        rows = None
        if db_path:
            try:
                rows = sample_rows(db_path)
            except sqlite3.Error:
                rows = None
        listing = compact_schema(observation, rows)
        if listing == observation and db_path:
            # The schema file is in a form the text parser does not cover, so read the database
            listing = schema_from_database(db_path) or observation
        return listing
    if action in ("get_all_column_meanings()", "get_all_knowledge_definitions()"):
        return compact_json(observation)
    return observation


def _turn_block(turn: Dict[str, Any], with_thought: bool = True, observation: Optional[str] = None) -> str:
    thought = f"<thought>{turn['thought']}</thought>\n" if with_thought else ""
    shown = turn["observation"] if observation is None else observation
    return (
        f"{thought}<interaction_object>{turn['interaction_object']}</interaction_object>\n"
        f"<action>{turn['action']}</action>\n\nObservation: {shown}\n\n"
    )


def plan_line(thought: str) -> Optional[str]:
    """Return the last line of a thought that starts with `Plan:`, without the label, or None."""
    plans = PLAN_LINE.findall(thought or "")
    if not plans:
        return None
    plan = " ".join(plans[-1].split())
    return plan if len(plan) <= MAX_PLAN_LENGTH else plan[: MAX_PLAN_LENGTH - 3] + "..."


def not_found_entry(turn: Dict[str, Any]) -> Optional[str]:
    """Return a one-line record of a lookup of the agent's that returned nothing, or None.

    It is built only from the agent's action and the result that action returned, so it never says
    more than the agent was already told.
    """
    if "repeat_of" in turn or turn["interaction_object"] != "Environment":
        return None
    action = turn["action"].strip()
    name = action_name(action)
    result, _ = split_budget_note(turn["observation"])
    if name == "get_knowledge_definition" and result.startswith(NO_DEFINITION):
        return f"- knowledge definition {action_argument(action)}: no definition available to you"
    if name == "get_column_meaning" and result.strip() == COLUMN_MEANING_NOT_FOUND:
        return f"- column meaning {action_argument(action)}: not found"
    return None


def memory_entry(turn: Dict[str, Any]) -> Optional[str]:
    """Return the memory entry a turn adds, or None when the turn established nothing new."""
    if "repeat_of" in turn:
        return None
    action = turn["action"].strip()
    name = action_name(action)
    result, _ = split_budget_note(turn["observation"])
    if result.startswith("Error") or result.startswith("[SYSTEM NOTE"):
        return None
    if turn["interaction_object"] == "User":
        if name == "ask":
            return f"## User answer\nQ: {action_argument(action)}\nA: {result}"
        if name == "submit":
            return f"## Submission\n{action}\nResult: {result}"
        return None
    if action in BULK_LOOKUPS:
        return f"## {BULK_LOOKUPS[action]}\n{result}"
    if name == "get_column_meaning":
        return f"## Column meaning {action_argument(action)}\n{result}"
    if name == "get_all_external_knowledge_names":
        return f"## Knowledge names\n{result}"
    if name == "get_knowledge_definition":
        if result.startswith(NO_DEFINITION):
            result = "No definition is available to you for this name."
        return f"## Knowledge definition {action_argument(action)}\n{result}"
    if name == "execute":
        return f"## Query\n{action}\nResult: {result}"
    return None


def _memory_prompt(
    first_prompt: str, history: List[Dict[str, Any]], thoughts_kept: int = 1,
    plan: bool = False, gaps: bool = False,
) -> str:
    if not history:
        return first_prompt
    # Entries are only ever appended, so everything before the newest one is identical between turns
    established = [turn for turn in history if not (gaps and not_found_entry(turn))]
    entries = [entry for entry in map(memory_entry, established) if entry]
    prompt = first_prompt + "\n# Memory\n" + "".join(entry + "\n\n" for entry in entries)
    if gaps:
        missing = [entry for entry in map(not_found_entry, history) if entry]
        prompt += "# Looked up and not found\n" + ("\n".join(missing) if missing else "Nothing so far.") + "\n\n"
    actions = []
    for number, turn in enumerate(history, 1):
        text = " ".join(turn["action"].split())
        actions.append(f"{number}. {text if len(text) <= 150 else text[:147] + '...'}")
        noted = plan_line(turn.get("thought", "")) if plan else None
        if noted:
            actions.append(f"   Plan: {noted}")
    heading = "# Last turn" if thoughts_kept == 1 else "# Last turns"
    prompt += "# Actions so far\n" + "\n".join(actions) + f"\n\n{heading}\n"
    for turn in history[-thoughts_kept:]:
        result, note = split_budget_note(turn["observation"])
        if turn["action"].strip() in BULK_LOOKUPS and memory_entry(turn):
            result = f"Added to memory above under {BULK_LOOKUPS[turn['action'].strip()]}."
        prompt += _turn_block(turn, True, result + note)
    return prompt


def build_prompt(
    first_prompt: str, history: List[Dict[str, Any]], mode: str = "transcript", thoughts_kept: int = 1,
    plan: bool = False, gaps: bool = False,
) -> str:
    """Return the agent's prompt for its next turn in the given layout.

    `thoughts_kept` is how many of the latest thoughts the trimmed and memory layouts replay. In the
    memory layout, `plan` lists the plan line of each earlier thought beside its action, and `gaps`
    moves lookups that returned nothing into their own section.
    """
    if mode not in CONTEXT_MODES:
        raise ValueError(f"Unknown context mode: {mode}")
    if mode == "memory":
        return _memory_prompt(first_prompt, history, max(1, thoughts_kept), plan, gaps)
    prompt = first_prompt
    first_kept = len(history) - max(1, thoughts_kept)
    for index, turn in enumerate(history):
        prompt += _turn_block(turn, with_thought=mode != "trimmed" or index >= first_kept)
    return prompt
