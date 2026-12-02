"""Build a toy interactive task that exercises all nine agent actions.

Benchmark tasks need the answer key and a language-model user, so they cannot check the training
loop in CI or before a GPU job. This task has the files and fields of a mini-interact task, a user
whose answers are scripted, and a list of agent replies that calls every action once, breaks the
format once and overspends on the final submission. Nothing here comes from the benchmark.

Usage, from the repo root:
    uv run python -m interactive_text2sql.rl.toy data/toy-interact
With the training environment's Python, the same command also writes train.parquet for verl.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

DATABASE = "toy_shop"
TASKS_FILE = "toy_interact.jsonl"
UNKNOWN_QUESTION = "I am not sure which part of my question you mean."

TABLES = """CREATE TABLE customers (
customer_id INTEGER PRIMARY KEY,
name TEXT NOT NULL,
tier TEXT NOT NULL
);
CREATE TABLE orders (
order_id INTEGER PRIMARY KEY,
customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
amount REAL NOT NULL,
placed_on TEXT NOT NULL
);"""
CUSTOMERS = [(1, "Ada", "gold"), (2, "Ben", "silver"), (3, "Cleo", "gold"), (4, "Dev", "gold")]
ORDERS = [
    (1, 1, 250.0, "2025-02-10"),
    (2, 1, 40.0, "2025-03-01"),
    (3, 2, 300.0, "2025-01-15"),
    (4, 3, 500.0, "2023-11-20"),
    (5, 4, 80.0, "2025-02-01"),
    (6, 4, 120.0, "2025-03-05"),
]
COLUMN_MEANINGS = {
    f"{DATABASE}|customers|customer_id": "Unique id of the customer.",
    f"{DATABASE}|customers|name": "First name of the customer.",
    f"{DATABASE}|customers|tier": "Membership tier, one of 'gold' and 'silver'.",
    f"{DATABASE}|orders|order_id": "Unique id of the order.",
    f"{DATABASE}|orders|customer_id": "The customer who placed the order.",
    f"{DATABASE}|orders|amount": "Order total in dollars.",
    f"{DATABASE}|orders|placed_on": "Date the order was placed, as YYYY-MM-DD.",
}
KNOWLEDGE = [
    {
        "id": 0,
        "knowledge": "Big order",
        "description": "When an order counts as big",
        "definition": "An order whose amount is at least 100 dollars.",
        "type": "value_illustration",
        "children_knowledge": -1,
    },
    {
        "id": 1,
        "knowledge": "Loyal customer",
        "description": "Which customers count as loyal",
        "definition": "A customer in the gold tier.",
        "type": "value_illustration",
        "children_knowledge": -1,
    },
]
# The query ends in a number because the action handler strips quotes from both ends of the SQL,
# which would take the closing quote of a final string literal with it
REFERENCE_SQL = (
    "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
    "WHERE c.tier = 'gold' AND o.placed_on >= '2025-01-01' AND o.amount >= 100"
)
# The question hides two facts. One is a knowledge entry removed from what the agent can look up,
# and the other is what the user means by "recently", so both have to be asked for.
TASK = {
    "instance_id": f"{DATABASE}_1",
    "selected_database": DATABASE,
    "amb_user_query": "Which loyal customers placed a big order recently? Give their names.",
    "preprocess_sql": [],
    "clean_up_sqls": [],
    "sol_sql": [REFERENCE_SQL],
    "external_knowledge": [0, 1],
    "test_cases": [],
    "high_level": False,
    "category": "Query",
    "user_query_ambiguity": {
        "critical_ambiguity": [
            {
                "term": "recently",
                "sql_snippet": "o.placed_on >= '2025-01-01'",
                "is_mask": False,
                "type": "semantic_ambiguity",
                "fact": "By recently I mean orders placed in 2025.",
            }
        ],
        "non_critical_ambiguity": [],
    },
    "knowledge_ambiguity": [
        {
            "term": "Loyal customer",
            "sql_snippet": "c.tier = 'gold'",
            "is_mask": True,
            "type": "knowledge_ambiguity",
            "deleted_knowledge": 1,
            "fact": "A loyal customer is one in the gold tier.",
        }
    ],
    "conditions": {"decimal": 2, "distinct": False, "order": False},
}


def reply(thought: str, interaction_object: str, action: str) -> str:
    """Return one agent reply in the format the prompt asks for."""
    return (
        f"<thought>\n{thought}\n</thought>\n"
        f"<interaction_object>\n{interaction_object}\n</interaction_object>\n"
        f"<action>\n{action}\n</action>"
    )


# One reply per turn. Every action is called once, ask twice, and one reply has no action at all.
# With no patience budget the task allows 10, and these replies spend 12.7.
NINE_ACTION_REPLIES = [
    reply("I need the tables first.", "Environment", "get_schema()"),
    reply("What do the columns hold?", "Environment", "get_all_column_meanings()"),
    reply("Check the tier values.", "Environment", "get_column_meaning('customers', 'tier')"),
    reply("Is there knowledge on this?", "Environment", "get_all_external_knowledge_names()"),
    reply("Read the one that matches.", "Environment", "get_knowledge_definition('Big order')"),
    reply("Is loyal defined anywhere?", "Environment", "get_all_knowledge_definitions()"),
    reply("Loyal is not defined.", "User", "ask('What makes someone a loyal customer?')"),
    reply("The period is unclear.", "User", "ask('Which orders count as placed recently?')"),
    "I now know both hidden facts, so I can write the query.",
    reply("Try the query.", "Environment", f'execute("{REFERENCE_SQL}")'),
    reply("The rows look right.", "User", f'submit("{REFERENCE_SQL}")'),
]


def hidden_facts(task: dict) -> list[dict]:
    """Return the ambiguity entries a task hides from the agent."""
    return task["user_query_ambiguity"]["critical_ambiguity"] + task["knowledge_ambiguity"]


def answer(question: str, task: dict) -> str:
    """Return the scripted user's reply, the hidden fact whose term the question names."""
    asked = question.lower()
    for entry in hidden_facts(task):
        if entry["term"].lower() in asked:
            return entry["fact"]
    return UNKNOWN_QUESTION


def build(root: Path) -> Path:
    """Write the toy database, its support files and the task file, and return the task file."""
    folder = root / DATABASE
    folder.mkdir(parents=True, exist_ok=True)
    database = folder / f"{DATABASE}.sqlite"
    database.unlink(missing_ok=True)
    conn = sqlite3.connect(database)
    with conn:
        conn.executescript(TABLES)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    conn.close()
    (folder / f"{DATABASE}_schema.txt").write_text(TABLES + "\n")
    (folder / f"{DATABASE}_column_meaning_base.json").write_text(
        json.dumps(COLUMN_MEANINGS, indent=2) + "\n"
    )
    (folder / f"{DATABASE}_kb.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in KNOWLEDGE)
    )
    tasks = root / TASKS_FILE
    tasks.write_text(json.dumps(TASK) + "\n")
    return tasks


def dataset_rows(root: Path, rows: int, patience: int) -> list[dict]:
    """Return verl dataset rows that each start the toy task from the files under root."""
    from interactive_text2sql.rl.episode import Episode

    prompt = Episode.start(TASK, root, answer, patience).prompt()
    return [
        {
            "data_source": "toy_interact",
            "prompt": [{"role": "user", "content": prompt}],
            # The ledger scores the episode, so this names the task instead of holding an answer
            "reward_model": {"style": "ledger", "ground_truth": TASK["instance_id"]},
            "extra_info": {
                "index": index,
                "task": json.dumps(TASK),
                "data_root": str(root),
                "patience": patience,
            },
        }
        for index in range(rows)
    ]


def main(argv: list[str] | None = None) -> int:
    """Write the toy task files, and the verl dataset when pandas can write parquet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="Folder to write, such as data/toy-interact")
    parser.add_argument("--rows", type=int, default=64, help="Rows in train.parquet")
    parser.add_argument("--patience", type=int, default=0, help="Patience added to the budget")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    print(f"Wrote {build(root)}")
    try:
        import pandas
        import pyarrow  # noqa: F401
    except ImportError:
        print("Skipped train.parquet, which needs the training environment's pandas and pyarrow.")
        return 0
    parquet = root / "train.parquet"
    pandas.DataFrame(dataset_rows(root, args.rows, args.patience)).to_parquet(parquet)
    print(f"Wrote {parquet} with {args.rows} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
