"""Turn BIRD questions into interactive tasks with a knowledge base and facts to ask for.

Each BIRD example pairs a question with an evidence string, the hints a person would know, such as
"adults refers to age > 18". The generator splits evidence that bundles several hints into one
fact per hint and gives each database a knowledge base in mini-interact's `<db>_kb.jsonl` format,
with one entry per distinct hint across that database's questions in the set being built. Of a
task's named hints, those whose term the question uses, one is its hidden fact, picked by a hash
of the task's number, because mini-interact usually hides about one fact per task and hiding every
named hint would teach a policy to ask whenever a hint's word appears. The hidden fact is deleted
from the task's view of the knowledge base, as mini-interact deletes the knowledge a task depends
on, and the simulated user holds it, so the budget counts it. The task's other hints stay in the
knowledge base for the agent to look up. A hidden hint is hidden in every form, so entries that
state the same fact under another wording are deleted too, and when that takes another of the
task's own hints, the user holds that hint as well.
About a fifth of the tasks are controls with nothing to ask: their evidence stays in the question,
or they never had any, which teaches a policy when not to ask. Tasks use mini-interact's fields,
so the harness, the budget formula and the simulators read them the same way.

Usage, from the repo root:
    uv run python -m interactive_text2sql.bird_tasks build data/bird/train/train.json \\
        data/bird/train/bird_train_tasks.jsonl \\
        --subset data/bird/train/source/bird23_train_filtered/train_filtered.jsonl
    uv run python -m interactive_text2sql.bird_tasks sample data/bird/train/bird_train_tasks.jsonl
    uv run python -m interactive_text2sql.bird_tasks build \\
        data/bird/dev/source/dev_20251106/dev_20251106.json data/bird/dev/bird_dev_tasks.jsonl \\
        --prefix bird_dev

`--subset` keeps only the questions of a BIRD release that lists a subset, such as the filtered
training set, with that release's text, while each task keeps its number in the full file.

`build` writes each database's knowledge base to `<db>/<db>_kb.jsonl` beside the task file, where
the runner reads it, so a sample of a built set is drawn from its task file and never rebuilt into
the same folder, which would renumber the knowledge base.

`prune` removes from a built task file the references slower than the grader's 60 s limit and,
with `--training`, the tasks on databases whose schema alone exceeds the agent's context:
    uv run python -m interactive_text2sql.bird_tasks prune data/bird/train/bird_train_tasks.jsonl \\
        --training
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

CONTROL_SHARE = 0.2
SEED = "bird-train-h1"
SAMPLE_SIZE = 20
FACT_TYPE = "evidence_fact"
KNOWLEDGE_TYPE = "evidence_hint"
# "X refers to Y" is BIRD's usual form; the term is what a user's question would name
TERM_PATTERN = re.compile(
    r"^(?P<term>.+?)\s+(?:refers? to|means|stands for|indicates|is (?:the|a|an))\s+"
    r"(?P<value>.+)$",
    re.IGNORECASE | re.DOTALL,
)
# Some BIRD hints use the full-width semicolon, so it separates facts too
SEPARATORS = ";\n；"
SQL_LIKE = re.compile(r"[=<>()]|\b(?:select|count|sum|avg|max|min)\b", re.IGNORECASE)
WORD = re.compile(r"[a-z0-9]+")
# A SQL side with a condition states a value mapping, where a bare column is shared by many hints
CONDITION = re.compile(r"[=<>]|\b(?:like|between|in)\b", re.IGNORECASE)
PUNCTUATION = re.compile(r"([^a-z0-9_\s])")
# References that exceed the grader's 60 s limit on their own
SLOW_REFERENCES = {"bird_dev_701", "bird_dev_1131", "bird_train_6759", "bird_train_8190"}
# get_schema() returns 57k to 68k tokens on these, past the 9B's 32,768-token context, so every
# task on them fails before the agent acts; they stay in dev, where evaluation reports them
OVERSIZED_DATABASES = {"works_cycles", "movie_3"}


def split_facts(evidence: str) -> list[str]:
    """Return the separate hints in an evidence string, splitting on semicolons outside quotes.

    A quote character counts only when the evidence holds an even number of them, so a stray
    apostrophe cannot hide every later semicolon.
    """
    evidence = evidence or ""
    paired = {q for q in "'\"`" if evidence.count(q) % 2 == 0}
    facts, current, quote = [], [], None
    for char in evidence:
        if quote:
            quote = None if char == quote else quote
        elif char in paired:
            quote = char
        elif char in SEPARATORS:
            facts.append("".join(current))
            current = []
            continue
        current.append(char)
    facts.append("".join(current))
    seen, unique = set(), []
    for fact in (" ".join(f.split()).strip(" .,") for f in facts):
        if fact and fact.lower() not in seen:
            seen.add(fact.lower())
            unique.append(fact)
    return unique


def fact_entry(fact: str, question: str = "") -> dict:
    """Return one hidden fact in mini-interact's ambiguity shape, with the term the user names.

    When a hint is written backwards, as in "stars = 5 means great experience", the plain-language
    side becomes the term. term_in_question marks whether the question uses the term's words, since
    some BIRD evidence carries hints the question never needs.
    """
    match = TERM_PATTERN.match(fact)
    term = match.group("term").strip() if match else fact
    snippet = match.group("value").strip() if match else fact
    if match and SQL_LIKE.search(term) and not SQL_LIKE.search(snippet):
        term, snippet = snippet, term
    words = set(WORD.findall(term.lower()))
    return {
        "term": term,
        "sql_snippet": snippet,
        "fact": fact,
        "is_mask": False,
        "type": FACT_TYPE,
        "term_in_question": bool(words) and words <= set(WORD.findall(question.lower())),
    }


def normalized(text: str) -> str:
    """Return a text's lower-case words joined by single spaces, for comparing terms."""
    return " ".join(WORD.findall(text.lower()))


def spaced(text: str) -> str:
    """Return a text in lower case with one space around each punctuation mark and word, padded.

    BIRD writes the same SQL with and without spaces, as "rating_score=5" and "rating_score = 5",
    and the padding lets a search for " x = 1 " match only whole words.
    """
    words = PUNCTUATION.sub(r" \1 ", text.casefold()).split()
    return f" {' '.join(words)} "


def signature(fact: str) -> tuple[str, str, str]:
    """Return what two hints are compared on: the term, the SQL side if it holds a condition, and
    the text, with punctuation kept in the last two because it carries the values."""
    parsed = fact_entry(fact)
    snippet = parsed["sql_snippet"]
    condition = spaced(snippet) if CONDITION.search(snippet) else ""
    return normalized(parsed["term"]), condition, spaced(fact)


class KnowledgeBase:
    """Hold one database's knowledge entries built from BIRD hints and find those stating a fact."""

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self._ids: dict[str, int] = {}
        self._names: set[str] = set()
        self._signatures: list[tuple[str, str, str]] = []

    def add(self, fact: str) -> int:
        """Add a hint unless the base already holds the same text, and return its entry's id."""
        key = fact.casefold()
        if key in self._ids:
            return self._ids[key]
        parsed = fact_entry(fact)
        # The runner keys entries by name, so a second hint for the same term gets a numbered name
        name, number = parsed["term"], 2
        while name.casefold() in self._names:
            name, number = f"{parsed['term']} ({number})", number + 1
        self._names.add(name.casefold())
        entry_id = len(self.entries)
        self.entries.append(
            {
                "id": entry_id,
                "knowledge": name,
                "description": fact,
                "definition": parsed["sql_snippet"],
                "type": KNOWLEDGE_TYPE,
                "children_knowledge": -1,
            }
        )
        self._ids[key] = entry_id
        self._signatures.append(signature(fact))
        return entry_id

    def id_of(self, fact: str) -> int:
        """Return the id of the entry holding a hint's text."""
        return self._ids[fact.casefold()]

    def same_fact_ids(self, fact: str) -> list[int]:
        """Return the ids of the entries that state a hint, the hint's own entry first.

        An entry states the hint when it names the same term, contains the hint's SQL condition
        or contains the hint's whole text, because another wording of a hidden fact, or a formula
        built on its condition, would show the agent that fact without asking.
        """
        own = self.id_of(fact)
        term, condition, text = self._signatures[own]
        related = [
            entry_id
            for entry_id, (other_term, _, other_text) in enumerate(self._signatures)
            if entry_id != own
            and (
                (term and other_term == term)
                or (condition and condition in other_text)
                or (text.strip() and text in other_text)
            )
        ]
        return [own, *related]


def knowledge_bases(examples: list[dict]) -> dict[str, KnowledgeBase]:
    """Return each database's knowledge base, with one entry per distinct hint in its questions."""
    bases: dict[str, KnowledgeBase] = {}
    for example in examples:
        base = bases.setdefault(example["db_id"], KnowledgeBase())
        for fact in split_facts(example.get("evidence", "")):
            base.add(fact)
    return bases


def is_control(index: int, facts: list[str], share: float = CONTROL_SHARE) -> bool:
    """Return whether a task is a control, picking the same tasks on every machine.

    Questions without evidence are always controls. The rest of the share is drawn by a hash of
    the task index, so the choice never depends on file order or the Python version.
    """
    if not facts:
        return True
    digest = hashlib.sha256(f"{SEED}:{index}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < share


def hidden_choice(index: int, count: int) -> int:
    """Return which of a task's named hints it hides, picking the same one on every machine."""
    digest = hashlib.sha256(f"{SEED}:hide:{index}".encode()).hexdigest()
    return int(digest[:8], 16) % count


def build_task(
    index: int,
    example: dict,
    control: bool,
    prefix: str = "bird_train",
    knowledge: KnowledgeBase | None = None,
) -> dict:
    """Return one task in mini-interact's format from a BIRD example.

    `knowledge` is the database's knowledge base built from the whole set, and without one the
    task gets a base built from its own hints.
    """
    facts = split_facts(example.get("evidence", ""))
    if knowledge is None:
        knowledge = knowledge_bases([example])[example["db_id"]]
    question = " ".join(example["question"].split())
    if control and facts:
        # A control states its evidence up front, so the agent has nothing left to ask
        question = f"{question} (Note: {'; '.join(facts)}.)"
    entries = [] if control else [fact_entry(fact, question) for fact in facts]
    named = [entry for entry in entries if entry["term_in_question"]]
    hidden, deleted = [], set()
    if named:
        queue = [named[hidden_choice(index, len(named))]]
        while queue:
            entry = queue.pop(0)
            own, *related = knowledge.same_fact_ids(entry["fact"])
            hidden.append({**entry, "deleted_knowledge": own, "deleted_related": related})
            deleted.update([own, *related])
            # Hiding a fact also hides every entry that restates it, which can take another of the
            # task's own hints; the user then holds that hint too, so the agent can still ask for it
            held = {e["fact"] for e in hidden} | {e["fact"] for e in queue}
            queue += [
                e
                for e in entries
                if e["fact"] not in held and knowledge.id_of(e["fact"]) in deleted
            ]
    visible = [knowledge.id_of(fact) for fact in facts if knowledge.id_of(fact) not in deleted]
    sql = example["SQL"].strip()
    return {
        "instance_id": f"{prefix}_{index}",
        "selected_database": example["db_id"],
        "amb_user_query": question,
        "user_query_ambiguity": {"critical_ambiguity": [], "non_critical_ambiguity": []},
        "knowledge_ambiguity": hidden,
        "visible_knowledge": list(dict.fromkeys(visible)),
        "sol_sql": [sql],
        "external_knowledge": [],
        "test_cases": [],
        "category": "Query",
        "high_level": False,
        "conditions": {"decimal": 2, "distinct": False, "order": "order by" in sql.lower()},
        "preprocess_sql": [],
        "clean_up_sqls": [],
        "control": control,
        "source": {"dataset": prefix, "index": index, "evidence": example.get("evidence", "")},
    }


def build_tasks(
    examples: list[dict],
    share: float = CONTROL_SHARE,
    prefix: str = "bird_train",
    indices: list[int] | None = None,
    bases: dict[str, KnowledgeBase] | None = None,
):
    """Return the tasks for a list of BIRD examples, in the original order.

    Questions without evidence already count as controls, so only enough of the others are drawn
    to bring the total to the target share. `indices` gives each example's number in the full
    file when the examples are a subset, so a task keeps its number and its control draw. The
    knowledge bases are built from the examples when not given.
    """
    indices = list(range(len(examples))) if indices is None else indices
    bases = knowledge_bases(examples) if bases is None else bases
    facts = [split_facts(example.get("evidence", "")) for example in examples]
    empty = sum(not f for f in facts)
    with_evidence = len(examples) - empty
    draw = max(0.0, (share * len(examples) - empty) / with_evidence) if with_evidence else 0.0
    return [
        build_task(index, example, is_control(index, fact, draw), prefix, bases[example["db_id"]])
        for index, example, fact in zip(indices, examples, facts, strict=True)
    ]


def subset_indices(full: list[dict], subset: list[dict]) -> list[int]:
    """Return each subset example's number in the full file.

    A question is matched on its database and words, and then on its evidence and SQL when the
    full file asks it more than once. An example is never matched twice, and one with no match
    stops the build, since its number would be made up.
    """

    def key(example: dict) -> tuple[str, str]:
        return example["db_id"], " ".join(example["question"].split())

    def same(a: dict, b: dict) -> bool:
        return all(
            (a.get(k) or "").strip() == (b.get(k) or "").strip() for k in ("evidence", "SQL")
        )

    candidates: dict[tuple[str, str], list[int]] = {}
    for index, example in enumerate(full):
        candidates.setdefault(key(example), []).append(index)
    used: set[int] = set()
    indices = []
    for position, example in enumerate(subset):
        free = [i for i in candidates.get(key(example), []) if i not in used]
        exact = [i for i in free if same(full[i], example)]
        if not (exact or free):
            raise ValueError(
                f"Line {position + 1} of the subset matches no question in the full file"
            )
        index = (exact or free)[0]
        used.add(index)
        indices.append(index)
    return indices


def summary(tasks: list[dict], bases: dict[str, KnowledgeBase] | None = None) -> dict:
    """Return counts that show whether the task set and its knowledge bases look right.

    A task with nothing hidden has nothing to ask, so `nothing_hidden` counts the drawn controls
    and the tasks none of whose hints the question names.
    """
    facts = Counter(len(t["knowledge_ambiguity"]) for t in tasks)
    controls = sum(t["control"] for t in tasks)
    nothing_hidden = facts.get(0, 0)
    entries = [e for t in tasks for e in t["knowledge_ambiguity"]]
    result = {
        "tasks": len(tasks),
        "databases": len({t["selected_database"] for t in tasks}),
        "controls": controls,
        "control_share": round(controls / len(tasks), 3) if tasks else 0.0,
        "nothing_hidden": nothing_hidden,
        "nothing_hidden_share": round(nothing_hidden / len(tasks), 3) if tasks else 0.0,
        "hidden_facts": len(entries),
        "related_entries_hidden": sum(len(e["deleted_related"]) for e in entries),
        "visible_task_hints": sum(len(t["visible_knowledge"]) for t in tasks),
        "hidden_facts_per_task": dict(sorted(facts.items())),
    }
    if bases:
        sizes = sorted(len(base.entries) for base in bases.values())
        result["knowledge_entries"] = {
            "total": sum(sizes),
            "min": sizes[0],
            "median": sizes[len(sizes) // 2],
            "max": sizes[-1],
        }
    return result


def show(task: dict) -> str:
    """Return a task as readable text for the printed sample."""
    lines = [
        f"{task['instance_id']}  [{task['selected_database']}]"
        + ("  CONTROL: nothing to ask" if task["control"] else ""),
        f"  Agent sees: {task['amb_user_query']}",
    ]
    for entry in task["knowledge_ambiguity"]:
        lines.append(f"  Hidden fact: {entry['term']!r} -> {entry['sql_snippet']}")
    if task["visible_knowledge"]:
        lines.append(f"  Hints in the knowledge base: {len(task['visible_knowledge'])}")
    lines.append(f"  Gold SQL:   {task['sol_sql'][0][:160]}")
    return "\n".join(lines)


def sample(tasks: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """Return a fixed spread of tasks, about a fifth of them controls, for checking by eye."""

    def rank(task: dict) -> bytes:
        return hashlib.sha256(f"{SEED}:{task['instance_id']}".encode()).digest()

    ranked = sorted(tasks, key=rank)
    controls = [t for t in ranked if t["control"]][: max(1, round(size * CONTROL_SHARE))]
    others = [t for t in ranked if not t["control"]][: size - len(controls)]
    return sorted(controls + others, key=lambda t: t["source"]["index"])


def read_jsonl(path: Path) -> list[dict]:
    """Return the records in a JSON Lines file."""
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def read_subset(path: Path) -> list[dict]:
    """Return the examples of a subset release, given as a JSON list or as JSON Lines."""
    text = path.read_text()
    return json.loads(text) if text.lstrip().startswith("[") else read_jsonl(path)


def prune(tasks: list[dict], training: bool = False) -> list[dict]:
    """Return the tasks without the slow references and, for training, the oversized databases."""
    dropped = OVERSIZED_DATABASES if training else set()
    return [
        t
        for t in tasks
        if t["instance_id"] not in SLOW_REFERENCES and t["selected_database"] not in dropped
    ]


def write_knowledge(bases: dict[str, KnowledgeBase], root: Path) -> None:
    """Write each database's knowledge base to `<root>/<db>/<db>_kb.jsonl`."""
    for db, base in bases.items():
        folder = root / db
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"{db}_kb.jsonl").open("w", encoding="utf-8") as file:
            for entry in base.entries:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> int:
    """Build the task file or print a sample of it, and return the exit code."""
    options = {"--prefix": "bird_train", "--subset": None}
    while len(argv) >= 5 and argv[0] == "build" and argv[-2] in options:
        options[argv[-2]], argv = argv[-1], argv[:-2]
    prefix = options["--prefix"]
    if len(argv) == 3 and argv[0] == "build":
        examples = json.loads(Path(argv[1]).read_text())
        indices = None
        if options["--subset"]:
            subset = read_subset(Path(options["--subset"]))
            indices = subset_indices(examples, subset)
            order = sorted(range(len(subset)), key=indices.__getitem__)
            examples, indices = [subset[i] for i in order], [indices[i] for i in order]
        bases = knowledge_bases(examples)
        tasks = build_tasks(examples, prefix=prefix, indices=indices, bases=bases)
        out = Path(argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as file:
            for task in tasks:
                file.write(json.dumps(task, ensure_ascii=False) + "\n")
        write_knowledge(bases, out.parent)
        print(json.dumps(summary(tasks, bases), indent=2))
        print(f"Wrote {len(tasks)} tasks to {out} and {len(bases)} knowledge bases beside it")
    elif len(argv) in (2, 3) and argv[0] == "prune" and argv[2:] in ([], ["--training"]):
        path = Path(argv[1])
        tasks = read_jsonl(path)
        kept = prune(tasks, training=argv[2:] == ["--training"])
        with path.open("w") as file:
            for task in kept:
                file.write(json.dumps(task, ensure_ascii=False) + "\n")
        print(f"Removed {len(tasks) - len(kept)} of {len(tasks)} tasks from {path}")
    elif len(argv) == 2 and argv[0] == "sample":
        for task in sample(read_jsonl(Path(argv[1]))):
            print(show(task) + "\n")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
