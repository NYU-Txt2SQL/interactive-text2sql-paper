"""Extract the SQL query from a model's reply."""

import re

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCE = re.compile(r"```[ \t]*([A-Za-z]*)[^\n]*\n(.*?)(?:```|$)", re.DOTALL)
QUERY_START = re.compile(r"\b(WITH|SELECT)\b", re.IGNORECASE)


def extract_sql(reply: str | None) -> str | None:
    """Return the query in a reply, or None when it holds no SQL.

    The last ```sql block wins, because models often show a draft before the final query. A reply
    without a block falls back to any code block, then to the text from the first SELECT or WITH.
    """
    if not reply:
        return None
    # Reasoning models think aloud first, and their drafts must not be mistaken for the answer
    text = THINKING.sub("", reply)
    blocks = FENCE.findall(text)
    sql_blocks = [body for language, body in blocks if language.lower() in ("sql", "sqlite")]
    for candidates in (sql_blocks, [body for _, body in blocks]):
        for body in reversed(candidates):
            if body.strip():
                return body.strip()
    match = QUERY_START.search(text)
    if match:
        return text[match.start() :].strip() or None
    return None
