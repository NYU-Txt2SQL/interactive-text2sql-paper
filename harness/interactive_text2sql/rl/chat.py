"""The reply limits and chat messages shared by mini-interact training and evaluation."""

STOP = "Observation:"
ACTION_CLOSE = "</action>"
# Generation stops at either marker, as the batch runner's stop sequences do
STOPS = [ACTION_CLOSE, STOP]


def reply_end(text: str) -> int:
    """Return where a reply ends: just after its first closing action tag, or at the marker.

    The 9B often keeps writing further actions after its first one, so the reply the harness acts
    on, and the text a policy is trained on, ends with the first finished action.
    """
    ends = []
    tag = text.find(ACTION_CLOSE)
    if tag >= 0:
        ends.append(tag + len(ACTION_CLOSE))
    marker = text.find(STOP)
    if marker >= 0:
        ends.append(marker)
    return min(ends) if ends else len(text)


def turn_messages(prompt: str) -> list[dict[str, str]]:
    """Return the chat the runner sends for one turn: the rebuilt prompt as the only user message.

    The batch runner and the SFT examples send every turn this way, so training does too.
    """
    return [{"role": "user", "content": prompt}]
