"""Hold the chat-template settings every locally served agent model receives.

Qwen3.5 thinks out loud by default, which spends far more tokens and accepts no fixed temperature,
so the team runs it with thinking off. LOCAL_CHAT_TEMPLATE_KWARGS, a JSON object, is merged over
these defaults, so '{"enable_thinking": true}' turns thinking back on for an experiment.
"""

import json
import os

DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def chat_template_kwargs() -> dict:
    """Return the chat-template settings for a local model, the defaults with any overrides."""
    overrides = json.loads(os.getenv("LOCAL_CHAT_TEMPLATE_KWARGS") or "{}")
    if not isinstance(overrides, dict):
        raise ValueError("LOCAL_CHAT_TEMPLATE_KWARGS must be a JSON object")
    return {**DEFAULT_CHAT_TEMPLATE_KWARGS, **overrides}
