"""Call any OpenAI-compatible chat endpoint, such as Ollama, llama.cpp, vLLM or a hosted API.

Every teammate serves models differently, so the endpoint and model come from command-line flags
or environment variables rather than from code.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

# Local servers ignore the key, but the client library refuses an empty one
LOCAL_API_KEY = "local"


@dataclass(frozen=True)
class Endpoint:
    """Hold where to send requests, which model to ask for and the key to use."""

    base_url: str
    model: str
    api_key: str


def load_env_file(path: Path) -> None:
    """Add a .env file's variables to the environment without overriding exported ones."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("'\"")
        if value:
            os.environ.setdefault(key.strip(), value)


def resolve_endpoint(
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    env_file: Path | None = None,
) -> Endpoint:
    """Return the endpoint from flags first, then S0_* variables, then OPENAI_* variables."""
    if env_file is not None:
        load_env_file(env_file)
    if base_url or os.environ.get("S0_BASE_URL"):
        base_url = base_url or os.environ["S0_BASE_URL"]
        # An OpenAI key from .env must not be sent to whatever server S0 is pointed at
        api_key = api_key or os.environ.get("S0_API_KEY") or LOCAL_API_KEY
    else:
        base_url = os.environ.get("OPENAI_BASE_URL")
        api_key = api_key or os.environ.get("OPENAI_API_KEY") or LOCAL_API_KEY
    model = model or os.environ.get("S0_MODEL")
    if not base_url:
        raise ValueError(
            "No model endpoint. Pass --base-url, for example http://localhost:11434/v1 for Ollama "
            "or http://localhost:8080/v1 for llama.cpp, or set S0_BASE_URL."
        )
    if not model:
        raise ValueError("No model name. Pass --model with the name your server expects.")
    return Endpoint(base_url=base_url.rstrip("/"), model=model, api_key=api_key)


def is_local(endpoint: Endpoint) -> bool:
    """Return whether the endpoint is a self-hosted server, which takes chat-template settings."""
    return "api.openai.com" not in endpoint.base_url


def make_client(endpoint: Endpoint, timeout: float = 900.0) -> OpenAI:
    """Return a client for the endpoint, with a long timeout for slow local prompt processing."""
    return OpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key, timeout=timeout)


def complete(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    template_kwargs: dict | None = None,
) -> dict:
    """Return one completion's text, latency and token counts, or the error that stopped it.

    Errors are returned rather than raised, because a failed call only leaves its own task to be
    rerun and must not stop the rest of the run.
    """
    start = time.perf_counter()
    try:
        # Chat-template settings exist only on local servers, and OpenAI rejects the field
        extra = {"extra_body": {"chat_template_kwargs": template_kwargs}} if template_kwargs else {}
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra
        )
    except Exception as error:
        return {
            "response": None,
            "error": f"{type(error).__name__}: {error}",
            "latency_s": round(time.perf_counter() - start, 2),
            "prompt_tokens": None,
            "completion_tokens": None,
        }
    usage = response.usage
    return {
        "response": response.choices[0].message.content if response.choices else None,
        "error": None,
        "latency_s": round(time.perf_counter() - start, 2),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
