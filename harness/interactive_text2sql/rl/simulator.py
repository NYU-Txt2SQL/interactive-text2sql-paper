"""Use the benchmark's v2 encoder/decoder user inside a training episode."""

import logging
import os
import time
from pathlib import Path

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    build_user_decoder_prompt,
    build_user_encoder_prompt,
    is_echoed_action,
    parse_encoder_response,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E501
    SampleStatus,
)
from interactive_text2sql.template_simulator import OUT_OF_SCOPE

logger = logging.getLogger(__name__)
# Request errors that no retry can fix, such as a policy refusal; the client retries the others
PERMANENT_STATUSES = {400, 401, 403, 404, 422}


class LanguageModelUser:
    """Answer ask() with the same prompts and model settings as benchmark evaluation.

    Client creation is lazy so dataset preparation needs neither credentials nor a network.
    Timeouts, rate limits and server errors are retried by the client and raise if they persist,
    so an outage stops a run visibly. A request the provider refuses outright, such as one flagged
    by a policy filter, is answered with the official simulator's out-of-scope reply and counted
    in refusals, so one refused question cannot end a training run.
    """

    def __init__(self, data_root=None, model=None, client=None):
        self.data_root = Path(data_root or os.environ["MINI_INTERACT_DATA_ROOT"])
        self.model = model or os.getenv("USER_MODEL", "gpt-6-luna")
        self.client = client
        self.refusals = 0
        self.last_calls: list[dict] = []

    def _request(self, prompt: str) -> str:
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(timeout=300, max_retries=5)
        limit = int(os.getenv("USER_MAX_TOKENS", "6000"))
        if self.model.startswith(("gpt-5", "gpt-6")):
            # Sent in the request body, as the batch runner sends them, because the project's
            # OpenAI library does not know the reasoning-effort argument
            options = {
                "max_completion_tokens": limit,
                "extra_body": {"reasoning_effort": "none", "temperature": 0.0},
            }
        else:
            options = {"temperature": 0.0, "max_tokens": limit}
        started = time.monotonic()
        completion = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], **options
        )
        choice = completion.choices[0]
        if not choice.message.content or choice.finish_reason != "stop":
            raise RuntimeError(f"Simulator returned an incomplete reply: {choice.finish_reason}")
        self.last_calls.append(
            {
                "token_usage": {
                    "prompt_tokens": completion.usage.prompt_tokens,
                    "completion_tokens": completion.usage.completion_tokens,
                    "served_model": completion.model,
                    "system_fingerprint": getattr(completion, "system_fingerprint", None),
                },
                "seconds": time.monotonic() - started,
            }
        )
        return choice.message.content

    def __call__(self, question: str, task: dict) -> str:
        """Return the simulated user's reply to one question about the task."""
        self.last_calls = []
        name = task["selected_database"]
        schema = (self.data_root / name / f"{name}_schema.txt").read_text()
        status = SampleStatus(idx=0, original_data=task)
        try:
            encoded = self._request(build_user_encoder_prompt(question, status, schema, "v2"))
            action = parse_encoder_response(encoded)
            prompt = build_user_decoder_prompt(question, action, status, schema, "v2")
            reply = self._request(prompt)
            # The decoder sometimes returns the action it was given, which the agent cannot use, so
            # it is asked once more, as the batch runner does, and a second echo is out of scope
            if is_echoed_action(reply):
                reply = self._request(prompt)
                if is_echoed_action(reply):
                    return OUT_OF_SCOPE
            return reply
        except Exception as error:
            if getattr(error, "status_code", None) not in PERMANENT_STATUSES:
                raise
            self.refusals += 1
            logger.warning(
                "Simulator request refused for %s (%s); answering out of scope",
                task.get("instance_id"),
                getattr(error, "status_code", None),
            )
            return OUT_OF_SCOPE
