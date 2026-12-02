"""Roll out one interactive task inside verl and score it with the cost ledger.

verl hands each training sample to an agent loop, which talks to the model in training and
returns the tokens to learn from with a reward. This loop plays a mini-interact task one turn at a
time, and every turn's prompt is the one the batch runner sends: the harness's prompt rebuilt from
the task's history in the run's context layout, as the only user message. The SFT examples use the
same prompts, so a policy trains, is fine-tuned and is evaluated on one layout. Each turn comes back
as its own sample of that prompt and the reply, and every sample carries the episode's reward. The
episode module applies the harness's rules to every reply, so the reward is the ledger's
1[pass] - 0.25 * C / B with overspend and format-error charges included.

Returning one sample per turn needs verl's v1 trainer (trainer.use_v1, the default in 0.9.1),
which computes each episode's GRPO advantage from its last sample and gives it to all of them.
verl loads this class by name from training/grpo/verl_agent_loops.yaml. It needs verl, so
nothing in the project's own environment imports it.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from inspect import isclass
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.utils.profiler import simple_timer

from interactive_text2sql.ledger import CONTEXT_OVERFLOW
from interactive_text2sql.rl.chat import STOPS, reply_end, turn_messages
from interactive_text2sql.rl.episode import Episode

# The harness logs every database connection and forced submission, which training repeats
# thousands of times
logging.getLogger("interactive_text2sql.mini_interact").setLevel(logging.ERROR)

# The tools and the grader share one SQLite connection per database, so every episode in this
# worker process steps on the same thread
TOOLS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="text2sql-tools")


def kept_tokens(tokenizer: Any, token_ids: list[int]) -> int:
    """Return how many reply tokens make up the reply up to its first finished action.

    Generation stops at the closing action tag or the observation marker, as in the batch runner,
    and the tokens after that point are dropped here, so the policy is never trained on further
    actions or an observation it made up.
    """
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    cut = reply_end(text)
    if cut >= len(text):
        return len(token_ids)
    low, high = 0, len(token_ids)
    while low < high:
        middle = (low + high + 1) // 2
        if len(tokenizer.decode(token_ids[:middle], skip_special_tokens=True)) <= cut:
            low = middle
        else:
            high = middle - 1
    # verl places the reward on the last response token, so a reply keeps at least one
    return max(low, 1)


def note_generation(metrics: dict, extra: dict, output: Any) -> None:
    """Keep verl's own bookkeeping for one generation call, as its tool agent loop does."""
    preempted = output.num_preempted
    if metrics.get("num_preempted") is None:
        metrics["num_preempted"] = preempted if preempted is not None else -1
    else:
        metrics["num_preempted"] += preempted or 0
    if not extra:
        extra.update(output.extra_fields)
    elif output.extra_fields.get("max_global_steps"):
        # The trainer reads the first and last model version a trajectory was generated with
        extra["max_global_steps"] = output.extra_fields["max_global_steps"]


class MiniInteractAgentLoop(AgentLoopBase):
    """Play one task with the model in training and return each turn as a sample."""

    def __init__(
        self,
        *args,
        simulator: str,
        reply_tokens: int,
        max_turns: int,
        context_mode: str = "transcript",
        **kwargs,
    ):
        """Load an ask() function or a per-episode simulator class, plus the run's limits."""
        super().__init__(*args, **kwargs)
        module, _, name = simulator.rpartition(".")
        self.simulator = getattr(import_module(module), name)
        self.reply_tokens = reply_tokens
        self.max_turns = max_turns
        self.context_mode = context_mode
        self.context = self.rollout_config.max_model_len
        if self.context is None:
            raise ValueError(
                "Set actor_rollout_ref.rollout.max_model_len to the context length the policy "
                "is evaluated with, because an episode that outgrows it is a scored failure."
            )
        if not self.config.get("trainer", {}).get("use_v1", True):
            raise ValueError(
                "This loop returns one sample per turn, which only verl's v1 trainer accepts; "
                "set trainer.use_v1=True."
            )
        # A turn's prompt can use all of the context but one reply, and its sample holds one reply
        if self.rollout_config.prompt_length < self.context - reply_tokens:
            raise ValueError(
                "rollout.prompt_length must hold a turn's prompt up to max_model_len minus "
                f"reply_tokens ({self.context - reply_tokens}); increase data.max_prompt_length"
            )
        if self.rollout_config.response_length < reply_tokens:
            raise ValueError(
                f"rollout.response_length must hold one reply of {reply_tokens} tokens; "
                "set data.max_response_length to reply_tokens"
            )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        """Run the episode in the dataset row and return one sample per turn with its reward."""
        info = kwargs["extra_info"]
        simulator = (
            self.simulator(data_root=info["data_root"])
            if isclass(self.simulator)
            else self.simulator
        )
        episode = Episode.start(
            json.loads(info["task"]),
            info["data_root"],
            simulator,
            int(info["patience"]),
            self.max_turns,
            context_mode=self.context_mode,
            reply_tokens=self.reply_tokens,
        )
        samples: list[dict[str, Any]] = []
        generation_fields: list[dict[str, Any]] = []
        # One id keeps every turn of the episode on the same server, whose prefix cache then
        # reuses the first prompt that each rebuilt prompt starts with
        request_id = uuid4().hex
        while not episode.done:
            prompt_ids = await self.loop.run_in_executor(
                None,
                self.continuous_token_builder.build_initial_tokens,
                turn_messages(episode.prompt()),
            )
            # An evaluation server rejects a prompt that leaves no room for the reply limit
            if len(prompt_ids) + self.reply_tokens > self.context:
                if not samples:
                    raise ValueError(
                        f"The first prompt of {episode.status.original_data.get('instance_id')} "
                        f"has {len(prompt_ids)} tokens, which leaves no room for a reply of "
                        f"{self.reply_tokens} within rollout.max_model_len={self.context}."
                    )
                episode.overflow()
                break
            metrics: dict[str, Any] = {}
            extra: dict[str, Any] = {}
            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids,
                    # The stop strings stay in the output, so the policy learns to close its action
                    sampling_params={
                        **sampling_params,
                        "max_tokens": self.reply_tokens,
                        "stop": STOPS,
                        "include_stop_str_in_output": True,
                    },
                )
            note_generation(metrics, extra, output)
            kept = kept_tokens(self.tokenizer, output.token_ids)
            reply_ids = output.token_ids[:kept]
            reply = self.tokenizer.decode(reply_ids, skip_special_tokens=True)
            # A reply that used every token it was allowed was cut off, as the runner judges it
            cut = len(output.token_ids) >= self.reply_tokens
            with simple_timer("tool_calls", metrics):
                await self.loop.run_in_executor(TOOLS, episode.step, reply, cut)
            samples.append(
                {
                    "prompt_ids": prompt_ids,
                    "response_ids": reply_ids,
                    "response_mask": [1] * kept,
                    "response_logprobs": output.log_probs[:kept] if output.log_probs else None,
                    "metrics": metrics,
                },
            )
            generation_fields.append(extra)

        ledger = episode.ledger
        # Logged with the validation scores, so a run shows more than the mean reward
        scores = {
            "passed": float(ledger.passed),
            "cost_share": ledger.cost / ledger.budget,
            "format_errors": float(ledger.malformed),
            "questions": float(ledger.questions),
            "executions": float(ledger.executions),
            "submissions": float(ledger.submissions),
            "simulator_calls": float(ledger.simulator.calls),
            "context_overflow": float(ledger.ended_by == CONTEXT_OVERFLOW),
            "simulator_refusals": float(getattr(simulator, "refusals", 0)),
        }
        reward = episode.reward()
        return [
            AgentLoopOutput(
                **sample,
                reward_score=reward,
                # A user and an assistant message per turn, so the last sample counts the episode
                num_turns=2 * len(samples),
                extra_fields={
                    **fields,
                    "turn_scores": [],
                    "tool_rewards": [],
                    "reward_extra_info": scores,
                },
            )
            for sample, fields in zip(samples, generation_fields, strict=True)
        ]
