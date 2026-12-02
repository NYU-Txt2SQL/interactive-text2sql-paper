"""Run one interactive task turn by turn under the rules the evaluation harness applies.

The batch runner advances all tasks together and reads each model reply from a file, which a
training loop cannot do. This module takes one task and one reply at a time and applies the
runner's own steps to it, with the same parser, prices, budget, format-error rules, tools and
grader. The cost ledger therefore fills in the same way, so the reward a policy is trained on is
the one its evaluation reports. tests/test_rl_episode.py replays the same replies through the
batch runner and through this module and compares the two records.

The tools and the grader share one SQLite connection per database within a process, so a process
must step all of its episodes from a single thread.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from interactive_text2sql.ledger import CONTEXT_OVERFLOW, MAX_SUBMISSIONS, Ledger
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact import (  # noqa: E501
    action_handler_sqlite,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.action_rules import (  # noqa: E501
    BUDGET_DEPLETED,
    FORMAT_ERRORS,
    TURN_LIMIT,
    calculate_initial_budget,
    handle_misrouted_action,
    handle_unreadable_action,
    update_budget,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.context import (  # noqa: E501
    unquote,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    build_initial_agent_prompt,
    close_stopped_action,
    parse_agent_response,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.sample_status import (  # noqa: E501
    SampleStatus,
)
from interactive_text2sql.rl.chat import ACTION_CLOSE, STOP

DEFAULT_MAX_TURNS = 60
# The evaluation runs' limit on one reply, which the cut-reply error quotes
DEFAULT_REPLY_TOKENS = 4096
OVERFLOW_NOTE = "[SYSTEM NOTE: The conversation exceeded the model's context. Task failed.]"
UNKNOWN_ACTION = (
    "Error: Unknown action object or type. The format should be in <thought>...</thought>"
    "<interaction_object>...</interaction_object><action>...</action>. And the input(s) of action "
    'content is/are stricted to STRING ENCLOSED BY SINGLE PAIR OF QUOTES OR """YOUR ACTION HERE""".'
)


def cut_at_stop(reply: str) -> str:
    """Return the reply up to its first stop string, as the batch runner's stop sequences leave it.

    The runner stops generation at the observation marker and at the closing action tag, and a
    server leaves the stop string out of the reply.
    """
    ends = [i for i in (reply.find(ACTION_CLOSE), reply.find(STOP)) if i >= 0]
    return reply[: min(ends)] if ends else reply


@dataclass
class Episode:
    """Hold one task's state and advance it by one agent reply at a time."""

    status: SampleStatus
    data_root: str
    # Answers an ask() with the user's reply, given the question and the task
    simulator: Callable[[str, dict], str]
    max_turns: int = DEFAULT_MAX_TURNS
    reply_tokens: int = DEFAULT_REPLY_TOKENS

    @classmethod
    def start(
        cls,
        task: dict,
        data_root: str | Path,
        simulator: Callable[[str, dict], str],
        patience: int,
        max_turns: int = DEFAULT_MAX_TURNS,
        context_mode: str = "transcript",
        reply_tokens: int = DEFAULT_REPLY_TOKENS,
    ) -> "Episode":
        """Return a new episode with the task's budget and the agent's first prompt.

        The context mode sets the first prompt's layout and how the shared action handler shapes
        each lookup result, as the batch runner's --context_mode does.
        """
        budget, remaining = calculate_initial_budget(task, patience)
        status = SampleStatus(
            idx=0,
            original_data=task,
            remaining_budget=remaining,
            total_budget=budget,
            ledger=Ledger(budget=budget),
        )
        build_initial_agent_prompt(
            status,
            {"total_budget": budget, "remaining_budget": remaining},
            "mini_interact",
            context_mode,
        )
        status.context_mode = context_mode
        return cls(status, str(data_root), simulator, max_turns, reply_tokens)

    @property
    def ledger(self) -> Ledger:
        """Return the task's cost ledger."""
        return self.status.ledger

    @property
    def done(self) -> bool:
        """Return whether the task has ended or used all of its turns."""
        return self.status.task_finished or self.status.current_turn >= self.max_turns

    def prompt(self) -> str:
        """Return the prompt the batch runner would send next, the first prompt plus the turns."""
        return self.status.get_full_interaction_prompt(self.status.context_mode)

    def reward(self) -> float:
        """Return the training reward 1[pass] - 0.25 * C / B from the ledger."""
        return self.ledger.reward()

    def step(self, reply: str, cut: bool = False) -> str:
        """Apply one agent reply and return the observation the agent sees next.

        cut says the reply reached the reply-token limit, so a missing action is reported as cut
        off, as in evaluation.
        """
        status = self.status
        status.current_turn += 1
        reply = close_stopped_action(cut_at_stop(reply), cut)
        # The shared rules read these to refuse a reply that has no finished action
        status.reply_cut = cut
        status.reply_token_limit = self.reply_tokens
        status.last_agent_response = reply
        thought, obj, action = parse_agent_response(reply)
        status.parsed_thought, status.parsed_action_object, status.parsed_action = (
            thought,
            obj,
            action,
        )
        if not self._refuse(thought, obj, action):
            update_budget(status)
            self._act(thought, obj, action)
        if status.ledger.format_errors_exhausted() and not status.task_finished:
            status.task_finished = True
            status.ledger.ended_by = FORMAT_ERRORS
        if self.done and not status.task_finished and status.ledger.ended_by is None:
            status.ledger.ended_by = TURN_LIMIT
        return status.last_observation

    def overflow(self) -> str:
        """End the task as a scored failure because the next prompt outgrew the model's context."""
        self.status.current_turn += 1
        self.status.ledger.ended_by = CONTEXT_OVERFLOW
        self.status.last_observation = OVERFLOW_NOTE
        self.status.task_finished = True
        return OVERFLOW_NOTE

    def _budget(self) -> dict:
        """Return the budget figures the runner logs with each turn."""
        status = self.status
        return {
            "remaining_budget": status.remaining_budget,
            "total_budget": status.total_budget,
            "force_submit": status.force_submit,
        }

    def _note(self) -> str:
        """Return the budget note the runner adds to an observation."""
        status = self.status
        note = (
            f"\n\n[SYSTEM NOTE: Remaining budget: "
            f"{status.remaining_budget:.1f}/{status.total_budget:.1f}]"
        )
        return note + (" Budget depleted. You MUST submit next." if status.force_submit else "")

    def _refuse(self, thought: str, obj: str, action: str) -> bool:
        """Handle a reply the runner never executes, and return whether this was one."""
        status = self.status
        if handle_misrouted_action(status, thought, obj, action):
            return True
        if status.force_submit and not action.startswith("submit("):
            status.last_observation = (
                "[SYSTEM NOTE: Budget depleted. Agent failed to submit. Task failed.]"
            )
            status.task_finished = True
            status.ledger.ended_by = BUDGET_DEPLETED
            budget = {
                "remaining_budget": status.remaining_budget,
                "total_budget": status.total_budget,
            }
            status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget)
            return True
        return handle_unreadable_action(status, thought, obj, action)

    def _act(self, thought: str, obj: str, action: str) -> None:
        """Send a priced action to the database, the user or the grader."""
        status = self.status
        if obj == "Environment":
            self._look_up(thought, obj, action)
        elif obj == "User" and action.startswith("ask("):
            self._ask(obj, action)
        elif obj == "User" and action.startswith("submit("):
            self._submit(thought, obj, action)
        else:
            status.last_observation = UNKNOWN_ACTION
            status.add_turn_log(thought, obj, action, UNKNOWN_ACTION, 0.0, self._budget())

    def _look_up(self, thought: str, obj: str, action: str) -> None:
        """Run a database or knowledge action and log the turn."""
        status = self.status
        budget = self._budget()
        started = time.time()
        observation, _ = action_handler_sqlite.execute_env_action(action, status, self.data_root)
        status.ledger.action_seconds += time.time() - started
        status.last_observation = str(observation) + self._note()
        status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget)

    def _ask(self, obj: str, action: str) -> None:
        """Put the question to the user and log the turn."""
        status = self.status
        question = unquote(re.search(r"ask\((.*)\)", action, re.DOTALL).group(1))
        answer = self.simulator(question, status.original_data)
        for call in getattr(self.simulator, "last_calls", ()):
            status.ledger.record_call("simulator", **call)
        status.last_user_response = answer
        status.last_observation = str(answer) + self._note()
        # The runner logs an ask with the thought as written, without the trimming other turns get
        reply = status.last_agent_response
        thought = ""
        if "<thought>" in reply:
            thought = reply.split("</thought>")[0].split("<thought>")[-1]
        status.add_turn_log(thought, obj, action, status.last_observation, 0.0, self._budget())

    def _submit(self, thought: str, obj: str, action: str) -> None:
        """Grade a submission, count it and log the turn."""
        status = self.status
        budget = self._budget()
        sql = unquote(re.search(r"submit\((.*)\)", action, re.DOTALL).group(1), sql=True)
        started = time.time()
        observation, reward, passed, _, finished = action_handler_sqlite.execute_submit_action(
            sql, status, self.data_root
        )
        status.ledger.action_seconds += time.time() - started
        status.ledger.record_submission(bool(passed))
        status.phase1_completed = passed
        status.last_reward = 0.0 if reward is None else reward
        # A submission made once the budget is gone ends the task, and so does the last one allowed
        status.task_finished = bool(
            status.force_submit or finished or not status.ledger.can_submit()
        )
        if status.task_finished:
            note = f"\n\n[SYSTEM NOTE: Task finished. Total reward: {status.last_reward} points.]"
        else:
            left = MAX_SUBMISSIONS - status.ledger.submissions
            note = f"{self._note()} Submissions left: {left}."
        status.last_observation = str(observation) + note
        status.add_turn_log(
            thought, obj, action, status.last_observation, status.last_reward, budget
        )
