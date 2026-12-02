"""Record what each task costs in benchmark units and compute, under rules every system shares.

The benchmark charges each action against the task's budget B. The ledger keeps that cost C,
including any overspend on the final action, beside the model calls, tokens, database
executions, questions, submissions and time the plan reports for every run, and computes the
training reward from the same numbers so evaluation and training cannot drift apart.
"""

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

# Submit returns pass or fail, so each extra submission is extra access to the answer key
MAX_SUBMISSIONS = 2
COST_WEIGHT = 0.25
# A model that breaks the format this many times in a row is not going to recover, so the task ends
MAX_FORMAT_ERROR_STREAK = 3
# Running out of context is the agent's own failure, so the task is scored instead of rerun
CONTEXT_OVERFLOW = "context_overflow"
# A provider's policy refusal answers the same prompt the same way every time, so the task is
# scored as failed and a rerun skips it
PROVIDER_REFUSAL = "provider_refusal"
ROLES = ("agent", "simulator")


@dataclass
class ModelUsage:
    """Hold the calls, tokens and seconds one role's model used on a task."""

    calls: int = 0
    failed_calls: int = 0
    # Failed calls the provider refused on policy grounds, also counted in failed_calls
    refused_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # The largest single prompt, which shows how close the task came to the model's context limit
    peak_input_tokens: int = 0
    seconds: float = 0.0
    # The provider's reported model and backend fingerprint, to catch a model changing under us
    served_models: list[str] = field(default_factory=list)
    fingerprints: list[str] = field(default_factory=list)


@dataclass
class Ledger:
    """Hold one task's charges, counts and compute, and derive its cost and reward."""

    budget: float = 0.0
    cost: float = 0.0
    actions: dict[str, int] = field(default_factory=dict)
    malformed: int = 0
    format_error_streak: int = 0
    # Actions sent to the wrong object, such as submit() to the Environment, also count as malformed
    misrouted: int = 0
    submissions: int = 0
    first_submission_passed: bool | None = None
    passed: bool = False
    action_seconds: float = 0.0
    # A failed model call is the provider's fault, so the task is rerun rather than scored
    infrastructure_failure: bool = False
    # Why the runner ended the task early, such as running out of budget without a valid submission
    ended_by: str | None = None
    agent: ModelUsage = field(default_factory=ModelUsage)
    simulator: ModelUsage = field(default_factory=ModelUsage)

    @property
    def remaining(self) -> float:
        """Return the budget left, which is negative after an overspent final action."""
        return self.budget - self.cost

    @property
    def questions(self) -> int:
        """Return how many questions the agent asked the user."""
        return self.actions.get("ask", 0)

    @property
    def executions(self) -> int:
        """Return how many exploratory queries the agent ran against the database."""
        return self.actions.get("execute", 0)

    @property
    def wall_seconds(self) -> float:
        """Return the time spent on this task's model calls and actions."""
        return self.agent.seconds + self.simulator.seconds + self.action_seconds

    def charge(self, action: str | None, cost: float) -> None:
        """Add one action's cost, counting an action the benchmark does not price as malformed."""
        self.cost += cost
        if action is None:
            self.malformed += 1
            self.format_error_streak += 1
        else:
            self.actions[action] = self.actions.get(action, 0) + 1
            self.format_error_streak = 0

    def format_errors_exhausted(self) -> bool:
        """Return whether the agent has broken the action format too many times in a row."""
        return self.format_error_streak >= MAX_FORMAT_ERROR_STREAK

    def record_call(
        self,
        role: str,
        token_usage: dict | None,
        seconds: float | None,
        failed: bool = False,
        overflow: bool = False,
        refused: bool = False,
    ) -> None:
        """Add one model call to the agent's or the simulator's totals.

        A failed call marks the task as an infrastructure failure, so it is excluded from scores
        and rerun. A call that failed because the conversation outgrew the model's context, or
        that the provider refused on policy grounds, ends the task as a scored failure instead,
        and whichever of a refusal and an infrastructure failure came first decides the task.
        """
        if role not in ROLES:
            raise ValueError(f"Unknown role {role!r}. Use one of {', '.join(ROLES)}.")
        usage = getattr(self, role)
        token_usage = token_usage or {}
        usage.calls += 1
        prompt_tokens = token_usage.get("prompt_tokens", 0) or 0
        usage.input_tokens += prompt_tokens
        usage.peak_input_tokens = max(usage.peak_input_tokens, prompt_tokens)
        usage.output_tokens += token_usage.get("completion_tokens", 0) or 0
        usage.seconds += seconds or 0.0
        if overflow:
            usage.failed_calls += 1
            self.ended_by = CONTEXT_OVERFLOW
        elif refused:
            usage.failed_calls += 1
            usage.refused_calls += 1
            if not self.infrastructure_failure:
                self.ended_by = PROVIDER_REFUSAL
        elif failed:
            usage.failed_calls += 1
            if self.ended_by != PROVIDER_REFUSAL:
                self.infrastructure_failure = True
        for key, seen in (
            ("served_model", usage.served_models),
            ("system_fingerprint", usage.fingerprints),
        ):
            value = token_usage.get(key)
            if value and value not in seen:
                seen.append(value)

    def can_submit(self) -> bool:
        """Return whether the task may still send a submission to the scorer."""
        return self.submissions < MAX_SUBMISSIONS and not self.passed

    def record_submission(self, passed: bool) -> None:
        """Count one scored submission and remember whether the first one passed."""
        if not self.can_submit():
            raise RuntimeError("A submission past the cap must be refused before scoring.")
        self.submissions += 1
        if self.first_submission_passed is None:
            self.first_submission_passed = passed
        self.passed = self.passed or passed

    def reward(self) -> float:
        """Return the training reward 1[pass] - 0.25 * C / B for this task."""
        spent = self.cost / self.budget if self.budget else 0.0
        return float(self.passed) - COST_WEIGHT * spent

    def to_dict(self) -> dict[str, Any]:
        """Return the ledger as a JSON-ready dict, with the derived figures included."""
        return {
            **asdict(self),
            "remaining": self.remaining,
            "questions": self.questions,
            "executions": self.executions,
            "wall_seconds": self.wall_seconds,
            "reward": self.reward(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Ledger":
        """Rebuild a ledger saved by to_dict, ignoring the derived figures."""
        data = dict(data or {})
        for derived in ("remaining", "questions", "executions", "wall_seconds", "reward"):
            data.pop(derived, None)
        for role in ROLES:
            data[role] = ModelUsage(**data.get(role, {}))
        return cls(**data)


def summarize(ledgers: list[Ledger]) -> dict[str, Any]:
    """Return a run's success rates, mean cost and reward, and total compute across tasks.

    Rates and means cover only the tasks without an infrastructure failure, which are rerun.
    Tasks the provider refused are scored as failed and counted in provider_refusals.
    """
    scored = [ledger for ledger in ledgers if not ledger.infrastructure_failure]
    summary: dict[str, Any] = {
        "tasks": len(ledgers),
        "scored_tasks": len(scored),
        "infrastructure_failures": len(ledgers) - len(scored),
    }
    if not ledgers:
        return summary
    n = len(scored) or 1

    def mean(values: list[float]) -> float:
        return sum(values) / n

    summary.update(
        {
            "success_rate": mean([float(ledger.passed) for ledger in scored]),
            "first_submission_success_rate": mean(
                [float(bool(ledger.first_submission_passed)) for ledger in scored]
            ),
            "mean_cost": mean([ledger.cost for ledger in scored]),
            "mean_budget": mean([ledger.budget for ledger in scored]),
            "mean_reward": mean([ledger.reward() for ledger in scored]),
            "overspent_tasks": sum(ledger.remaining < 0 for ledger in scored),
            "mean_questions": mean([ledger.questions for ledger in scored]),
            "mean_executions": mean([ledger.executions for ledger in scored]),
            "mean_submissions": mean([ledger.submissions for ledger in scored]),
            "malformed_actions": sum(ledger.malformed for ledger in scored),
            "misrouted_actions": sum(ledger.misrouted for ledger in scored),
            "tasks_with_misrouted_actions": sum(ledger.misrouted > 0 for ledger in scored),
            "ended_by": dict(Counter(ledger.ended_by for ledger in scored if ledger.ended_by)),
            "provider_refusals": sum(ledger.ended_by == PROVIDER_REFUSAL for ledger in scored),
            "wall_seconds": sum(ledger.wall_seconds for ledger in ledgers),
        }
    )
    for role in ROLES:
        usages = [getattr(ledger, role) for ledger in ledgers]
        summary[role] = {
            "calls": sum(u.calls for u in usages),
            "failed_calls": sum(u.failed_calls for u in usages),
            "refused_calls": sum(u.refused_calls for u in usages),
            "input_tokens": sum(u.input_tokens for u in usages),
            "output_tokens": sum(u.output_tokens for u in usages),
            "peak_input_tokens": max(u.peak_input_tokens for u in usages),
            "seconds": sum(u.seconds for u in usages),
            "served_models": sorted({m for u in usages for m in u.served_models}),
            "fingerprints": sorted({f for u in usages for f in u.fingerprints}),
        }
    return summary
