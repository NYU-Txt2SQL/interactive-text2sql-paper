"""Price each agent action and handle the ones the runner refuses to send.

These rules were part of the batch runner. They live here so the training loop can apply the same
costs, budget and format-error handling without loading the model clients the batch runner needs.
The rules for lookups (the repeat rule, the failed-lookup note and the compact results) and for a
reply with no finished action are here too, and they call the context module for the wording.
"""

import logging
import re
from typing import Dict, Optional, Tuple

from . import context
from .prompt_utils import has_action
from .sample_status import SampleStatus

logger = logging.getLogger(__name__)

# Action Costs (from bird-interact-project-rule)
ACTION_COSTS = {
    "ask": 2,
    "submit": 3,
    "execute": 1,
    "get_schema": 1,
    "get_all_column_meanings": 1,
    "get_column_meaning": 0.5,
    "get_all_external_knowledge_names": 0.5,
    "get_knowledge_definition": 0.5,
    "get_all_knowledge_definitions": 1
}

WRONG_FORMAT_COST = 0.2
# Each action has one interaction object, and the prompt tells the agent which one
USER_ACTIONS = frozenset({"ask", "submit"})
ENVIRONMENT_ACTIONS = frozenset(ACTION_COSTS) - USER_ACTIONS
BUDGET_DEPLETED = "budget_depleted"
FORMAT_ERRORS = "format_errors"
TURN_LIMIT = "turn_limit"


# Default fixed budget components (can be overridden by args if needed)
DEFAULT_ENV_INTERACT_BUDGET = 3
DEFAULT_SUBMIT_BUDGET = 3 # This seems low based on cost, maybe adjust?

def calculate_initial_budget(record: Dict, user_patience_budget: int) -> Tuple[float, float]:
    """Calculates the initial total budget for a sample."""
    amb_count = 0
    # Count critical ambiguities in user query
    if "user_query_ambiguity" in record:
        if "critical_ambiguity" in record["user_query_ambiguity"]:
            amb_count += len(record["user_query_ambiguity"]["critical_ambiguity"])
    # Count knowledge ambiguities
    if "knowledge_ambiguity" in record:
        amb_count += len(record["knowledge_ambiguity"])

    amb_resolve_budget = amb_count * ACTION_COSTS["ask"] # Cost of asking about each ambiguity

    # Using default fixed budgets for now, add args later if needed
    total_budget = (
        DEFAULT_ENV_INTERACT_BUDGET +
        DEFAULT_SUBMIT_BUDGET +
        amb_resolve_budget +
        user_patience_budget
    )
    logger.debug(f"Calculated budget for sample {record.get('instance_id', '?')}: "
                 f"Env={DEFAULT_ENV_INTERACT_BUDGET}, Submit={DEFAULT_SUBMIT_BUDGET}, "
                 f"AmbResolve={amb_resolve_budget} ({amb_count} ambiguities), "
                 f"UserPatience={user_patience_budget} -> Total={total_budget}")
    return total_budget, total_budget # Initial remaining budget is the total budget

def update_budget(sample_status: SampleStatus) -> bool:
    """
    Updates the remaining budget based on the last parsed action.
    Returns True if budget is depleted, False otherwise.
    Sets the force_submit flag if budget depletes.
    """
    if not sample_status.parsed_action:
        sample_status.remaining_budget -= WRONG_FORMAT_COST
        sample_status.ledger.charge(None, WRONG_FORMAT_COST)
        return sample_status.remaining_budget <= 0

    action_type = sample_status.parsed_action.split("(")[0] if "(" in sample_status.parsed_action else sample_status.parsed_action
    cost = ACTION_COSTS.get(action_type, WRONG_FORMAT_COST) # Default to 0 cost if action unknown

    if sample_status.force_submit and action_type != "submit":
        # If forced submit, only allow submit action. Don't deduct cost for invalid actions.
        logger.warning(f"Sample {sample_status.idx}: Budget depleted, but action was '{action_type}', not 'submit'. No budget change.")
        # We might want to enforce the next action MUST be submit in the main loop
        return True # Budget is still depleted

    sample_status.remaining_budget -= cost
    sample_status.ledger.charge(action_type if action_type in ACTION_COSTS else None, cost)
    logger.debug(f"Sample {sample_status.idx}: Action='{action_type}', Cost={cost}, Remaining Budget={sample_status.remaining_budget:.1f}")

    if sample_status.remaining_budget <= 0 and not sample_status.force_submit:
        logger.warning(f"Sample {sample_status.idx}: Budget depleted. Forcing submit.")
        sample_status.force_submit = True
        return True # Budget depleted

    return sample_status.remaining_budget <= 0

def owning_object(interaction_object: str, action: str) -> Optional[str]:
    """Return the object an action belongs to when the agent sent it to the other one, else None."""
    name = action.split("(", 1)[0].strip() if "(" in action else ""
    if name in USER_ACTIONS and interaction_object == "Environment":
        return "User"
    if name in ENVIRONMENT_ACTIONS and interaction_object == "User":
        return "Environment"
    return None


def handle_misrouted_action(status: SampleStatus, thought: str, obj: str, action: str) -> bool:
    """Charge an action sent to the wrong object as a format error and tell the agent, or end the task.

    Returns whether the action was misrouted, so the caller skips executing it. The action is never
    sent, so a misrouted submit is neither graded nor counted. Once the budget is gone, a misrouted
    submit ends the task, because the agent has had its one turn to submit properly.
    """
    # Both loops call this first, so a reply with no finished action is refused here for both
    reply = status.last_agent_response
    if reply is not None and not has_action(reply, status.reply_cut):
        handle_missing_action(status, thought, obj, status.reply_cut, status.reply_token_limit)
        return True
    owner = owning_object(obj, action)
    if owner is None:
        return False
    name = action.split("(", 1)[0].strip()
    status.ledger.misrouted += 1
    if status.force_submit:
        status.last_observation = (
            f"[SYSTEM NOTE: Budget depleted. {name}() belongs to {owner}, so no submission was made. "
            "Task failed.]"
        )
        status.task_finished = True
        status.ledger.ended_by = BUDGET_DEPLETED
    else:
        status.remaining_budget -= WRONG_FORMAT_COST
        status.ledger.charge(None, WRONG_FORMAT_COST)
        if status.remaining_budget <= 0:
            status.force_submit = True
        status.last_observation = (
            f"Error: {name}() belongs to {owner}, so it was not sent. Send it again with "
            f"<interaction_object>{owner}</interaction_object>. A misrouted action costs "
            f"{WRONG_FORMAT_COST}.\n\n[SYSTEM NOTE: Remaining budget: "
            f"{status.remaining_budget:.1f}/{status.total_budget:.1f}]"
        )
        if status.force_submit:
            status.last_observation += " Budget depleted. You MUST submit next."
    budget_info = {
        "remaining_budget": status.remaining_budget,
        "total_budget": status.total_budget,
        "force_submit": status.force_submit,
    }
    status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info)
    return True


def is_unreadable_user_action(interaction_object: str, action: str) -> bool:
    """Return whether an ask() or submit() to the User has no argument the runner can read."""
    name = action.split("(", 1)[0].strip() if "(" in action else ""
    if interaction_object != "User" or name not in USER_ACTIONS:
        return False
    return not (action.startswith(f"{name}(") and re.search(rf"{name}\((.*)\)", action, re.DOTALL))


def handle_unreadable_action(status: SampleStatus, thought: str, obj: str, action: str) -> bool:
    """Charge an ask() or submit() the runner cannot read as a format error, or end the task.

    Returns whether the action was unreadable, so the caller skips it. Nothing reaches the simulator
    or the scorer, so it is not counted as a question or a submission. Once the budget is gone, an
    unreadable submit ends the task, because the agent has had its one turn to submit properly.
    """
    if not is_unreadable_user_action(obj, action):
        return False
    name = action.split("(", 1)[0].strip()
    if status.force_submit:
        status.last_observation = (
            f"[SYSTEM NOTE: Budget depleted. {name}() could not be read, so no submission "
            "was made. Task failed.]"
        )
        status.task_finished = True
        status.ledger.ended_by = BUDGET_DEPLETED
    else:
        status.remaining_budget -= WRONG_FORMAT_COST
        status.ledger.charge(None, WRONG_FORMAT_COST)
        if status.remaining_budget <= 0:
            status.force_submit = True
        status.last_observation = (
            f"Error: {name}() could not be read, so it was not sent. Send it again with a closing parenthesis, as "
            f"<action>{name}(\"...\")</action>. A format error costs {WRONG_FORMAT_COST}.\n\n"
            f"[SYSTEM NOTE: Remaining budget: {status.remaining_budget:.1f}/{status.total_budget:.1f}]"
        )
        if status.force_submit:
            status.last_observation += " Budget depleted. You MUST submit next."
    budget_info = {
        "remaining_budget": status.remaining_budget,
        "total_budget": status.total_budget,
        "force_submit": status.force_submit,
    }
    status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info)
    return True


def run_environment_action(
    status: SampleStatus, execute_env_action, data_path_base: str, context_mode: str = "transcript",
    db_path: Optional[str] = None,
) -> Tuple[str, Optional[int]]:
    """Run an Environment action and return its observation and the turn it repeats, if any.

    An action identical to an earlier one in the task is not run again, because the databases are
    read-only and the clock is frozen, so its result cannot differ. The caller has already charged
    the action's normal price.
    """
    return context.environment_observation(
        status.interaction_history,
        status.parsed_action,
        lambda action: execute_env_action(action, status, data_path_base)[0],
        ACTION_COSTS,
        context_mode,
        db_path,
    )


def handle_missing_action(status: SampleStatus, thought: str, obj: str, cut: bool, token_limit: int) -> None:
    """Charge a reply with no finished action as a format error and tell the agent, or end the task.

    Nothing is executed, because the runner never guesses an action from a line of the thought. Once
    the budget is gone the task ends, because the agent has had its one turn to submit.
    """
    if status.force_submit:
        status.last_observation = (
            "[SYSTEM NOTE: Budget depleted. The reply had no action, so no submission was made. "
            "Task failed.]"
        )
        status.task_finished = True
        status.ledger.ended_by = BUDGET_DEPLETED
    else:
        status.remaining_budget -= WRONG_FORMAT_COST
        status.ledger.charge(None, WRONG_FORMAT_COST)
        if status.remaining_budget <= 0:
            status.force_submit = True
        status.last_observation = (
            f"{context.missing_action_error(cut, token_limit, WRONG_FORMAT_COST)}\n\n"
            f"[SYSTEM NOTE: Remaining budget: {status.remaining_budget:.1f}/{status.total_budget:.1f}]"
        )
        if status.force_submit:
            status.last_observation += " Budget depleted. You MUST submit next."
    budget_info = {
        "remaining_budget": status.remaining_budget,
        "total_budget": status.total_budget,
        "force_submit": status.force_submit,
    }
    status.parsed_action = ""
    status.add_turn_log(thought, obj, "", status.last_observation, 0.0, budget_info)
