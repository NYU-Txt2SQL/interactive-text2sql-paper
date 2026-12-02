from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from interactive_text2sql.ledger import Ledger

from .context import build_prompt

@dataclass
class SampleStatus:
    """Holds the status and interaction history for a single sample."""
    idx: int
    original_data: Dict[str, Any]
    current_prompt: str = ""
    interaction_history: List[Dict[str, Any]] = field(default_factory=list)
    remaining_budget: float = 0.0
    total_budget: float = 0.0
    phase1_completed: bool = False
    phase2_completed: bool = False
    task_finished: bool = False
    current_turn: int = 0
    current_phase: int = 1 # 1 or 2
    # Fields to store temporary results between steps
    last_agent_response: Optional[str] = None
    parsed_action_object: Optional[str] = None
    parsed_action: Optional[str] = None
    parsed_thought: Optional[str] = None
    last_observation: Optional[str] = None
    last_reward: Optional[float] = None
    last_user_response: Optional[str] = None
    force_submit: bool = False # Flag if budget runs out
    successful_phase1_sql: Optional[str] = None # Added field
    # Benchmark cost, compute and submissions under the shared harness rules
    ledger: Ledger = field(default_factory=Ledger)
    # How lookup results are shown to the agent, which the action handler reads
    context_mode: str = "transcript"
    # The turn the latest Environment action repeats, set by the handler and logged with the turn
    repeat_of: Optional[int] = None
    # Whether the latest reply reached its token limit, and that limit, for the cut-reply error
    reply_cut: bool = False
    reply_token_limit: int = 0

    # Add fields for budget tracking categories if needed
    # env_interact_used: float = 0.0
    # submit_used: float = 0.0
    # user_patience_used: float = 0.0

    # You might add methods here for updating status, budget, etc.
    def add_turn_log(self, thought: str, interaction_object: str, action: str, observation: str, reward: float, budget_info: Dict):
        """Adds a log entry for the completed turn."""
        self.interaction_history.append({
            "turn": self.current_turn,
            "phase": self.current_phase,
            "thought": thought,
            "interaction_object": interaction_object,
            "action": action,
            "observation": observation,
            "reward": reward, # Reward *received* in this turn (usually 0 unless it's the final submit)
            "budget_after_action": budget_info
        })
        if self.repeat_of is not None:
            self.interaction_history[-1]["repeat_of"] = self.repeat_of
            self.repeat_of = None

    def get_full_interaction_prompt(
        self, context_mode: str = "transcript", thoughts_kept: int = 1,
        plan: bool = False, gaps: bool = False,
    ) -> str:
        """Build the agent's prompt for its next turn in the given context layout."""
        return build_prompt(
            self.current_prompt, self.interaction_history, context_mode, thoughts_kept, plan, gaps
        )
