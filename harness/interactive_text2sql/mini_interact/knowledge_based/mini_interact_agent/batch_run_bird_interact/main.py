import sys
import os
import json
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple, Optional
import jsonlines
from tqdm import tqdm
import math # For ceil
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

from ..src.llm_utils.call_api_batch import collect_response_from_api, load_jsonl
from ..src.config.db_config import set_global_db_config, reset_global_db_config
from .sample_status import SampleStatus
# The pricing and format rules are shared with the training loop
from .action_rules import (
    ACTION_COSTS, WRONG_FORMAT_COST, USER_ACTIONS, ENVIRONMENT_ACTIONS,
    BUDGET_DEPLETED, FORMAT_ERRORS, TURN_LIMIT,
    DEFAULT_ENV_INTERACT_BUDGET, DEFAULT_SUBMIT_BUDGET,
    calculate_initial_budget, update_budget,
    owning_object, handle_misrouted_action,
    is_unreadable_user_action, handle_unreadable_action,
    run_environment_action, handle_missing_action,
)
from interactive_text2sql.model_settings import chat_template_kwargs
from interactive_text2sql import template_simulator
from interactive_text2sql.ledger import (
    CONTEXT_OVERFLOW, MAX_FORMAT_ERROR_STREAK, MAX_SUBMISSIONS, PROVIDER_REFUSAL, Ledger, summarize,
)
from . import action_handler as pg_handler
from . import action_handler_sqlite as sqlite_handler
from . import context
from .prompt_utils import (
    build_initial_agent_prompt,
    get_agent_prompt_for_turn,
    close_stopped_action,
    has_action,
    ACTION_CLOSE,
    parse_agent_response,
    build_user_encoder_prompt, # Assuming encoder/decoder for user sim
    build_user_decoder_prompt,
    is_echoed_action,
    parse_encoder_response
)

# Set up logger (consider using a more robust logging setup)
import logging

def setup_logging(verbose: bool = False, log_level: str = "INFO", log_file: str = None):
    """Configure logging with the specified verbosity and level.

    Args:
        verbose: Whether to enable verbose logging
        log_level: The logging level to use
        log_file: Path to the log file. If None, will use 'batch_evaluation.log' in current directory
    """
    # Convert string log level to logging constant
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    # Set up handlers
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        # Ensure the log directory exists
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    else:
        handlers.append(logging.FileHandler('batch_evaluation.log'))

    # Set up basic logging configuration
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(levelname)s - %(message)s',  # Simplified format
        handlers=handlers,
        force=True
    )

    # Set up module loggers with appropriate levels
    if verbose:
        # Verbose mode - show everything
        logging.getLogger('src.llm_utils').setLevel(logging.DEBUG)
        logging.getLogger('batch_run_bird_interact').setLevel(logging.DEBUG)
        logging.getLogger('urllib3').setLevel(logging.DEBUG)
        logging.getLogger('google.auth').setLevel(logging.DEBUG)
    else:
        # Normal mode - only show important information
        logging.getLogger('src.llm_utils').setLevel(logging.WARNING)
        logging.getLogger('batch_run_bird_interact').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
        logging.getLogger('google.auth').setLevel(logging.WARNING)
        # Disable tqdm output when not verbose
        tqdm.monitor_interval = 0

logger = logging.getLogger(__name__)

# How vLLM, OpenAI and llama.cpp word a request that exceeds the model's context
CONTEXT_OVERFLOW_ERROR = re.compile(
    r"maximum context length|context_length_exceeded|exceeds the available context size"
    r"|prompt is too long",
    re.IGNORECASE,
)


def is_context_overflow(response: Optional[str]) -> bool:
    """Return whether a failed call's error says the prompt outgrew the model's context."""
    return bool(response) and bool(CONTEXT_OVERFLOW_ERROR.search(response))


def record_model_calls(raw_output_path: str, statuses: List[SampleStatus], role: str) -> None:
    """Add each call in a raw response file to its task's ledger under the given role."""
    by_idx = {status.idx: status for status in statuses}
    try:
        with jsonlines.open(raw_output_path, mode='r') as reader:
            for item in reader:
                status = by_idx.get(item.get('id'))
                if status is not None:
                    failed = bool(item.get('error'))
                    overflow = failed and is_context_overflow(item.get('response'))
                    refused = failed and not overflow and bool(item.get('refused'))
                    status.ledger.record_call(
                        role, item.get('token_usage'), item.get('latency_seconds'),
                        failed=failed and not overflow and not refused, overflow=overflow,
                        refused=refused,
                    )
    except FileNotFoundError:
        logger.error(f"No raw response file at {raw_output_path}, so its calls are not in the ledger.")


# The model settings of the current run, saved with its metrics so results can be traced to them
RUN_SETTINGS: Dict[str, Any] = {}


# The simulator check validated the simulator at these settings, so reported runs use them unless a run overrides them
SIMULATOR_DEFAULTS = {"reasoning_effort": "none", "temperature": 0.0}


def request_options(args, role: str) -> Dict[str, Any]:
    """Return the reasoning effort and temperature requested for the agent or the simulator.

    A GPT-6 simulator such as gpt-6-luna given neither setting gets the validated defaults, so every
    launcher runs the same simulated user.
    """
    options = {
        "reasoning_effort": getattr(args, f"{role}_reasoning_effort", None),
        "temperature": getattr(args, f"{role}_temperature", None),
    }
    model = getattr(args, "user_model", "") or ""
    unset = options["reasoning_effort"] is None and options["temperature"] is None
    if role == "user" and unset and model.startswith("gpt-6"):
        options = dict(SIMULATOR_DEFAULTS)
    return options


def git_commit() -> Optional[str]:
    """Return the checked-out commit of this code, or None outside a git checkout."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    return result.stdout.strip() or None


def file_sha256(path: str) -> Optional[str]:
    """Return a file's SHA-256, which identifies the task file and answer key a run used."""
    try:
        with open(path, "rb") as file:
            return hashlib.sha256(file.read()).hexdigest()
    except OSError:
        return None


def agent_guidance(args) -> str:
    """Return the teacher guidance text named by --agent_guidance_file, or an empty string."""
    path = getattr(args, "agent_guidance_file", None)
    return Path(path).read_text(encoding="utf-8") if path else ""


def run_settings(args) -> Dict[str, Any]:
    """Return every setting that can change a run's results, to be saved with its metrics."""
    # The template simulator calls no model, so no simulator model or prompt applies to the run
    template = args.user_sim_mode == "template"
    return {
        "agent_model": args.agent_model,
        "user_model": None if template else args.user_model,
        "user_sim_mode": args.user_sim_mode,
        "user_sim_prompt_version": template_simulator.VERSION if template else args.user_sim_prompt_version,
        "user_patience_budget": args.user_patience_budget,
        "agent_request": request_options(args, "agent"),
        "user_request": {} if template else request_options(args, "user"),
        # Sent only to a locally served model, where it turns thinking on or off
        "local_chat_template_kwargs": chat_template_kwargs(),
        "max_submissions": MAX_SUBMISSIONS,
        "max_turns": args.max_turns,
        "agent_max_tokens": args.agent_max_tokens,
        "user_max_tokens": args.user_max_tokens,
        "context_mode": getattr(args, "context_mode", "transcript"),
        "thoughts_kept": getattr(args, "thoughts_kept", 1),
        "brief_thoughts": getattr(args, "brief_thoughts", False),
        "short_prompt": getattr(args, "short_prompt", False),
        "memory_plan": getattr(args, "memory_plan", False),
        "memory_gaps": getattr(args, "memory_gaps", False),
        "agent_guidance_file": getattr(args, "agent_guidance_file", None),
        "agent_guidance_sha256": hashlib.sha256(agent_guidance(args).encode()).hexdigest() if agent_guidance(args) else None,
        "data_path": args.data_path,
        "data_sha256": file_sha256(args.data_path),
        "git_commit": git_commit(),
    }




def save_progress(output_path: str, all_statuses: List[SampleStatus]):
    """Replace the checkpoint atomically so a killed job keeps the previous turn."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=os.path.dirname(os.path.abspath(output_path)),
            prefix='.checkpoint-', suffix='.tmp', delete=False,
        ) as file:
            temporary_path = file.name
            with jsonlines.Writer(file) as writer:
                for status in all_statuses:
                    writer.write({**status.__dict__, "ledger": status.ledger.to_dict()})
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, output_path)
        logger.debug(f"Progress saved to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save progress to {output_path}: {e}")
        raise
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)

def load_progress(output_path: str) -> Optional[List[SampleStatus]]:
    """Loads the sample statuses from a JSONL file.

    Args:
        output_path: Path to the JSONL file containing the saved statuses

    Returns:
        List of SampleStatus objects if file exists and is valid, None otherwise
    """
    if not os.path.exists(output_path):
        logger.warning(f"No saved progress file found at {output_path}")
        return None

    if os.path.getsize(output_path) == 0:
        logger.warning(f"Progress file {output_path} exists but is empty")
        return None

    try:
        all_statuses = []
        with jsonlines.open(output_path, mode='r') as reader:
            for item in reader:
                # Basic validation of required fields
                if 'idx' not in item or 'original_data' not in item:
                    logger.warning(f"Skipping invalid status entry: missing required fields")
                    continue

                # Ensure original_data is present and contains essential fields
                original_data = item.get('original_data', {})
                if not original_data or 'selected_database' not in original_data:
                    logger.warning(f"Skipping status entry with ID {item.get('idx')}: invalid original_data")
                    continue

                # Convert dict back to SampleStatus with proper default values
                try:
                    status = SampleStatus(
                        idx=item['idx'],
                        original_data=original_data,
                        current_prompt=item.get('current_prompt', ''),
                        interaction_history=item.get('interaction_history', []),
                        remaining_budget=item.get('remaining_budget', 0.0),
                        total_budget=item.get('total_budget', 0.0),
                        phase1_completed=item.get('phase1_completed', False),
                        phase2_completed=item.get('phase2_completed', False),
                        task_finished=item.get('task_finished', False),
                        current_turn=item.get('current_turn', 0),
                        current_phase=item.get('current_phase', 1),
                        last_agent_response=item.get('last_agent_response'),
                        parsed_action_object=item.get('parsed_action_object'),
                        parsed_action=item.get('parsed_action'),
                        parsed_thought=item.get('parsed_thought'),
                        last_observation=item.get('last_observation'),
                        last_reward=item.get('last_reward'),
                        last_user_response=item.get('last_user_response'),
                        force_submit=item.get('force_submit', False),
                        successful_phase1_sql=item.get('successful_phase1_sql'),
                        ledger=Ledger.from_dict(item.get('ledger'))
                    )
                    all_statuses.append(status)
                except Exception as e:
                    logger.warning(f"Failed to create SampleStatus from entry with ID {item.get('idx')}: {e}")
                    continue

        if not all_statuses:
            logger.warning(f"No valid sample statuses found in {output_path}")
            return None

        # Verify all required statuses are loaded
        # You might need to adjust this validation based on your specific requirements
        logger.debug(f"Loaded {len(all_statuses)} sample statuses from {output_path}")

        # Ensure statuses are sorted by idx for consistency
        all_statuses.sort(key=lambda s: s.idx)

        # Make a backup of the file before proceeding
        backup_path = f"{output_path}.bak"
        try:
            import shutil
            shutil.copy2(output_path, backup_path)
            logger.debug(f"Created backup of progress file at {backup_path}")
        except Exception as e:
            logger.warning(f"Failed to create backup of progress file: {e}")

        return all_statuses
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error in progress file {output_path}: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to load progress from {output_path}: {e}")
        return None

def calculate_metrics(all_statuses: List[SampleStatus]) -> Dict[str, Any]:
    # TODO NOT CORRECT TO CALCULATE REWARD
    """Calculate final metrics for the evaluation run."""
    total_samples = len(all_statuses)
    if total_samples == 0:
        return {
            "total_samples": 0,
            "error": "No samples processed"
        }

    # Initialize counters
    completed_samples = 0
    phase1_completed = 0
    phase2_completed = 0
    total_turns = 0
    total_reward = 0.0
    samples_by_turn_count = {}  # Distribution of turns taken
    samples_by_reward = {}      # Distribution of rewards

    for status in all_statuses:
        # Count completions
        if status.task_finished:
            completed_samples += 1
            if status.phase1_completed:
                phase1_completed += 1
            if status.phase2_completed:
                phase2_completed += 1

        # Count turns (only for completed samples or samples that reached max turns)
        turns_taken = status.current_turn
        total_turns += turns_taken
        samples_by_turn_count[turns_taken] = samples_by_turn_count.get(turns_taken, 0) + 1

        # Track rewards
        if status.task_finished:
            if status.last_reward == None:
                status.last_reward = 0.0
            total_reward += status.last_reward
            reward_bucket = int(status.last_reward)  # Round down to nearest integer
            samples_by_reward[reward_bucket] = samples_by_reward.get(reward_bucket, 0) + 1

    # Calculate averages and rates
    completion_rate = completed_samples / total_samples if total_samples > 0 else 0
    phase1_rate = phase1_completed / total_samples if total_samples > 0 else 0
    phase2_rate = phase2_completed / total_samples if total_samples > 0 else 0
    avg_turns = total_turns / total_samples if total_samples > 0 else 0
    avg_reward = total_reward / completed_samples if completed_samples > 0 else 0

    return {
        "total_samples": total_samples,
        "completion_rate": completion_rate,
        "phase1_completion_rate": phase1_rate,
        "phase2_completion_rate": phase2_rate,
        "avg_turns": avg_turns,
        "avg_reward": avg_reward,
        "total_reward": total_reward,
        "turn_distribution": dict(sorted(samples_by_turn_count.items())),
        "reward_distribution": dict(sorted(samples_by_reward.items())),
        "completed_samples": completed_samples,
        "phase1_completed": phase1_completed,
        "phase2_completed": phase2_completed,
        "ledger": summarize([status.ledger for status in all_statuses]),
        "settings": RUN_SETTINGS
    }

def print_metrics(metrics: Dict[str, Any]) -> None:
    """Print metrics in a readable format."""
    print("\n=== Evaluation Metrics ===")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"Completion Rate: {metrics['completion_rate']:.1%}")
    print(f"Phase 1 Completion Rate: {metrics['phase1_completion_rate']:.1%}")
    print(f"Phase 2 Completion Rate: {metrics['phase2_completion_rate']:.1%}")
    print(f"Average Turns: {metrics['avg_turns']:.1f}")
    print(f"Average Reward: {metrics['avg_reward']:.1f}")
    print(f"Total Reward: {metrics['total_reward']:.1f}")

    ledger = metrics.get("ledger", {})
    if ledger.get("tasks"):
        print("\nCost Ledger:")
        print(f"Scored tasks: {ledger['scored_tasks']} of {ledger['tasks']}, {ledger['infrastructure_failures']} stopped by failed model calls")
        print(f"Success: {ledger['success_rate']:.1%}, first submission: {ledger['first_submission_success_rate']:.1%}")
        print(f"Mean cost: {ledger['mean_cost']:.2f} of a mean budget of {ledger['mean_budget']:.2f}, {ledger['overspent_tasks']} tasks overspent")
        print(f"Mean training reward: {ledger['mean_reward']:.3f}")
        print(f"Per task: {ledger['mean_questions']:.1f} questions, {ledger['mean_executions']:.1f} executions, {ledger['mean_submissions']:.1f} submissions")
        print(f"Format errors: {ledger['malformed_actions']}, of which {ledger['misrouted_actions']} sent to the wrong object in {ledger['tasks_with_misrouted_actions']} tasks")
        if ledger.get("ended_by"):
            print(f"Ended early: {ledger['ended_by']}")
        if ledger.get("provider_refusals"):
            print(f"Refused by the model provider: {ledger['provider_refusals']} tasks, scored as failed and skipped by reruns")
        for role in ("agent", "simulator"):
            usage = ledger[role]
            print(f"{role.capitalize()}: {usage['calls']} calls, {usage['input_tokens']} input and {usage['output_tokens']} output tokens, largest prompt {usage['peak_input_tokens']} tokens, {usage['seconds']:.0f} s")

    print("\nTurn Distribution:")
    for turns, count in metrics['turn_distribution'].items():
        print(f"  {turns} turns: {count} samples")

    print("\nReward Distribution:")
    for reward, count in metrics['reward_distribution'].items():
        print(f"  {reward} points: {count} samples")

# The layout settings and their defaults, for callers that build the arguments themselves
LAYOUT_DEFAULTS = {
    "context_mode": "transcript",
    "thoughts_kept": 1,
    "brief_thoughts": False,
    "short_prompt": False,
    "memory_plan": False,
    "memory_gaps": False,
}


def run_batch_evaluation(args):
    """
    Main function to run the batch evaluation.
    """
    for name, default in LAYOUT_DEFAULTS.items():
        if not hasattr(args, name):
            setattr(args, name, default)
    # Disable tqdm output if not verbose
    if not args.verbose:
        tqdm.monitor_interval = 0
        tqdm_kwargs = {'disable': True}
    else:
        tqdm_kwargs = {}

    # Log only important startup information
    logger.warning("=== Starting Batch Evaluation ===")
    logger.warning(f"Configuration:")
    logger.warning(f"- Agent Model: {args.agent_model}")
    logger.warning(f"- User Model: {args.user_model} (mode: {args.user_sim_mode})")
    logger.warning(f"- Processing {args.limit if args.limit else 'all'} samples from index {args.start_index} (actual index: {args.start_actual_index})")
    logger.warning(f"- Max turns: {args.max_turns}, Threads: {args.num_threads}")
    logger.warning(f"- User patience budget: {args.user_patience_budget}")
    logger.warning(f"- Log level: {args.log_level}")
    if args.debug:
        logger.warning("DEBUG MODE: Will directly submit solution SQLs to test handlers")
    if args.resume:
        logger.warning("Resuming from previous run")

    # Determine base path for data loading
    data_path_base = os.path.dirname(args.data_path)

    # Select action handler backend and bind references (no mid-function imports)
    if args.mini_interact:
        handler = sqlite_handler
        def _resolve_db_identifier(db_name: str, record: Dict[str, Any]):
            explicit = record.get('db_file_path') if isinstance(record, dict) else None
            return explicit if explicit else os.path.join(data_path_base, db_name, f"{db_name}.sqlite")
    else:
        handler = pg_handler
        def _resolve_db_identifier(db_name: str, record: Dict[str, Any]):
            return db_name

    execute_env_action = handler.execute_env_action
    execute_submit_action = handler.execute_submit_action
    _schema_cache = handler._schema_cache
    load_db_data_if_needed = handler.load_db_data_if_needed
    close_db_connection = handler.close_db_connection

    # Check if resuming from existing run
    all_statuses = None
    resume_turn = 0
    if args.resume and os.path.exists(args.output_path):
        logger.warning(f"Attempting to resume from: {args.output_path}")
        all_statuses = load_progress(args.output_path)
        if all_statuses:
            logger.warning(f"Successfully loaded {len(all_statuses)} statuses from previous run")
            completed_turns = [s.current_turn for s in all_statuses]
            if completed_turns:
                resume_turn = max(completed_turns)
                logger.warning(f"Resuming from turn {resume_turn}")

                # Generate current metrics for the loaded state
                logger.warning("Generating metrics for current state...")
                current_metrics = calculate_metrics(all_statuses)
                print_metrics(current_metrics)

                # Save current metrics
                resume_metrics_path = f"{os.path.splitext(args.output_path)[0]}_resume_metrics.json"
                with open(resume_metrics_path, 'w') as f:
                    json.dump(current_metrics, f, indent=2)
                logger.warning(f"Resume metrics saved to: {resume_metrics_path}")
        else:
            logger.warning("Failed to load progress data. Starting from beginning.")

    # If not resuming or failed to resume, initialize from scratch
    if all_statuses is None:
        # 1. Load Data
        logger.debug(f"Loading data from: {args.data_path}")
        all_samples_data = load_jsonl(args.data_path)

        # Apply limit and start_index
        start_index = args.start_index if args.start_index >= 0 else 0
        end_index = len(all_samples_data)
        if args.limit is not None and args.limit > 0:
            end_index = min(start_index + args.limit, len(all_samples_data))

        if start_index >= len(all_samples_data):
            logger.error(f"Start index {start_index} is out of bounds for data length {len(all_samples_data)}.")
            return

        samples_to_process_data = all_samples_data[start_index:end_index]
        logger.debug(f"Processing {len(samples_to_process_data)} samples (index {start_index} to {end_index-1}).")

        # 2. Initialize Sample Statuses
        all_statuses = []
        for i, record in enumerate(samples_to_process_data):
            actual_idx = start_index + i + args.start_actual_index
            total_budget, remaining_budget = calculate_initial_budget(record, args.user_patience_budget)
            status = SampleStatus(
                idx=actual_idx,
                original_data=record,
                remaining_budget=remaining_budget,
                total_budget=total_budget,
                ledger=Ledger(budget=total_budget)
            )
            # Build and store the initial prompt (Turn 0)
            # The initial prompt is stored in status.current_prompt
            env_type = "mini_interact" if args.mini_interact else "bird_interact_sql"
            build_initial_agent_prompt(status, {"total_budget": total_budget, "remaining_budget": remaining_budget}, env_type, args.context_mode, args.thoughts_kept, args.brief_thoughts, args.short_prompt, args.memory_plan, args.memory_gaps, agent_guidance(args))
            # Initial prompts are not directly sent to API here, but stored in status
            # The first API call will use get_agent_prompt_for_turn which returns this initial prompt
            all_statuses.append(status)

        # Ensure output directory exists before saving
        output_dir = os.path.dirname(args.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        # Initial save (contains original data and initial budget)
        save_progress(args.output_path, all_statuses)
        resume_turn = 0

    # The action handler reads the layout from each task, also after a resume
    for status in all_statuses:
        status.context_mode = args.context_mode

    # Debug mode: Directly submit solution SQLs to test handlers
    if args.debug:
        logger.warning("=== DEBUG MODE: Directly submitting solution SQLs ===")
        for status in all_statuses:
            record = status.original_data

            # Phase 1: Submit sol_sql
            sol_sql_phase1 = record.get('sol_sql', '')
            if isinstance(sol_sql_phase1, list):
                sol_sql_phase1 = '\n'.join(sol_sql_phase1) if sol_sql_phase1 else ''
            elif not isinstance(sol_sql_phase1, str):
                sol_sql_phase1 = str(sol_sql_phase1) if sol_sql_phase1 else ''

            if sol_sql_phase1:
                # Test execute() action first
                logger.warning(f"Sample {status.idx}: Testing execute() with Phase 1 solution SQL...")
                execute_action = f"execute({sol_sql_phase1})"
                exec_observation, exec_success = execute_env_action(execute_action, status, data_path_base)
                if exec_success:
                    logger.warning(f"Sample {status.idx}: execute() PASSED - {exec_observation[:100]}...")
                else:
                    logger.warning(f"Sample {status.idx}: execute() FAILED - {exec_observation}")

                # Now test submit() action
                logger.warning(f"Sample {status.idx}: Submitting Phase 1 solution SQL...")
                observation, reward, p1_comp, p2_comp, finished = execute_submit_action(sol_sql_phase1, status, data_path_base)
                status.ledger.record_submission(bool(p1_comp))
                status.phase1_completed = p1_comp
                status.phase2_completed = p2_comp
                status.last_reward = reward if reward is not None else 0.0
                status.last_observation = observation if isinstance(observation, str) else str(observation)
                status.current_turn = 1

                if p1_comp:
                    status.current_phase = 1
                    logger.warning(f"Sample {status.idx}: Phase 1 PASSED (Reward: {reward})")

                    # Phase 2: Submit follow_up sol_sql if exists
                    if 'follow_up' in record and record['follow_up']:
                        follow_up = record['follow_up']
                        sol_sql_phase2 = follow_up.get('sol_sql', '')
                        if isinstance(sol_sql_phase2, list):
                            sol_sql_phase2 = '\n'.join(sol_sql_phase2) if sol_sql_phase2 else ''
                        elif not isinstance(sol_sql_phase2, str):
                            sol_sql_phase2 = str(sol_sql_phase2) if sol_sql_phase2 else ''

                        if sol_sql_phase2:
                            logger.warning(f"Sample {status.idx}: Submitting Phase 2 solution SQL...")
                            status.current_phase = 2
                            observation, reward, p1_comp, p2_comp, finished = execute_submit_action(sol_sql_phase2, status, data_path_base)
                            status.phase1_completed = p1_comp
                            status.phase2_completed = p2_comp
                            status.last_reward = reward if reward is not None else 0.0
                            status.last_observation = observation if isinstance(observation, str) else str(observation)
                            status.current_turn = 2

                            if p2_comp:
                                logger.warning(f"Sample {status.idx}: Phase 2 PASSED (Reward: {reward})")
                                status.task_finished = True
                            else:
                                logger.warning(f"Sample {status.idx}: Phase 2 FAILED: {observation}")
                                status.task_finished = True  # Mark as finished even if failed
                        else:
                            logger.warning(f"Sample {status.idx}: No Phase 2 solution SQL found")
                            status.task_finished = True
                    else:
                        logger.warning(f"Sample {status.idx}: No follow_up found, task finished after Phase 1")
                        status.task_finished = True
                else:
                    logger.warning(f"Sample {status.idx}: Phase 1 FAILED: {observation}")
                    status.task_finished = True  # Mark as finished even if failed
            else:
                logger.warning(f"Sample {status.idx}: No Phase 1 solution SQL found")
                status.task_finished = True

        # Save debug results
        save_progress(args.output_path, all_statuses)

        # Calculate and report metrics
        logger.warning("=== DEBUG MODE: Calculating metrics ===")
        metrics = calculate_metrics(all_statuses)
        print_metrics(metrics)

        # Save metrics
        metrics_path = f"{os.path.splitext(args.output_path)[0]}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.warning(f"Debug metrics saved to: {metrics_path}")

        # Close database connections
        logger.warning("Closing database connections...")
        connected_dbs = set(s.original_data['selected_database'] for s in all_statuses)
        for db_name in connected_dbs:
            record = next((s.original_data for s in all_statuses if s.original_data['selected_database'] == db_name), {})
            identifier = _resolve_db_identifier(db_name, record)
            close_db_connection(identifier)

        logger.warning("=== DEBUG MODE: Complete ===")
        return

    # 3. Main Processing Loop (Turn-based)
    current_turn = resume_turn
    # Check if there are any active samples
    active_samples_exist = any(not s.task_finished for s in all_statuses)

    if not active_samples_exist:
        logger.warning("No active samples remaining. All samples are already complete.")
        # Calculate and report metrics for the completed run
        metrics = calculate_metrics(all_statuses)
        print_metrics(metrics)

        # Save metrics to a separate file
        metrics_path = f"{os.path.splitext(args.output_path)[0]}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.warning(f"Metrics saved to: {metrics_path}")
        return

    logger.debug(f"Starting processing from turn {current_turn + 1}")
    while current_turn < args.max_turns and active_samples_exist:
        logger.warning(f"--- Starting Turn {current_turn + 1} ---")
        turn_start_time = time.time()

        # 3.1 Identify active samples
        active_statuses = [s for s in all_statuses if not s.task_finished]
        if not active_statuses:
            logger.warning("No active samples remaining. Finishing evaluation.")
            active_samples_exist = False
            break
        logger.warning(f"Active samples this turn: {len(active_statuses)}")

        # --- Agent Turn ---
        # 3.2 Prepare agent prompts
        agent_prompts = []
        agent_api_data = []
        prompt_map = {} # Map api_data index back to sample status index

        for i, status in enumerate(active_statuses):
            status.current_turn = current_turn + 1 # Update turn number
            # A resumed run with a higher turn limit continues tasks the earlier limit stopped
            if status.ledger.ended_by == TURN_LIMIT:
                status.ledger.ended_by = None
            full_prompt = get_agent_prompt_for_turn(status, args.context_mode, args.thoughts_kept, args.memory_plan, args.memory_gaps)
            agent_prompts.append(full_prompt)
            # Create data structure for call_api_batch
            api_data_item = {"prompt": full_prompt, "id": status.idx} # Use sample idx as id
            agent_api_data.append(api_data_item)
            prompt_map[i] = status.idx # api_data index -> original status index

        # 3.3 Batch call agent API
        logger.debug(f"Sending {len(agent_prompts)} prompts to agent model: {args.agent_model}")
        agent_api_start_time = time.time()
        # Decide output path for raw agent responses
        raw_agent_output = args.agent_output_path if args.agent_output_path else f"{args.output_path}.agent_raw_turn_{current_turn+1}.jsonl"
        # Assuming collect_response_from_api is adapted to write results keyed by the 'id' provided
        collect_response_from_api(
            prompt_list=[item['prompt'] for item in agent_api_data], # Explicitly pass prompts
            model_name=args.agent_model,
            data_list=agent_api_data, # Pass data with prompts and IDs
            output_path=raw_agent_output,
            request_options=request_options(args, 'agent'),
            num_threads=args.num_threads,
            max_tokens=args.agent_max_tokens,
            fail_on_error=args.fail_on_api_error,
            # Stopping at the closing action tag keeps the model from writing further turns by itself
            stop=["Observation:", "\nObservation:", "Observation: ", ACTION_CLOSE]
            # start_index=0 # Process all active prompts
        )
        agent_api_duration = time.time() - agent_api_start_time
        record_model_calls(raw_agent_output, active_statuses, "agent")
        logger.debug(f"Agent API calls completed in {agent_api_duration:.2f} seconds.")

        # 3.4 Load and Parse agent responses
        # Load results from the temporary file created by collect_response_from_api
        agent_results = {}
        try:
            with jsonlines.open(raw_agent_output, mode='r') as reader:
                 for item in reader:
                     agent_results[item['id']] = item # Store by sample idx
        except FileNotFoundError:
            logger.error(f"Agent raw output file not found: {raw_agent_output}. Cannot proceed this turn.")
            # Handle this error - maybe retry or mark samples as failed? For now, break.
            # Set all status to end and count as failed
            for status in active_statuses:
                status.task_finished = True
                status.last_observation = "Error: No response from agent model."
                status.add_turn_log(status.parsed_thought, status.parsed_action_object, status.parsed_action, status.last_observation, 0.0, {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget})
            break
        except Exception as e:
            logger.error(f"Error reading agent raw output file {raw_agent_output}: {e}")
            break

        logger.debug(f"Parsing {len(agent_results)} agent responses.")
        actions_to_process = {'Environment': [], 'User_ask': [], 'User_submit': []}

        for status in active_statuses:
            if status.idx not in agent_results:
                logger.warning(f"Sample {status.idx}: No response found from agent API call. Marking as finished.")
                status.task_finished = True
                status.last_observation = "Error: No response from agent model."
                continue # Skip processing for this sample

            result_data = agent_results[status.idx]
            status.last_agent_response = result_data.get("response", "Error: Missing response field")
            # The conversation outgrew the agent's context, which is the agent's failure, not the provider's
            if status.ledger.ended_by == CONTEXT_OVERFLOW:
                logger.warning(f"Sample {status.idx}: Agent prompt exceeded the model's context. Task failed.")
                status.last_observation = "[SYSTEM NOTE: The conversation exceeded the model's context. Task failed.]"
                status.task_finished = True
                continue
            # Repeating a refused prompt gets the same refusal, so the task fails as scored
            if status.ledger.ended_by == PROVIDER_REFUSAL:
                logger.warning(f"Sample {status.idx}: The provider refused the agent prompt. Task failed.")
                status.last_observation = "[SYSTEM NOTE: The model provider refused the request. Task failed.]"
                status.task_finished = True
                continue
            # A failed call is not the agent's action, so it is neither parsed nor charged
            if status.ledger.infrastructure_failure:
                logger.error(f"Sample {status.idx}: Agent model call failed. Ending the task for a rerun.")
                status.last_observation = "[SYSTEM NOTE: The model call failed. Task stopped as an infrastructure failure.]"
                status.task_finished = True
                continue
            # TODO: Store token usage if needed: status.token_usage.update(...)

            completion_tokens = (result_data.get("token_usage") or {}).get("completion_tokens") or 0
            cut = completion_tokens >= args.agent_max_tokens
            status.last_agent_response = close_stopped_action(status.last_agent_response, cut)
            # The shared rules read these to refuse a reply that has no finished action
            status.reply_cut = cut
            status.reply_token_limit = args.agent_max_tokens

            # Parse thought, object, action
            thought, obj, action = parse_agent_response(status.last_agent_response)
            status.parsed_thought = thought
            status.parsed_action_object = obj
            status.parsed_action = action


            # A reply with no finished action, or an action sent to the wrong object, is never executed
            if handle_misrouted_action(status, thought, obj, action):
                continue

            # Validate action based on force_submit flag
            if status.force_submit and not action.startswith("submit("):
                logger.warning(f"Sample {status.idx}: Budget depleted, agent action was '{action}'. Overriding to force submit.")
                # How to get a valid SQL for forced submit? Difficult.
                # Option 1: Use last successful SQL? Risky.
                # Option 2: Submit a dummy/error SQL?
                # Option 3: Ask agent for one final attempt with a special prompt? (Adds complexity)
                # For now, let's mark it as an error observation and finish.
                status.last_observation = "[SYSTEM NOTE: Budget depleted. Agent failed to submit. Task failed.]"
                status.task_finished = True
                status.ledger.ended_by = BUDGET_DEPLETED
                # Log the turn even if failed
                status.add_turn_log(thought, obj, action, status.last_observation, 0.0, {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget})
                continue

            # An ask or submit the runner cannot read never reaches the simulator or the scorer
            if handle_unreadable_action(status, thought, obj, action):
                continue

            # 3.5 Update Budget *before* executing action
            budget_depleted = update_budget(status)
            budget_info_after_action = {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget, "force_submit": status.force_submit}


            # 3.6 Group actions
            if obj == "Environment":
                actions_to_process['Environment'].append(status)
            elif obj == "User" and action.startswith("ask("):
                actions_to_process['User_ask'].append(status)
            elif obj == "User" and action.startswith("submit("):
                 # Extract SQL for submission
                sql_match = re.search(r'submit\((.*)\)', action, re.DOTALL)
                if sql_match:
                    sql_to_submit = context.unquote(sql_match.group(1), sql=True)
                    actions_to_process['User_submit'].append((status, sql_to_submit))
                else:
                    logger.warning(f"Sample {status.idx}: Could not parse SQL from submit action: {action}. Treating as error.")
                    status.last_observation = "Error: Invalid submit action format."
                    # Log the turn with error
                    status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info_after_action)

            else:
                logger.warning(f"Sample {status.idx}: Unknown action object/type: Object='{obj}', Action='{action}'")
                status.last_observation = f"Error: Unknown action object or type. The format should be in <thought>...</thought><interaction_object>...</interaction_object><action>...</action>. And the input(s) of action content is/are stricted to STRING ENCLOSED BY SINGLE PAIR OF QUOTES OR \"\"\"YOUR ACTION HERE\"\"\"."
                # Log the turn with error
                status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info_after_action)

        # --- Execute Actions Sequentially ---
        # 3.7 Process Environment Actions
        logger.debug(f"Executing {len(actions_to_process['Environment'])} Environment actions...")
        for status in tqdm(actions_to_process['Environment'], desc="Env Actions", **tqdm_kwargs):
             # Retrieve thought/obj/action stored previously
             thought = status.parsed_thought # Re-use variables for logging
             obj = status.parsed_action_object
             action = status.parsed_action
             logger.debug(f"Sample {status.idx}: Attempting Env Action: {action}")
             budget_info = {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget, "force_submit": status.force_submit}

             action_started = time.time()
             # The handler applies the repeat rule, the failed-lookup note and the layout's result shape
             observation, success = execute_env_action(status.parsed_action, status, data_path_base)
             status.ledger.action_seconds += time.time() - action_started
             observation = observation if isinstance(observation, str) else str(observation)
             status.last_observation = observation if isinstance(observation, str) else str(observation)
             # Add budget info to observation for next agent prompt
             budget_prompt = f"\n\n[SYSTEM NOTE: Remaining budget: {status.remaining_budget:.1f}/{status.total_budget:.1f}]"
             if status.force_submit:
                 budget_prompt += f" Budget depleted. You MUST submit next."
             status.last_observation += budget_prompt

             # Log this part of the turn
             status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info) # Reward is 0 for env actions
             logger.debug(f"Sample {status.idx}: Env Action '{action}' -> Obs: {observation[:100]}...")


        # 3.8 Prepare and Batch Call User Simulator (for 'ask' actions)
        user_ask_statuses = actions_to_process['User_ask']
        if user_ask_statuses:
            logger.debug(f"Processing {len(user_ask_statuses)} User 'ask' actions (mode: {args.user_sim_mode})...")
            user_api_prompts = []
            user_api_data = []
            user_prompt_map = {}
            processed_user_responses = {} # Store final responses {status_idx: response_str}

            # --- Prepare questions --- #
            valid_ask_statuses = []
            questions = {}
            for status in user_ask_statuses:
                question_match = re.search(r'ask\((.*)\)', status.parsed_action, re.DOTALL)
                if question_match:
                    question = context.unquote(question_match.group(1))
                    questions[status.idx] = question
                    valid_ask_statuses.append(status)
                else:
                    logger.warning(f"Sample {status.idx}: Could not parse question from ask action: {status.parsed_action}")
                    status.last_observation = "Error: Invalid ask action format."
                    budget_info = {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget, "force_submit": status.force_submit}
                    status.add_turn_log(status.parsed_action_object, status.parsed_action_object, status.parsed_action, status.last_observation, 0.0, budget_info)

            # --- Execute based on mode --- #
            if valid_ask_statuses:
                if args.user_sim_mode == 'vanilla':
                    # --- Vanilla Mode --- #
                    logger.debug(f"Building {len(valid_ask_statuses)} prompts for vanilla user sim...")
                    for i, status in enumerate(valid_ask_statuses):
                        question = questions[status.idx]
                        # TODO: Implement `build_vanilla_user_prompt` in prompt_utils.py
                        # For now, using a placeholder simple prompt
                        user_sim_prompt = f"The agent asked: {question}. How would you respond simply?"
                        user_api_prompts.append(user_sim_prompt)
                        api_data_item = {"prompt": user_sim_prompt, "id": status.idx}
                        user_api_data.append(api_data_item)
                        user_prompt_map[i] = status.idx

                    if user_api_data:
                        logger.debug(f"Sending {len(user_api_data)} prompts to user model (vanilla): {args.user_model}")
                        user_api_start_time = time.time()
                        raw_user_output = args.user_output_path if args.user_output_path else f"{args.output_path}.user_vanilla_raw_turn_{current_turn+1}.jsonl"

                        collect_response_from_api(
                            prompt_list=[item['prompt'] for item in user_api_data],
                            model_name=args.user_model,
                            data_list=user_api_data,
                            output_path=raw_user_output,
                            request_options=request_options(args, 'user'),
                            num_threads=args.user_num_threads,
                            max_tokens=args.user_max_tokens,
                            fail_on_error=args.fail_on_api_error,
                        )
                        user_api_duration = time.time() - user_api_start_time
                        record_model_calls(raw_user_output, valid_ask_statuses, "simulator")
                        logger.debug(f"Vanilla User API calls completed in {user_api_duration:.2f} seconds.")

                        # Load results
                        try:
                            with jsonlines.open(raw_user_output, mode='r') as reader:
                                for item in reader:
                                    processed_user_responses[item['id']] = item.get("response", "Error: Missing response field")
                        except Exception as e:
                            logger.error(f"Error reading vanilla user output file {raw_user_output}: {e}")
                            # Mark samples with errors
                            for status in valid_ask_statuses:
                                if status.idx not in processed_user_responses:
                                    processed_user_responses[status.idx] = f"Error reading vanilla user response file: {e}"

                elif args.user_sim_mode == 'encoder_decoder':
                    # --- Encoder/Decoder Mode --- #
                    # Step 1: Call Encoder
                    logger.debug(f"Building {len(valid_ask_statuses)} prompts for user encoder...")
                    encoder_api_data = []
                    encoder_prompt_map = {}
                    for i, status in enumerate(valid_ask_statuses):
                        question = questions[status.idx]
                        db_name = status.original_data['selected_database']
                        load_db_data_if_needed(db_name, data_path_base) # Ensure schema is loaded
                        db_schema = _schema_cache.get(db_name, "Schema not available")
                        encoder_prompt = build_user_encoder_prompt(question, status, db_schema, args.user_sim_prompt_version)
                        api_data_item = {"prompt": encoder_prompt, "id": status.idx}
                        encoder_api_data.append(api_data_item)
                        encoder_prompt_map[i] = status.idx

                    encoder_results = {}
                    if encoder_api_data:
                        # Use user_model for encoder by default, add --encoder_model arg if needed later
                        encoder_model = args.user_model
                        logger.debug(f"Sending {len(encoder_api_data)} prompts to user encoder model: {encoder_model}")
                        encoder_api_start_time = time.time()
                        raw_encoder_output = args.user_output_path if args.user_output_path else f"{args.output_path}.user_encoder_raw_turn_{current_turn+1}.jsonl"

                        collect_response_from_api(
                            prompt_list=[item['prompt'] for item in encoder_api_data],
                            model_name=encoder_model,
                            data_list=encoder_api_data,
                            output_path=raw_encoder_output,
                            request_options=request_options(args, 'user'),
                            num_threads=args.user_num_threads,
                            max_tokens=args.user_max_tokens,
                            fail_on_error=args.fail_on_api_error,
                        )
                        encoder_api_duration = time.time() - encoder_api_start_time
                        record_model_calls(raw_encoder_output, valid_ask_statuses, "simulator")
                        logger.debug(f"User Encoder API calls completed in {encoder_api_duration:.2f} seconds.")

                        # Load and parse encoder results
                        try:
                            with jsonlines.open(raw_encoder_output, mode='r') as reader:
                                for item in reader:
                                    raw_response = item.get("response", "")
                                    parsed_action = parse_encoder_response(raw_response)
                                    encoder_results[item['id']] = parsed_action # Store {status_idx: parsed_action_label}
                        except Exception as e:
                            logger.error(f"Error reading/parsing encoder output file {raw_encoder_output}: {e}")
                            # Mark samples with errors - they won't proceed to decoder
                            for status in valid_ask_statuses:
                                if status.idx not in encoder_results:
                                    processed_user_responses[status.idx] = f"Error processing encoder response: {e}"

                    # Step 2: Prepare and Call Decoder
                    decoder_api_data = []
                    decoder_prompt_map = {}
                    logger.debug(f"Building prompts for user decoder...")
                    for i, status in enumerate(valid_ask_statuses):
                        if status.idx in encoder_results:
                            question = questions[status.idx]
                            encoder_action = encoder_results[status.idx]
                            status.last_encoder_action = encoder_action # Store for logging/debug

                            db_name = status.original_data['selected_database']
                            load_db_data_if_needed(db_name, data_path_base) # Ensure schema is loaded
                            db_schema = _schema_cache.get(db_name, "Schema not available")
                            decoder_prompt = build_user_decoder_prompt(question, encoder_action, status, db_schema, args.user_sim_prompt_version)
                            api_data_item = {"prompt": decoder_prompt, "id": status.idx}
                            decoder_api_data.append(api_data_item)
                            decoder_prompt_map[i] = status.idx
                        # else: Samples that failed encoder step are skipped

                    if decoder_api_data:
                        decoder_model = args.user_model
                        logger.debug(f"Sending {len(decoder_api_data)} prompts to user decoder model: {decoder_model}")
                        decoder_api_start_time = time.time()
                        raw_decoder_output = args.user_output_path if args.user_output_path else f"{args.output_path}.user_decoder_raw_turn_{current_turn+1}.jsonl"

                        collect_response_from_api(
                            prompt_list=[item['prompt'] for item in decoder_api_data],
                            model_name=decoder_model,
                            data_list=decoder_api_data,
                            output_path=raw_decoder_output,
                            request_options=request_options(args, 'user'),
                            num_threads=args.user_num_threads,
                            max_tokens=args.user_max_tokens,
                            fail_on_error=args.fail_on_api_error,
                        )
                        decoder_api_duration = time.time() - decoder_api_start_time
                        record_model_calls(raw_decoder_output, valid_ask_statuses, "simulator")
                        logger.debug(f"User Decoder API calls completed in {decoder_api_duration:.2f} seconds.")

                        # Load decoder results
                        try:
                            with jsonlines.open(raw_decoder_output, mode='r') as reader:
                                for item in reader:
                                     # Ensure we only overwrite if decoder was successful
                                     if item['id'] not in processed_user_responses:
                                         processed_user_responses[item['id']] = item.get("response", "Error: Missing decoder response field")
                        except Exception as e:
                            logger.error(f"Error reading decoder output file {raw_decoder_output}: {e}")
                            # Mark samples that expected a decoder response but didn't get one
                            for status in valid_ask_statuses:
                                if status.idx in decoder_prompt_map and status.idx not in processed_user_responses:
                                    processed_user_responses[status.idx] = f"Error reading decoder response file: {e}"

                        # A decoder reply that is only the encoder's action, such as labeled("term"),
                        # is asked once more; a plain retry answered 7 of 8 such prompts, and one that
                        # echoes again gets the out-of-scope reply instead of an unusable string
                        echoed = [item for item in decoder_api_data
                                  if is_echoed_action(processed_user_responses.get(item['id']))]
                        if echoed:
                            retry_output = f"{args.output_path}.user_decoder_retry_turn_{current_turn+1}.jsonl"
                            collect_response_from_api(
                                prompt_list=[item['prompt'] for item in echoed],
                                model_name=decoder_model,
                                data_list=echoed,
                                output_path=retry_output,
                                request_options=request_options(args, 'user'),
                                num_threads=args.user_num_threads,
                                max_tokens=args.user_max_tokens,
                                fail_on_error=args.fail_on_api_error,
                            )
                            record_model_calls(retry_output, valid_ask_statuses, "simulator")
                            retried = {}
                            with jsonlines.open(retry_output, mode='r') as reader:
                                for item in reader:
                                    retried[item['id']] = item.get("response")
                            for item in echoed:
                                reply = retried.get(item['id'])
                                processed_user_responses[item['id']] = (
                                    template_simulator.OUT_OF_SCOPE if is_echoed_action(reply) or not reply else reply
                                )
                            logger.warning(f"Simulator echoed its action for {len(echoed)} questions; "
                                           f"{sum(is_echoed_action(retried.get(i['id'])) for i in echoed)} echoed again")

                elif args.user_sim_mode == 'template':
                    # --- Template Mode --- #
                    # Answers from the task's held facts with no model call, so the ledger records no
                    # simulator calls, and each choice is saved as the encoder's would be
                    raw_template_output = args.user_output_path if args.user_output_path else f"{args.output_path}.user_template_raw_turn_{current_turn+1}.jsonl"
                    template_rows = []
                    for status in valid_ask_statuses:
                        question = questions[status.idx]
                        db_name = status.original_data['selected_database']
                        load_db_data_if_needed(db_name, data_path_base)
                        knowledge = template_simulator.knowledge_by_id(
                            getattr(handler, '_external_knowledge_cache', {}).get(db_name, {})
                        )
                        result = template_simulator.respond(question, status.original_data, knowledge)
                        status.last_encoder_action = (
                            f'labeled("{result["term"]}")' if result['action'] == 'labeled' else f"{result['action']}()"
                        )
                        processed_user_responses[status.idx] = result['reply']
                        template_rows.append({"id": status.idx, "question": question, **result})
                    with jsonlines.open(raw_template_output, mode='w') as writer:
                        writer.write_all(template_rows)

            # 3.9 Process final user responses (common for both modes)
            logger.debug(f"Processing {len(processed_user_responses)} final user responses for 'ask' actions.")
            for status in valid_ask_statuses:
                 if status.idx in processed_user_responses:
                     user_response = processed_user_responses[status.idx]
                     # Ensure user_response is a string by converting if it's a dictionary
                     status.last_observation = user_response if isinstance(user_response, str) else str(user_response)
                     status.last_user_response = user_response # Store separately if needed
                 else:
                     # This case should ideally be handled by error logging during API calls/file reads
                     status.last_observation = status.last_observation or "Error: User response generation failed."
                     status.last_observation = status.last_observation if isinstance(status.last_observation, str) else str(status.last_observation)

                 # Add budget info to observation
                 budget_prompt = f"\n\n[SYSTEM NOTE: Remaining budget: {status.remaining_budget:.1f}/{status.total_budget:.1f}]"
                 if status.force_submit:
                    budget_prompt += f" Budget depleted. You MUST submit next."
                 status.last_observation += budget_prompt

                 # Log this part of the turn
                 budget_info = {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget, "force_submit": status.force_submit}
                 # Ensure thought, object, action are retrieved from status for logging
                 thought = status.last_agent_response.split("</thought>")[0].split("<thought>")[-1] if status.last_agent_response and "<thought>" in status.last_agent_response else ""
                 obj = status.parsed_action_object
                 action = status.parsed_action
                 status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info)
                 logger.debug(f"Sample {status.idx}: User Action '{status.parsed_action}' -> Final Obs: {status.last_observation[:100]}...")


        # 3.10 Process Submit Actions
        submit_actions = actions_to_process['User_submit']
        if submit_actions:
            logger.debug(f"Executing {len(submit_actions)} Submit actions...")
            for status, sql_to_submit in tqdm(submit_actions, desc="Submit Actions", **tqdm_kwargs):
                 # Retrieve thought/obj/action stored previously
                 thought = status.parsed_thought
                 obj = status.parsed_action_object
                 action = status.parsed_action # The original submit(sql) action string
                 budget_info = {"remaining_budget": status.remaining_budget, "total_budget": status.total_budget, "force_submit": status.force_submit}


                 # Submit returns pass or fail, so a submission past the cap never reaches the scorer
                 if not status.ledger.can_submit():
                     status.last_observation = f"[SYSTEM NOTE: Submission refused. Each task allows {MAX_SUBMISSIONS} submissions. Task finished.]"
                     status.task_finished = True
                     status.add_turn_log(thought, obj, action, status.last_observation, 0.0, budget_info)
                     continue

                 action_started = time.time()
                 observation, reward, p1_comp, p2_comp, finished = execute_submit_action(sql_to_submit, status, data_path_base)
                 status.ledger.action_seconds += time.time() - action_started
                 status.ledger.record_submission(bool(p1_comp))
                 observation = observation if isinstance(observation, str) else str(observation)
                 status.last_observation = observation if isinstance(observation, str) else str(observation)
                 status.phase1_completed = p1_comp
                 status.phase2_completed = p2_comp
                 if reward == None:
                     reward = 0.0
                 status.last_reward = reward # Store reward received in this turn

                 # **Crucially: If this was a forced submission, the task ends NOW.**
                 if status.force_submit: # Check if force_submit was true *before* this action
                     logger.warning(f"Sample {status.idx}: Task ending due to forced submission attempt.")
                     status.task_finished = True
                 else:
                     # Otherwise, task finishes only if test case passed and indicated completion
                     status.task_finished = finished

                 # A second failed submission ends the task, because the agent cannot submit again
                 if not status.task_finished and not status.ledger.can_submit():
                     status.task_finished = True

                 # Handle phase transition (only relevant if task didn't finish)
                 if not status.task_finished and status.phase1_completed and not status.phase2_completed and status.current_phase == 1:
                      logger.warning(f"Sample {status.idx}: Phase 1 completed, moving to Phase 2.")
                      status.current_phase = 2
                      # Update observation to include the follow-up query for the agent
                      follow_up_query = status.original_data.get("follow_up", {}).get("query")
                      if follow_up_query:
                          status.last_observation += f"\n\nNow, here's a follow-up question: {follow_up_query}"
                      else:
                          # Should not happen if task_finished is False, but handle defensively
                          logger.warning(f"Sample {status.idx}: Phase 1 completed but no follow-up query found. Marking as finished.")
                          status.task_finished = True

                 # Add budget info to observation
                 budget_prompt = f"\n\n[SYSTEM NOTE: Remaining budget: {status.remaining_budget:.1f}/{status.total_budget:.1f}]"
                 submissions_left = MAX_SUBMISSIONS - status.ledger.submissions
                 if not status.task_finished:
                      budget_prompt += f" Submissions left: {submissions_left}."
                 if status.force_submit and not status.task_finished: # Should not happen if submit was successful
                      budget_prompt += f" Budget depleted. You MUST submit next."
                 elif status.task_finished:
                      budget_prompt = f"\n\n[SYSTEM NOTE: Task finished. Total reward: {status.last_reward} points.]" # TODO: Calculate total reward

                 status.last_observation += budget_prompt

                 # Log the turn
                 status.add_turn_log(thought, obj, action, status.last_observation, status.last_reward, budget_info)
                 logger.debug(f"Sample {status.idx}: Submit Action -> Obs: {observation[:100]}..., Reward: {reward}, Finished: {finished}")


        # --- End of Turn ---
        # A simulator call that failed this turn gave the agent no real reply, so the task stops
        for status in active_statuses:
            if status.ledger.ended_by == CONTEXT_OVERFLOW and not status.task_finished:
                logger.warning(f"Sample {status.idx}: Simulator prompt exceeded the model's context. Task failed.")
                status.task_finished = True
            if status.ledger.ended_by == PROVIDER_REFUSAL and not status.task_finished:
                logger.warning(f"Sample {status.idx}: The provider refused a simulator prompt. Task failed.")
                status.task_finished = True
            if status.ledger.infrastructure_failure and not status.task_finished:
                logger.error(f"Sample {status.idx}: Simulator model call failed. Ending the task for a rerun.")
                status.task_finished = True
        # Repeated format errors waste model calls and grow the context until it overflows
        for status in active_statuses:
            if status.ledger.format_errors_exhausted() and not status.task_finished:
                logger.warning(f"Sample {status.idx}: {MAX_FORMAT_ERROR_STREAK} format errors in a row. Task failed.")
                status.task_finished = True
                status.ledger.ended_by = FORMAT_ERRORS
        # 3.11 Save progress after processing all actions for the turn
        save_progress(args.output_path, all_statuses)

        turn_duration = time.time() - turn_start_time
        logger.warning(f"--- Turn {current_turn + 1} completed in {turn_duration:.2f} seconds ---")
        logger.warning(f"=== Turn {current_turn + 1} Summary ===")
        logger.warning(f"Active samples: {len(active_statuses)}")
        logger.warning(f"Completed samples: {sum(1 for s in all_statuses if s.task_finished)}")
        logger.warning(f"Turn duration: {turn_duration:.2f} seconds")
        current_turn += 1
        # active_samples_exist is updated at the start of the loop

    # --- End of Evaluation Loop ---
    logger.warning("=== Evaluation Complete ===")
    # A task still open here ran out of turns, which the summary reports beside the other early endings
    for status in all_statuses:
        if not status.task_finished and status.ledger.ended_by is None:
            status.ledger.ended_by = TURN_LIMIT

    # 4. Calculate and Report Metrics
    logger.warning("Calculating final metrics...")
    metrics = calculate_metrics(all_statuses)
    print_metrics(metrics)

    # Save metrics to a separate file
    metrics_path = f"{os.path.splitext(args.output_path)[0]}_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.warning(f"Metrics saved to: {metrics_path}")

    # 5. Final Save and Cleanup
    logger.warning("Performing final save...")
    save_progress(args.output_path, all_statuses) # Final save

    logger.warning("Closing database connections...")
    # Need to know which dbs were connected
    connected_dbs = set(s.original_data['selected_database'] for s in all_statuses)
    for db_name in connected_dbs:
        record = next((s.original_data for s in all_statuses if s.original_data['selected_database'] == db_name), {})
        identifier = _resolve_db_identifier(db_name, record)
        close_db_connection(identifier)

    logger.warning(f"Evaluation complete. Results saved to: {args.output_path}")
    # TODO: Calculate and report final metrics (completion rates, avg turns, etc.)


def main():
    parser = argparse.ArgumentParser(description='Batch evaluation for Bird-Interact environment using parallel API calls.')

    # Input/Output
    parser.add_argument('--data_path', type=str, required=True, help='Path to the Bird-Interact data file (e.g., bird_interact_data.jsonl)')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the results and logs (JSONL format)')
    parser.add_argument('--agent_output_path', type=str, help='Optional: Base path for agent API call raw outputs (turn number will be appended)')
    parser.add_argument('--user_output_path', type=str, help='Optional: Base path for user simulator API call raw outputs (turn number will be appended)')

    # Model Configuration
    parser.add_argument('--agent_model', type=str, default='gemini-2.0-flash-001', help='Model name for the agent')
    parser.add_argument('--agent_max_tokens', type=int, default=6000, help='Max generated tokens per agent response')
    parser.add_argument('--user_max_tokens', type=int, default=6000, help='Max generated tokens per simulator response')
    parser.add_argument('--fail_on_api_error', action='store_true', help='Stop before checkpointing a turn if a model request fails')
    # User Simulator Configuration
    parser.add_argument('--user_model', type=str, default='gemini-1.5-flash', help='Model name for the user simulator (used for vanilla or decoder)')
    parser.add_argument('--user_sim_mode', type=str, choices=['vanilla', 'encoder_decoder', 'template'], default='encoder_decoder', help='User simulator mode. template answers from the held facts with no model call')
    parser.add_argument('--user_sim_prompt_version', type=str, default='v2', choices=['v1', 'v2'], help='User simulator prompt version. v1: preliminary prompt used in our early experiments (used in our bird-interact-lite experiments results). v2 (recommended): more robust prompt for the experiment (used in our bird-interact-full experiments results). You cal also use v2 for bird-interact-lite experiments.')

    # Processing Configuration
    parser.add_argument('--user_num_threads', type=int, default=10, help='Number of threads for parallel API calls')
    parser.add_argument('--num_threads', type=int, default=8, help='Number of threads for parallel API calls')
    parser.add_argument('--context_mode', type=str, default='transcript', choices=context.CONTEXT_MODES,
                        help='How the conversation is shown to the agent: transcript replays every turn in full, compact also shortens the schema and bulk lookups, trimmed is compact with only the latest thought, memory lists each result once followed by the last turn')
    parser.add_argument('--agent_guidance_file', type=str, default=None,
                        help='Teacher runs only: a text file inserted after the agent system message. Evaluation runs never set it')
    parser.add_argument('--thoughts_kept', type=int, default=1,
                        help='How many of the latest thoughts the trimmed and memory layouts replay')
    parser.add_argument('--brief_thoughts', action='store_true',
                        help='Add a prompt line asking for a short thought, since a reply cut at the token limit has no action')
    parser.add_argument('--memory_plan', action='store_true',
                        help='Memory layout: ask for a Plan: line in each thought and list those lines beside the actions')
    parser.add_argument('--memory_gaps', action='store_true',
                        help='Memory layout: list lookups that returned nothing in their own section')
    parser.add_argument('--short_prompt', action='store_true',
                        help='Use the shorter agent instructions, which state the same rules, actions and costs')
    parser.add_argument('--max_turns', type=int, default=20, help='Maximum number of interaction turns per sample')
    parser.add_argument('--start_index', type=int, default=0, help='Index of the first sample to process (0-based)')
    parser.add_argument('--start_actual_index', type=int, default=0, help='Start actual index to be assigned to the first sample')
    parser.add_argument('--limit', type=int, default=None, help='Maximum number of samples to process')
    parser.add_argument('--resume', action='store_true', help='Resume from existing output file if it exists')

    # Environment/Budget Configuration
    parser.add_argument('--mini_interact', action='store_true', help='Use mini_interact (SQLite) backend instead of PostgreSQL')
    parser.add_argument('--db_host', type=str, default='bird_interact_postgresql', help='Database host (PostgreSQL only)')
    parser.add_argument('--db_port', type=int, default=5432, help='Database port (PostgreSQL only)')
    parser.add_argument('--user_patience_budget', type=int, default=10, help='Initial user patience budget component')

    # Logging Configuration
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging (DEBUG level for key modules)')
    parser.add_argument('--log_level', type=str, choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                       default='WARNING', help='Set the logging level (default: INFO)')
    parser.add_argument('--log_file', type=str, help='Path to log file (default: batch_evaluation.log in current directory)')

    # Model request settings. GPT-5 and GPT-6 models accept a temperature only at reasoning effort none
    for role, label in (('agent', 'agent'), ('user', 'user simulator')):
        parser.add_argument(f'--{role}_reasoning_effort', type=str, default=None, choices=['none', 'low', 'medium', 'high'],
                            help=f'Reasoning effort for the {label} model on GPT-5 and GPT-6 models (default: the provider default)')
        parser.add_argument(f'--{role}_temperature', type=float, default=None,
                            help=f'Temperature for the {label} model: sent to local models as given, and to GPT-5 and GPT-6 models only with reasoning effort none')

    # Debug Configuration
    parser.add_argument('--debug', action='store_true', help='Debug mode: directly submit solution SQLs to test handlers (skips agent interaction)')

    args = parser.parse_args()
    RUN_SETTINGS.update(run_settings(args))

    # Set up logging with the specified configuration
    setup_logging(verbose=args.verbose, log_level=args.log_level, log_file=args.log_file)

    # Add a test log message right after setup
    logger = logging.getLogger(__name__)
    logger.warning("=== Starting batch evaluation with configuration ===")
    logger.warning(f"Agent Model: {args.agent_model}")
    logger.warning(f"User Model: {args.user_model} (mode: {args.user_sim_mode})")
    logger.warning(f"Processing {args.limit if args.limit else 'all'} samples starting from index {args.start_index} (actual index: {args.start_actual_index})")
    logger.warning(f"Max turns: {args.max_turns}, Threads: {args.num_threads}")
    logger.warning(f"User patience budget: {args.user_patience_budget}")
    logger.warning(f"Log level: {args.log_level}")
    if args.debug:
        logger.warning("DEBUG MODE: Will directly submit solution SQLs to test handlers")
    if args.verbose:
        logger.debug("Verbose logging enabled - will show detailed API and module logs")

    # Set database configuration (PostgreSQL only)
    if not args.mini_interact:
        set_global_db_config(host=args.db_host, port=args.db_port)
    try:
        run_batch_evaluation(args)
    finally:
        # Ensure DB config is reset even if errors occur (PostgreSQL only)
        if not args.mini_interact:
            reset_global_db_config()
            logger.warning("Global DB config reset.")

if __name__ == '__main__':
    main()
