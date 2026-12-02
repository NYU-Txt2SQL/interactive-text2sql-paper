"""Mini-Interact environments, each imported on first use.

Importing them here eagerly made every module under this package, including the SQLite grader,
load gymnasium, docker and the model clients. The training environment has none of those, so
the names below resolve only when something asks for them.
"""

from importlib import import_module

_EXPORTS = {
    "BaseEnv": ".ic_env",
    "AGENT_OBS": ".ic_env",
    "EVAL_OBS": ".ic_env",
    "CORRUPT_GOLD": ".ic_env",
    "ACTION_EXEC": ".ic_env",
    "REWARD": ".ic_env",
    "UserSimulatorEnv": ".user_simulator.us_env",
    "UserSimulatorChatEnv": ".user_simulator.us_env_chat",
    "BirdInteractSqlEnv": ".bird_interact_env.sql_env",
    "UserSimulatorBirdInteractEnv": ".user_simulator.us_env_bird_interact",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
