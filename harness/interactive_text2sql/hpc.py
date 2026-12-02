"""Run Mini-Interact and a local vLLM server in one Slurm GPU allocation.

The controller uses the project's Python 3.10; vLLM uses its own environment.
No packages or model files are downloaded while a job is running.
"""

import argparse
import errno
import json
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from interactive_text2sql.model_settings import chat_template_kwargs
from interactive_text2sql.splits import is_locked_test, read_tasks

# The runner's context layouts, listed here so the launcher starts without importing the runner
CONTEXT_MODES = ("transcript", "compact", "trimmed", "memory")

RUNNER = (
    "interactive_text2sql.mini_interact.knowledge_based."
    "mini_interact_agent.batch_run_bird_interact.main"
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", default=os.getenv("MODEL_PATH"), type=Path)
    p.add_argument("--data-path", default=os.getenv("DATA_PATH"), type=Path, required=False)
    p.add_argument("--output-dir", default=os.getenv("RUN_DIR"), type=Path)
    p.add_argument("--vllm-python", default=os.getenv("VLLM_PYTHON"), type=Path)
    p.add_argument("--served-model-name", default=os.getenv("SERVED_MODEL_NAME", "sql-agent"))
    p.add_argument("--user-model", default=os.getenv("USER_MODEL", "gpt-6-luna"))
    p.add_argument(
        "--user-sim-mode",
        default=os.getenv("USER_SIM_MODE", "encoder_decoder"),
        choices=("encoder_decoder", "template"),
        help="template answers from the held facts with no simulator model or API key",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("VLLM_PORT", "8000")),
        help="Local vLLM TCP port; use 0 to select an available port automatically",
    )
    p.add_argument(
        "--context-mode",
        default=os.getenv("CONTEXT_MODE", "transcript"),
        choices=CONTEXT_MODES,
        help="How the agent sees the conversation; compact shortens the schema and bulk lookups",
    )
    p.add_argument("--tensor-parallel-size", type=int, default=int(os.getenv("TP_SIZE", "1")))
    p.add_argument("--dtype", default=os.getenv("VLLM_DTYPE", "auto"))
    p.add_argument("--max-model-len", type=int, default=int(os.getenv("MAX_MODEL_LEN", "32768")))
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.90")),
    )
    p.add_argument("--num-threads", type=int, default=int(os.getenv("NUM_THREADS", "1")))
    p.add_argument("--max-tokens", type=int, default=int(os.getenv("MAX_TOKENS", "4096")))
    p.add_argument("--max-turns", type=int, default=int(os.getenv("MAX_TURNS", "60")))
    p.add_argument("--budget", type=int, default=int(os.getenv("PATIENCE_BUDGET", "6")))
    p.add_argument("--limit", type=int, default=int(os.getenv("LIMIT", "1")))
    p.add_argument("--start-index", type=int, default=int(os.getenv("START_INDEX", "0")))
    p.add_argument(
        "--startup-timeout", type=float, default=float(os.getenv("STARTUP_TIMEOUT", "900"))
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--debug-data", action="store_true", help="Run SQL validation without inference")
    p.add_argument(
        "--check-only", action="store_true", help="Validate files without starting processes"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Validate files and print launch commands"
    )
    return p


def validate(args: argparse.Namespace) -> None:
    """Check compute-side paths and dev membership without printing task contents."""
    for name in ("data_path", "output_dir"):
        if getattr(args, name) is None:
            raise ValueError(f"--{name.replace('_', '-')} or its environment variable is required")
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for name in (
        "tensor_parallel_size",
        "max_model_len",
        "max_tokens",
        "num_threads",
        "max_turns",
        "startup_timeout",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.start_index < 0 or args.limit == 0 or args.limit < -1 or args.budget < 0:
        raise ValueError("Use start-index >= 0, limit = -1 or > 0, and budget >= 0")
    if not 0 < args.gpu_memory_utilization < 1 or not 0 <= args.port < 65536:
        raise ValueError("Invalid GPU memory utilization or TCP port")
    if args.max_tokens >= args.max_model_len:
        raise ValueError("max-tokens must leave room for the prompt within max-model-len")
    if not args.served_model_name or args.served_model_name.startswith("local/"):
        raise ValueError("served-model-name must be nonempty and omit the local/ routing prefix")
    args.user_model = args.user_model or "gpt-6-luna"
    if (
        args.user_model in {"gpt-5.6-luna", "gpt-6-luna"}
        and args.user_sim_mode != "template"
        and not args.debug_data
        and not os.getenv("OPENAI_API_KEY", "").strip()
    ):
        raise ValueError("The API simulator requires OPENAI_API_KEY; set it in hpc/burst.env")
    if (
        args.user_model.startswith("local/")
        and args.user_model != f"local/{args.served_model_name}"
    ):
        raise ValueError("The local simulator must use the served-model-name of this job")
    args.template_kwargs = chat_template_kwargs()
    args.vllm_extra_args = json.loads(os.getenv("VLLM_EXTRA_ARGS", "[]"))
    if not isinstance(args.vllm_extra_args, list) or not all(
        isinstance(arg, str) for arg in args.vllm_extra_args
    ):
        raise ValueError("VLLM_EXTRA_ARGS must be a JSON array of strings")
    # These options belong to the controller and must not be overridden by extra arguments.
    reserved = {"--host", "--port", "--model", "--served-model-name", "--api-key"}
    if any(arg.split("=", 1)[0] in reserved for arg in args.vllm_extra_args):
        raise ValueError("VLLM_EXTRA_ARGS cannot override model, host, port, name or API key")

    tasks = read_tasks(args.data_path)
    # Check membership of the entire file before choosing a subset. No held-out
    # tasks may silently enter a dev run through an incorrectly named task file.
    # Only the known test databases are blocked, so task files on other databases, such as BIRD's,
    # can run. A mistyped name still fails below, where its database and support files are missing.
    for number, task in enumerate(tasks, 1):
        if is_locked_test(task["selected_database"]) and os.getenv("ALLOW_TEST_SPLIT") != "1":
            raise PermissionError(f"Line {number} belongs to the locked test split; use dev/pilot")
    selected = tasks[args.start_index :]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        raise ValueError("No tasks selected; check data-path, start-index and limit")
    for task in selected:
        if not task.get("sol_sql") or not isinstance(task.get("test_cases"), list):
            raise ValueError(
                "Selected tasks lack ground truth/test cases; merge the answer key first"
            )
        name = task["selected_database"]
        folder = args.data_path.parent / name
        db = Path(task.get("db_file_path") or folder / f"{name}.sqlite")
        with db.open("rb") as file:
            if file.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Not a SQLite database: {db}. Check git lfs pull")
        for suffix in ("_schema.txt", "_column_meaning_base.json", "_kb.jsonl"):
            path = folder / f"{name}{suffix}"
            if not path.is_file():
                raise FileNotFoundError(f"Missing benchmark support file: {path}")
    if not args.debug_data:
        for name in ("model_path", "vllm_python"):
            if getattr(args, name) is None:
                raise ValueError(
                    f"--{name.replace('_', '-')} or its environment variable is required"
                )
            # Resolving an executable's symlink would bypass its virtualenv.
            value = getattr(args, name).expanduser()
            setattr(args, name, value.absolute() if name == "vllm_python" else value.resolve())
        if not (args.model_path / "config.json").is_file():
            raise FileNotFoundError(f"Missing local model config.json: {args.model_path}")
        if not any(args.model_path.glob("*.safetensors")) and not any(
            args.model_path.glob("*.bin")
        ):
            raise FileNotFoundError(f"No local model weights in {args.model_path}")
        if not args.vllm_python.is_file() or not os.access(args.vllm_python, os.X_OK):
            raise FileNotFoundError(f"vLLM Python is not executable: {args.vllm_python}")


def commands(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    server = []
    if not args.debug_data:
        server = [
            str(args.vllm_python),
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(args.model_path),
            "--served-model-name",
            args.served_model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--tensor-parallel-size",
            str(args.tensor_parallel_size),
            "--dtype",
            args.dtype,
            "--max-model-len",
            str(args.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--max-num-seqs",
            str(args.num_threads),
            "--generation-config",
            "vllm",
            *args.vllm_extra_args,
        ]
    evaluation = [
        sys.executable,
        "-m",
        RUNNER,
        "--mini_interact",
        "--data_path",
        str(args.data_path),
        "--output_path",
        str(args.output_dir / "results.jsonl"),
        "--log_file",
        str(args.output_dir / "experiment.log"),
        "--agent_model",
        f"local/{args.served_model_name}",
        "--user_model",
        args.user_model,
        "--user_sim_mode",
        args.user_sim_mode,
        "--user_sim_prompt_version",
        "v2",
        "--context_mode",
        args.context_mode,
        "--num_threads",
        str(args.num_threads),
        "--user_num_threads",
        str(args.num_threads),
        "--agent_max_tokens",
        str(args.max_tokens),
        "--user_max_tokens",
        str(args.max_tokens),
        "--max_turns",
        str(args.max_turns),
        "--user_patience_budget",
        str(args.budget),
        "--start_index",
        str(args.start_index),
    ]
    if args.limit > 0:
        evaluation.extend(["--limit", str(args.limit)])
    if args.resume:
        evaluation.append("--resume")
    if args.debug_data:
        evaluation.append("--debug")
    return server, evaluation


def prepare_output(args: argparse.Namespace) -> None:
    manifest = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if name not in {"resume", "check_only", "dry_run", "startup_timeout", "output_dir", "port"}
    }
    path = args.output_dir / "run_config.json"
    if args.resume:
        if not path.is_file():
            raise ValueError("Resume requires run_config.json in the same RUN_DIR")
        if json.loads(path.read_text()) != manifest:
            raise ValueError(
                "Resume configuration differs from run_config.json; restore the original settings"
            )
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise FileExistsError("RUN_DIR is not empty; use a new directory or --resume")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n")


def request_json(url: str, key: str, payload: dict | None = None, timeout: float = 5) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    # Cluster HTTP proxies must not intercept the compute node's loopback requests.
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


class Job:
    def __init__(self) -> None:
        self.children: list[subprocess.Popen] = []
        self.stop_signal = 0

    def stop(self, signum: int, _frame: object) -> None:
        self.stop_signal = signum

    def check(self, server: subprocess.Popen | None = None) -> None:
        if self.stop_signal:
            raise InterruptedError(
                f"Received signal {self.stop_signal}; resume from the last saved turn"
            )
        if server is not None and server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode}; inspect vllm.log")

    def launch(self, command: list[str], env: dict, **kwargs) -> subprocess.Popen:
        child = subprocess.Popen(command, env=env, start_new_session=True, **kwargs)
        self.children.append(child)
        return child

    def close(self) -> None:
        # Stop the evaluator first, then the inference process and its GPU workers.
        for child in reversed(self.children):
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 15
        for child in reversed(self.children):
            try:
                child.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for child in reversed(self.children):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def select_port(port: int) -> int:
    """Return a free loopback port for vLLM, the given one or, for 0, one the OS picks."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            raise ValueError(
                f"Local vLLM port 127.0.0.1:{port} is already in use on this node; "
                "retry with --port 0 to select an available port, or set VLLM_PORT=0."
            ) from error
        return sock.getsockname()[1]


def run(args: argparse.Namespace) -> int:
    if args.check_only or args.dry_run:
        print("Compute-side files and configuration validated (GPU/model loading not tested).")
        if args.dry_run:
            server_command, evaluation_command = commands(args)
            if server_command:
                print(shlex.join(server_command))
            print(shlex.join(evaluation_command))
        return 0
    if not args.debug_data:
        # A busy port fails before any output exists, so a job never uses another job's server
        args.port = select_port(args.port)
    server_command, evaluation_command = commands(args)
    prepare_output(args)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    job = Job()
    previous = {sig: signal.signal(sig, job.stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        server = None
        if server_command:
            key = secrets.token_urlsafe(32)
            base_url = f"http://127.0.0.1:{args.port}/v1"
            env.update(
                {
                    "LOCAL_OPENAI_BASE_URL": base_url,
                    "LOCAL_OPENAI_API_KEY": key,
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "VLLM_NO_USAGE_STATS": "1",
                    "DO_NOT_TRACK": "1",
                }
            )
            for name in ("NO_PROXY", "no_proxy"):
                env[name] = ",".join(filter(None, [env.get(name), "127.0.0.1", "localhost"]))
            server_env = {**env, "VLLM_API_KEY": key}
            with (args.output_dir / "vllm.log").open("a") as log:
                server = job.launch(
                    server_command, server_env, stdout=log, stderr=subprocess.STDOUT
                )
            print(
                f"Loading local model at {base_url}; server log: {args.output_dir / 'vllm.log'}",
                flush=True,
            )
            deadline = time.monotonic() + args.startup_timeout
            while True:
                job.check(server)
                try:
                    models = request_json(f"{base_url}/models", key)
                    if args.served_model_name in {item["id"] for item in models.get("data", [])}:
                        break
                except (URLError, TimeoutError, OSError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("vLLM readiness timed out; inspect vllm.log")
                time.sleep(1)
            # A healthy HTTP server can still have a missing/incompatible chat template.
            payload = {
                "model": args.served_model_name,
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 8,
            }
            if args.template_kwargs:
                payload["chat_template_kwargs"] = args.template_kwargs
            request_json(f"{base_url}/chat/completions", key, payload, timeout=60)
            print("Local chat inference ready.", flush=True)
        job.check(server)
        evaluator = job.launch(evaluation_command, env)
        while evaluator.poll() is None:
            job.check(server)
            time.sleep(0.5)
        job.check(server)
        return evaluator.returncode
    finally:
        job.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        validate(args)
        return run(args)
    except InterruptedError as error:
        print(error, file=sys.stderr)
        return 143
    except (OSError, ValueError, RuntimeError) as error:
        print(f"HPC launch failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
