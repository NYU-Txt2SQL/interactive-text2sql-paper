"""Exercise deployment failures and the real agent loop using synthetic data only."""

import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from interactive_text2sql import hpc
from interactive_text2sql.ledger import Ledger
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent import (
    batch_run_bird_interact,
)
from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.src.llm_utils import (
    call_api_batch as api,
)

batch = import_module(f"{batch_run_bird_interact.__name__}.main")


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    for name in (
        "MODEL_PATH",
        "DATA_PATH",
        "RUN_DIR",
        "VLLM_PYTHON",
        "USER_MODEL",
        "USER_SIM_MODE",
        "LIMIT",
        "ALLOW_TEST_SPLIT",
        "VLLM_EXTRA_ARGS",
        "LOCAL_CHAT_TEMPLATE_KWARGS",
        "CONTEXT_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "alien"
    folder.mkdir()
    with sqlite3.connect(folder / "alien.sqlite") as conn:
        conn.execute("CREATE TABLE sample (value INTEGER)")
    (folder / "alien_schema.txt").write_text("CREATE TABLE sample (value INTEGER);")
    (folder / "alien_column_meaning_base.json").write_text("{}")
    (folder / "alien_kb.jsonl").write_text("")
    data = tmp_path / "tasks.jsonl"
    data.write_text(
        json.dumps(
            {
                "instance_id": "synthetic_1",
                "selected_database": "alien",
                "category": "Query",
                "amb_user_query": "Return one.",
                "sol_sql": ["SELECT 1"],
                "test_cases": [],
            }
        )
        + "\n"
    )
    model = tmp_path / "weights"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").touch()
    return [
        "--data-path",
        str(data),
        "--output-dir",
        str(tmp_path / "run"),
        "--model-path",
        str(model),
        "--vllm-python",
        sys.executable,
        "--user-model",
        "local/sql-agent",
    ]


def test_simulator_defaults_to_api_and_requires_key(deployment, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    args = hpc.parser().parse_args(deployment[:-2])
    assert args.user_model == "gpt-6-luna"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        hpc.validate(args)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-simulator-key")
    hpc.validate(args)
    _, evaluation = hpc.commands(args)
    assert evaluation[evaluation.index("--user_model") + 1] == "gpt-6-luna"
    assert evaluation[evaluation.index("--agent_model") + 1] == "local/sql-agent"


def test_template_simulator_needs_no_api_key(deployment, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("USER_SIM_MODE", "template")
    args = hpc.parser().parse_args(deployment[:-2])
    hpc.validate(args)
    _, evaluation = hpc.commands(args)
    assert evaluation[evaluation.index("--user_sim_mode") + 1] == "template"


def test_missing_weights_fail_before_starting_a_job(deployment, tmp_path):
    (tmp_path / "weights" / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="weights"):
        hpc.validate(hpc.parser().parse_args(deployment))
    assert not (tmp_path / "run").exists()


def test_lfs_pointer_is_rejected(deployment, tmp_path):
    (tmp_path / "alien" / "alien.sqlite").write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="git lfs"):
        hpc.validate(hpc.parser().parse_args(deployment))


def test_locked_test_database_is_rejected_even_outside_limit(deployment, tmp_path):
    with (tmp_path / "tasks.jsonl").open("a") as file:
        file.write(json.dumps({"instance_id": "hidden", "selected_database": "solar"}) + "\n")
    with pytest.raises(PermissionError, match="locked test split"):
        hpc.validate(hpc.parser().parse_args(deployment))


def test_check_only_keeps_executable_in_its_virtualenv(deployment, tmp_path, capsys):
    executable = tmp_path / "inference-env" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(Path(sys.executable).resolve())
    args = hpc.parser().parse_args([*deployment, "--vllm-python", str(executable), "--dry-run"])
    hpc.validate(args)
    assert args.vllm_python == executable
    assert hpc.run(args) == 0
    assert str(executable) in capsys.readouterr().out
    assert not args.output_dir.exists()


def test_occupied_port_fails_before_creating_output(deployment, tmp_path, capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        assert hpc.main([*deployment, "--port", str(port)]) == 1
        error = capsys.readouterr().err
        assert f"127.0.0.1:{port}" in error
        assert "--port 0" in error
        assert not (tmp_path / "run").exists()
        # File validation and dry runs must not require an available port.
        assert hpc.main([*deployment, "--port", str(port), "--dry-run"]) == 0


@pytest.mark.parametrize("port", [-1, 65536])
def test_invalid_tcp_port_is_rejected(deployment, port):
    with pytest.raises(ValueError, match="TCP port"):
        hpc.validate(hpc.parser().parse_args([*deployment, "--port", str(port)]))


def test_resume_checks_experiment_configuration(deployment):
    args = hpc.parser().parse_args(deployment)
    hpc.validate(args)
    hpc.prepare_output(args)
    with pytest.raises(FileExistsError):
        hpc.prepare_output(args)
    # A failed startup can be retried before the initial checkpoint exists.
    args.resume = True
    args.port = 0  # The local server's port is independent of experiment settings.
    hpc.prepare_output(args)
    args.budget += 1
    with pytest.raises(ValueError, match="configuration differs"):
        hpc.prepare_output(args)


def test_local_requests_preserve_sampling_and_ignore_hosted_model_routing(monkeypatch):
    sent = {}

    def complete(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    def client(**kwargs):
        sent["client"] = kwargs
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=complete)), close=lambda: None
        )

    monkeypatch.setattr(api, "OpenAI", client)
    monkeypatch.setenv("LOCAL_OPENAI_BASE_URL", "http://127.0.0.1:9001/v1")
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking":false}')
    result = api.call_api_model(
        [{"role": "user", "content": "Hello"}], "local/org/o3-custom", max_tokens=99
    )
    assert result[1] == "OK"
    assert sent["model"] == "org/o3-custom"
    assert sent["max_tokens"] == 99
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert sent["client"]["base_url"] == "http://127.0.0.1:9001/v1"


def test_api_failure_stops_before_the_turn_can_be_checkpointed(monkeypatch, tmp_path):
    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic inference outage")

    monkeypatch.setattr(api, "call_api_model", fail)
    with pytest.raises(RuntimeError, match="Stopping before checkpointing"):
        api.collect_response_from_api(
            ["prompt"],
            "local/test",
            [{"id": 0}],
            str(tmp_path / "raw.jsonl"),
            num_threads=1,
            fail_on_error=True,
        )


def test_checkpoint_failure_preserves_previous_turn(monkeypatch, tmp_path):
    checkpoint = tmp_path / "results.jsonl"
    checkpoint.write_text('"previous complete checkpoint"\n')

    def fail_replace(*_args):
        raise OSError("synthetic filesystem failure")

    monkeypatch.setattr(batch.os, "replace", fail_replace)
    with pytest.raises(OSError, match="filesystem failure"):
        batch.save_progress(str(checkpoint), [SimpleNamespace(current_turn=2, ledger=Ledger())])
    assert checkpoint.read_text() == '"previous complete checkpoint"\n'
    assert list(tmp_path.iterdir()) == [checkpoint]


@pytest.fixture
def fake_vllm(tmp_path, monkeypatch):
    """Start a real loopback server in a subprocess, with no GPU or model downloads."""
    module = tmp_path / "vllm" / "entrypoints" / "openai"
    module.mkdir(parents=True)
    for package in (module, module.parent, module.parent.parent):
        (package / "__init__.py").touch()
    (module / "api_server.py").write_text("""
import argparse, json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--port", type=int)
p.add_argument("--served-model-name")
args, _ = p.parse_known_args()
Path(os.environ["FAKE_SERVER_PID"]).write_text(str(os.getpid()))
class Handler(BaseHTTPRequestHandler):
    calls = 0
    def send(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())
    def do_GET(self):
        self.send({"data": [{"id": args.served_model_name}]})
    def do_POST(self):
        Handler.calls += 1
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers["Authorization"] == "Bearer " + os.environ["VLLM_API_KEY"]
        assert body["model"] == args.served_model_name
        replies = ["OK",
            '<thought>Clarify.</thought><interaction_object>User</interaction_object>'
            '<action>ask("Which literal?")</action>',
            '<s>unlabeled("SELECT")</s>', '<s>Return the literal one.</s>',
            '<thought>Return one.</thought><interaction_object>User</interaction_object>'
            '<action>submit("SELECT 1")</action>']
        if os.environ.get("FAKE_REMOTE_SIMULATOR") == "1":
            replies = [replies[0], replies[1], replies[-1]]
        self.send({"id": "synthetic", "object": "chat.completion", "created": 0,
            "model": args.served_model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content":
                replies[min(Handler.calls - 1, len(replies) - 1)]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
HTTPServer.allow_reuse_address = True
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
""")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setenv("FAKE_SERVER_PID", str(tmp_path / "server.pid"))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-use-hosted-api")
    # Ensure inference works with the cluster's usual proxy environment as well.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def simulator_api():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.headers["Authorization"], body))
            content = '<s>unlabeled("SELECT")</s>' if len(requests) % 2 else "Return one."
            payload = {
                "id": "synthetic-simulator",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": content,
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("remote_simulator", [False, True])
@pytest.mark.parametrize("automatic_port", [False, True])
def test_local_server_and_real_agent_loop_finish_and_resume(
    deployment, fake_vllm, tmp_path, monkeypatch, simulator_api, remote_simulator, automatic_port
):
    simulator_url, requests = simulator_api
    if remote_simulator:
        monkeypatch.setenv("FAKE_REMOTE_SIMULATOR", "1")
        monkeypatch.setenv("OPENAI_BASE_URL", simulator_url)
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-simulator-key")
    command = [
        sys.executable,
        "-m",
        "interactive_text2sql.hpc",
        *deployment,
        "--port",
        "0" if automatic_port else str(fake_vllm),
        "--startup-timeout",
        "15",
    ]
    if remote_simulator:
        command.extend(["--user-model", "gpt-6-luna"])
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((tmp_path / "run" / "results.jsonl").read_text())
    assert record["task_finished"]
    assert record["last_reward"] == 1
    assert record["current_turn"] == 2
    assert list((tmp_path / "run").glob("*user_encoder_raw_turn_1.jsonl"))
    assert list((tmp_path / "run").glob("*user_decoder_raw_turn_1.jsonl"))
    assert len(requests) == (2 if remote_simulator else 0)
    for authorization, body in requests:
        assert authorization == "Bearer synthetic-simulator-key"
        assert body["model"] == "gpt-6-luna"
        assert body["max_completion_tokens"] == 4096
        assert (
            not {
                "max_tokens",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "stop",
            }
            & body.keys()
        )
        # The runner sends the validated simulator settings, where Luna accepts a temperature
        assert (body["reasoning_effort"], body["temperature"]) == ("none", 0.0)
    result = subprocess.run([*command, "--resume"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    server_pid = int((tmp_path / "server.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(server_pid, 0)


def test_term_during_startup_cleans_up_server(deployment, fake_vllm, tmp_path):
    # The controller waits for a model name this deliberately slow server never serves.
    module = tmp_path / "vllm" / "entrypoints" / "openai" / "api_server.py"
    module.write_text(
        "import os, time\nfrom pathlib import Path\n"
        'Path(os.environ["FAKE_SERVER_PID"]).write_text(str(os.getpid()))\n'
        "time.sleep(60)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "interactive_text2sql.hpc", *deployment, "--port", str(fake_vllm)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "server.pid").exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 143, stdout + stderr
        server_pid = int((tmp_path / "server.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(server_pid, 0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_context_mode_defaults_to_transcript_and_reaches_the_runner(deployment, monkeypatch):
    args = hpc.parser().parse_args(deployment)
    hpc.validate(args)
    _, evaluation = hpc.commands(args)
    assert evaluation[evaluation.index("--context_mode") + 1] == "transcript"

    monkeypatch.setenv("CONTEXT_MODE", "compact")
    args = hpc.parser().parse_args(deployment)
    hpc.validate(args)
    _, evaluation = hpc.commands(args)
    assert evaluation[evaluation.index("--context_mode") + 1] == "compact"


def test_the_launcher_offers_the_runners_context_modes():
    context = import_module(f"{batch_run_bird_interact.__name__}.context")
    assert hpc.CONTEXT_MODES == context.CONTEXT_MODES
    with pytest.raises(SystemExit):
        hpc.parser().parse_args(["--context-mode", "summary"])


def test_a_database_outside_both_splits_is_allowed_when_its_files_exist(deployment, tmp_path):
    folder = tmp_path / "california_schools"
    shutil.copytree(tmp_path / "alien", folder)
    for path in list(folder.iterdir()):
        path.rename(folder / path.name.replace("alien", "california_schools"))
    tasks = tmp_path / "tasks.jsonl"
    task = json.loads(tasks.read_text().splitlines()[0])
    task.update(instance_id="bird_1", selected_database="california_schools")
    tasks.write_text(json.dumps(task) + "\n")

    hpc.validate(hpc.parser().parse_args(deployment))


def test_a_mistyped_database_name_still_fails_on_its_missing_files(deployment, tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    task = json.loads(tasks.read_text().splitlines()[0])
    task.update(selected_database="alein")
    tasks.write_text(json.dumps(task) + "\n")

    with pytest.raises(FileNotFoundError):
        hpc.validate(hpc.parser().parse_args(deployment))
