"""Check the frozen-system launcher on synthetic tasks, including one real runner pass per level."""

import json
import sqlite3
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from interactive_text2sql import experiment, stats
from interactive_text2sql.systems import SYSTEMS, InteractiveSystem, get_system

CLEAN = {"commit": "0" * 40, "dirty": False, "changes": []}


def write_tasks(folder, databases=("alien",)):
    """Write one synthetic task per database, with each database beside the task file."""
    lines = []
    for number, name in enumerate(databases, start=1):
        db = folder / name
        db.mkdir(parents=True)
        with sqlite3.connect(db / f"{name}.sqlite") as conn:
            conn.execute("CREATE TABLE sample (value INTEGER)")
        (db / f"{name}_schema.txt").write_text("CREATE TABLE sample (value INTEGER);")
        (db / f"{name}_column_meaning_base.json").write_text("{}")
        (db / f"{name}_kb.jsonl").write_text("")
        task = {
            "instance_id": f"synthetic_{number}",
            "selected_database": name,
            "category": "Query",
            "amb_user_query": "Return one.",
            "sol_sql": ["SELECT 1"],
            "test_cases": [],
        }
        lines.append(json.dumps(task))
    path = folder / "tasks.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """Run the launcher from a clean worktree with no test-split unlock or stray settings."""
    for name in ("ALLOW_TEST_SPLIT", "LOCAL_CHAT_TEMPLATE_KWARGS", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(experiment, "git_state", lambda root: dict(CLEAN))
    return write_tasks(tmp_path / "data")


def test_s2_is_frozen_at_the_a11_settings():
    s2 = get_system("S2")
    assert s2.kind == "interactive"
    assert (s2.served_model, s2.base_url) == ("qwen3.5-9b", "http://127.0.0.1:8082/v1")
    assert (s2.user_model, s2.user_sim_mode, s2.user_sim_prompt_version) == (
        "gpt-6-luna",
        "encoder_decoder",
        "v2",
    )
    assert (s2.context_mode, s2.max_turns, s2.num_threads, s2.user_num_threads) == (
        "compact",
        60,
        6,
        6,
    )
    assert (s2.agent_max_tokens, s2.user_max_tokens) == (4096, 4096)
    assert s2.chat_template_kwargs == {"enable_thinking": False}
    assert set(SYSTEMS) >= {"S0", "S0-oracle", "S0-sample", "S2"}
    with pytest.raises(ValueError, match="Unknown system"):
        get_system("S9")


def test_interactive_command_carries_every_frozen_setting(tmp_path):
    command = experiment.interactive_command(get_system("S2"), tmp_path / "t.jsonl", tmp_path, 14)

    def value(flag):
        return command[command.index(flag) + 1]

    assert value("--agent_model") == "local/qwen3.5-9b"
    assert value("--user_patience_budget") == "14"
    assert value("--context_mode") == "compact"
    assert value("--max_turns") == "60"
    assert (value("--user_reasoning_effort"), value("--user_temperature")) == ("none", "0.0")
    assert value("--output_path") == str(tmp_path / "results.jsonl")
    assert "--resume" not in command
    resumed = experiment.interactive_command(get_system("S2"), tmp_path, tmp_path, 6, resume=True)
    assert resumed[-1] == "--resume"


def test_single_shot_commands_differ_only_where_the_systems_do(tmp_path):
    tasks = tmp_path / "data" / "tasks.jsonl"
    s0 = experiment.single_shot_command(get_system("S0"), tasks, tmp_path / "out")
    oracle = experiment.single_shot_command(get_system("S0-oracle"), tasks, tmp_path / "out")
    sample = experiment.single_shot_command(get_system("S0-sample"), tasks, tmp_path / "out")
    assert oracle == [*s0, "--oracle"]
    assert sample[sample.index("--samples") + 1] == "18"
    assert sample[sample.index("--temperature") + 1] == "0.7"
    assert s0[s0.index("--data-dir") + 1] == str(tasks.parent)
    assert s0[s0.index("--name") + 1] == str(tmp_path / "out")


def test_test_split_stays_locked_unless_unlocked(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_TEST_SPLIT", raising=False)
    tasks = write_tasks(tmp_path, ("alien", "credit"))
    with pytest.raises(PermissionError, match="Line 2"):
        experiment.check_tasks(tasks)
    monkeypatch.setenv("ALLOW_TEST_SPLIT", "1")
    assert experiment.check_tasks(tasks)["databases"] == ["alien", "credit"]


def test_missing_database_is_reported_before_any_run(tmp_path):
    tasks = write_tasks(tmp_path)
    (tmp_path / "alien" / "alien.sqlite").unlink()
    with pytest.raises(FileNotFoundError, match="alien.sqlite"):
        experiment.check_tasks(tasks)


def test_dirty_worktree_is_refused_unless_allowed(launcher, tmp_path, monkeypatch, capsys):
    dirty = {"commit": "1" * 40, "dirty": True, "changes": [" M src/x.py"]}
    monkeypatch.setattr(experiment, "git_state", lambda root: dirty)
    args = ["run", "--system", "S2", "--tasks", str(launcher), "--out", str(tmp_path / "out")]
    assert experiment.main([*args, "--patience", "6", "--dry-run"]) == 1
    assert "uncommitted" in capsys.readouterr().err
    assert experiment.main([*args, "--patience", "0", "6", "14", "--dry-run", "--allow-dirty"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("--user_patience_budget") == 3
    assert "with uncommitted changes" in printed
    # A dry run writes nothing
    assert not (tmp_path / "out").exists()


def test_patience_matches_the_kind_of_system(launcher, tmp_path, capsys):
    out = str(tmp_path / "out")
    base = ["run", "--tasks", str(launcher), "--out", out, "--dry-run"]
    assert experiment.main([*base, "--system", "S0", "--patience", "6"]) == 1
    assert "no --patience" in capsys.readouterr().err
    assert experiment.main([*base, "--system", "S2"]) == 1
    assert "needs --patience" in capsys.readouterr().err
    assert experiment.main([*base, "--system", "S2", "--patience", "6", "6"]) == 1


def test_folder_must_be_empty_or_hold_the_same_run(launcher, tmp_path):
    system = get_system("S2")
    tasks = experiment.check_tasks(launcher)
    [unit] = experiment.plan(system, launcher, [6], tmp_path / "out", resume=False)
    record = experiment.build_record(unit, tasks, CLEAN, None, {})
    assert experiment.check_folder(unit.folder, record, resume=False) is None
    experiment.write_record(unit.folder, record, resume=False)
    with pytest.raises(FileExistsError):
        experiment.check_folder(unit.folder, record, resume=False)
    assert experiment.check_folder(unit.folder, record, resume=True)["frozen"] == record["frozen"]
    changed = experiment.build_record(unit, tasks, {**CLEAN, "commit": "2" * 40}, None, {})
    with pytest.raises(ValueError, match="different settings"):
        experiment.check_folder(unit.folder, changed, resume=True)


def test_adapter_is_hashed_into_the_record(launcher, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    s3 = InteractiveSystem(
        name="S3",
        description="synthetic",
        served_model="s3-agent",
        base_url="http://127.0.0.1:9/v1",
        server="vllm",
        adapter=str(adapter),
    )
    [unit] = experiment.plan(s3, launcher, [6], tmp_path / "out", resume=False)
    assert unit.command[unit.command.index("--agent_model") + 1] == "local/s3-agent"
    first = experiment.adapter_sha256(adapter)
    (adapter / "adapter_model.safetensors").write_bytes(b"other weights")
    assert experiment.adapter_sha256(adapter) != first


def test_stats_reads_merged_results_when_a_run_has_them(tmp_path):
    def record(passed):
        return {"original_data": {"instance_id": "t1"}, "ledger": {"passed": passed, "budget": 6}}

    (tmp_path / "results.jsonl").write_text(json.dumps(record(False)) + "\n")
    assert stats.summary(tmp_path)["passed"] == 0
    (tmp_path / "results_merged.jsonl").write_text(json.dumps(record(True)) + "\n")
    assert stats.summary(tmp_path)["passed"] == 1


@pytest.fixture
def fake_agent():
    """Serve a fake agent whose first chat request fails with HTTP 400 and later ones submit."""
    seen = []
    state = {
        "fail_first": True,
        "reply": "<thought>Return one.</thought><interaction_object>User</interaction_object>"
        '<action>submit("SELECT 1")</action>',
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, payload):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_GET(self):
            assert self.headers["Authorization"] == "Bearer synthetic-key"
            self.send(200, {"data": [{"id": "fake-agent"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({**body, "authorization": self.headers.get("Authorization")})
            # A 400 is not retried, so the task ends as an infrastructure failure
            if state.get("always_fail") or (len(seen) == 1 and state["fail_first"]):
                self.send(400, {"error": {"message": "synthetic failure", "type": "invalid"}})
                return
            message = {"role": "assistant", "content": state["reply"]}
            self.send(
                200,
                {
                    "id": "synthetic",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", seen, state
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_real_runner_reruns_failures_and_summarizes_each_level(
    launcher, fake_agent, tmp_path, monkeypatch, capsys
):
    url, seen, _ = fake_agent
    system = replace(
        get_system("S2"),
        name="S2-synthetic",
        served_model="fake-agent",
        base_url=url,
        user_sim_mode="template",
        num_threads=1,
        user_num_threads=1,
    )
    monkeypatch.setitem(SYSTEMS, system.name, system)
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "synthetic-key")
    out = tmp_path / "out"
    args = ["run", "--system", system.name, "--tasks", str(launcher), "--out", str(out)]
    assert experiment.main([*args, "--patience", "0", "6"]) == 0, capsys.readouterr().err

    first, second = out / "patience0", out / "patience6"
    # The first level's only task failed on the 400, was rerun beside a link to its database,
    # and the merged records score it
    assert (first / "rerun1" / "alien").is_symlink()
    assert (
        json.loads((first / "rerun1" / "tasks.jsonl").read_text())["instance_id"] == "synthetic_1"
    )
    assert (first / "results_merged.jsonl").exists()
    assert not (second / "rerun1").exists()
    for folder, patience in ((first, 0), (second, 6)):
        record = json.loads((folder / "experiment.json").read_text())
        assert record["frozen"]["patience"] == patience
        assert record["frozen"]["tasks_sha256"] == experiment.file_sha256(launcher)
        assert record["frozen"]["git_commit"] == CLEAN["commit"]
        assert record["summary"]["passed"] == 1
        assert "synthetic-key" not in (folder / "experiment.json").read_text()
    assert [r["round"] for r in json.loads((first / "experiment.json").read_text())["reruns"]] == [
        1
    ]
    # The frozen chat-template settings reached the model requests
    assert all(body["chat_template_kwargs"] == {"enable_thinking": False} for body in seen)
    assert all(body["authorization"] == "Bearer synthetic-key" for body in seen)
    printed = capsys.readouterr().out
    assert '"success_rate": 1.0' in printed

    # Resuming keeps finished levels as they are, without calling the model again
    calls = len(seen)
    assert experiment.main([*args, "--patience", "0", "6", "--resume"]) == 0
    assert len(seen) == calls


def test_single_shot_system_runs_grades_and_summarizes_in_the_out_folder(
    launcher, fake_agent, tmp_path, monkeypatch, capsys
):
    url, seen, state = fake_agent
    state.update(fail_first=False, reply="```sql\nSELECT 1\n```")
    system = replace(get_system("S0-oracle"), name="S0-synthetic", served_model="fake-agent")
    system = replace(system, base_url=url, workers=1)
    monkeypatch.setitem(SYSTEMS, system.name, system)
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "synthetic-key")
    out = tmp_path / "out"
    args = ["run", "--system", system.name, "--tasks", str(launcher), "--out", str(out)]
    assert experiment.main(args) == 0, capsys.readouterr().err
    config = json.loads((out / "config.json").read_text())
    assert (config["system"], config["model"], config["oracle"]) == (
        "S0-oracle",
        "fake-agent",
        True,
    )
    assert (out / "grades.jsonl").exists()
    record = json.loads((out / "experiment.json").read_text())
    assert record["frozen"]["patience"] is None
    assert record["summary"]["passed"] == 1
    assert [body["authorization"] for body in seen] == ["Bearer synthetic-key"]


def test_exhausted_reruns_write_summaries_and_resume(launcher, fake_agent, tmp_path, monkeypatch):
    url, seen, state = fake_agent
    state["always_fail"] = True
    system = replace(
        get_system("S2"), base_url=url, served_model="fake-agent", user_sim_mode="template"
    )
    monkeypatch.setitem(SYSTEMS, system.name, system)
    monkeypatch.setenv("LOCAL_OPENAI_API_KEY", "synthetic-key")
    out = tmp_path / "out"
    args = ["run", "--system", "S2", "--tasks", str(launcher), "--out", str(out)]
    args.extend(["--patience", "0", "6"])
    assert experiment.main(args) == 0
    for level in (0, 6):
        path = out / f"patience{level}" / "experiment.json"
        record = json.loads(path.read_text())
        assert len(record["reruns"]) == 2
        assert record["summary"]["passed"] == 0
        assert record["summary"]["success_rate"] is None
        assert record["summary"]["interval_95"] is None
    assert len(seen) == 6
    assert experiment.main([*args, "--resume"]) == 0
