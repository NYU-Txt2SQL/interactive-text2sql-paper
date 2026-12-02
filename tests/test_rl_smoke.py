import pytest

from interactive_text2sql.rl import smoke

# verl prints the step line from a Ray actor, with numpy values written as np.float64(...)
GSM8K_LOG = """ray init kwargs: {'num_cpus': 16}
(TaskRunnerV1 pid=4242) step:1 - actor/loss:-0.012 - actor/grad_norm:0.84 - actor/lr:1e-06 \
- training/global_step:1 - training/epoch:0 - critic/score/mean:0.21 \
- critic/advantages/max:1.87 - critic/advantages/min:-0.61 - response_length/mean:231.5 \
- num_turns/mean:np.float64(2.0) - timing_s/gen:41.2 - timing_s/update_actor:18.9
"""
TOY_LOG = (
    "step:1 - actor/grad_norm:0.0 - actor/lr:1e-06 - training/global_step:1 "
    "- critic/score/mean:-0.021 - critic/score/max:0.6825 - critic/score/min:-0.325 "
    "- response_length/mean:913.0 - num_turns/mean:np.float64(5.5) "
    "- timing_s/gen:12.0 - timing_s/update_actor:9.5\n"
)


def test_last_step_line_is_read_with_plain_and_numpy_values() -> None:
    metrics = smoke.last_step_metrics("step:1 - actor/lr:5e-07\n" + GSM8K_LOG)

    assert metrics["actor/lr"] == 1e-06
    assert (metrics["actor/grad_norm"], metrics["num_turns/mean"]) == (0.84, 2.0)
    assert metrics["critic/advantages/min"] == -0.61
    assert smoke.last_step_metrics("Traceback (most recent call last):\n") == {}


def test_gsm8k_run_passes_when_every_part_left_its_numbers(tmp_path, capsys) -> None:
    log = tmp_path / "train.log"
    log.write_text(GSM8K_LOG)

    assert smoke.main(["gsm8k", str(log)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 and all(line.startswith("PASS") for line in lines)
    assert "actor/grad_norm=0.84" in lines[-1]


def test_update_with_no_gradient_fails_the_gsm8k_run(tmp_path, capsys) -> None:
    log = tmp_path / "train.log"
    log.write_text(GSM8K_LOG.replace("actor/grad_norm:0.84", "actor/grad_norm:0.0"))

    assert smoke.main(["gsm8k", str(log)]) == 1
    assert "FAIL  The update changed the parameters" in capsys.readouterr().out


def test_toy_run_checks_the_turns_and_the_reward_range(tmp_path, capsys) -> None:
    log = tmp_path / "train.log"
    log.write_text(TOY_LOG)

    assert smoke.main(["toy", str(log)]) == 0
    assert "num_turns/mean=5.5" in capsys.readouterr().out
    log.write_text(TOY_LOG.replace("critic/score/max:0.6825", "critic/score/max:1.5"))
    assert smoke.main(["toy", str(log)]) == 1


@pytest.mark.parametrize("log", ["", "step:1 - actor/lr:1e-06\n"])
def test_run_that_stopped_early_fails_and_says_what_is_missing(log, tmp_path, capsys) -> None:
    path = tmp_path / "train.log"
    path.write_text(log)

    assert smoke.main(["gsm8k", str(path)]) == 1
    printed = capsys.readouterr().out
    assert ("No training step" in printed) or ("not in the log" in printed)
