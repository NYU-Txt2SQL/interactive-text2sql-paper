from argparse import Namespace
from importlib import import_module
from pathlib import Path

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
runner = import_module(f"{package}.main")
prompt_utils = import_module(f"{package}.prompt_utils")
SampleStatus = import_module(f"{package}.sample_status").SampleStatus

GUIDANCE = Path(__file__).parents[1] / "harness/interactive_text2sql/teacher_guidance.txt"


def build(guidance):
    record = {
        "instance_id": "toy_1",
        "selected_database": "toy",
        "amb_user_query": "How many rows?",
    }
    status = SampleStatus(idx=0, original_data=record, remaining_budget=10.0, total_budget=10.0)
    return prompt_utils.build_initial_agent_prompt(
        status, {"total_budget": 10.0}, "mini_interact", "compact", guidance=guidance
    )


def test_guidance_is_removable_from_the_teacher_prompt():
    text = GUIDANCE.read_text(encoding="utf-8")
    student, teacher = build(""), build(text)
    block = prompt_utils.guidance_block(text)
    assert block and block in teacher
    assert teacher.replace(block, "", 1) == student


def test_guidance_file_is_read_only_when_given():
    assert runner.agent_guidance(Namespace()) == ""
    assert runner.agent_guidance(Namespace(agent_guidance_file=None)) == ""
    assert "ask()" in runner.agent_guidance(Namespace(agent_guidance_file=str(GUIDANCE)))
