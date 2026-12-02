import json
from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
context = import_module(f"{package}.context")
runner = import_module(f"{package}.main")
prompt_utils = import_module(f"{package}.prompt_utils")
sqlite_handler = import_module(f"{package}.action_handler_sqlite")
SampleStatus = import_module(f"{package}.sample_status").SampleStatus
prompts = import_module(f"{mini_interact_agent.__name__}.experiments.utils.prompts")

NOTE = "\n\n[SYSTEM NOTE: Remaining budget: 9.0/18.0]"
NO_DEFINITION = context.no_definition_note("SNQI", runner.ACTION_COSTS)


def turn(number, obj, action, observation, thought="thinking", **extra):
    return {
        "turn": number,
        "thought": thought,
        "interaction_object": obj,
        "action": action,
        "observation": observation + NOTE,
        **extra,
    }


HISTORY = [
    turn(
        1, "Environment", "get_schema()", "Tables: signals", "Start.\nPlan: Read the schema first."
    ),
    turn(2, "Environment", "get_knowledge_definition('SNQI')", NO_DEFINITION, "No plan line here."),
    turn(3, "Environment", "get_column_meaning('signals', 'x')", "Column meaning not found"),
    turn(4, "Environment", "get_knowledge_definition('AOI')", '{"definition": "aoi"}'),
    turn(
        5,
        "User",
        "ask('Which metric?')",
        "Use SNQI.",
        "Ask.\nplan: Use the user's metric, then query.",
    ),
]


def test_plan_line_takes_the_last_plan_of_a_thought() -> None:
    assert context.plan_line("Think.\nPlan: first.\nMore.\nPlan:  second  one.") == "second one."
    assert context.plan_line("No plan here.") is None
    assert context.plan_line("") is None
    assert len(context.plan_line("Plan: " + "x" * 1000)) == context.MAX_PLAN_LENGTH


def test_plan_lines_are_listed_beside_their_actions() -> None:
    prompt = context.build_prompt("FIRST", HISTORY, "memory", plan=True)
    actions = prompt.split("# Actions so far\n")[1].split("\n\n# Last turn")[0]

    assert "1. get_schema()\n   Plan: Read the schema first." in actions
    assert "2. get_knowledge_definition('SNQI')\n3. get_column_meaning" in actions
    assert "5. ask('Which metric?')\n   Plan: Use the user's metric, then query." in actions
    assert (
        "Plan:" not in context.build_prompt("FIRST", HISTORY[:4], "memory").split("# Last turn")[0]
    )


def test_lookups_that_found_nothing_get_their_own_section() -> None:
    prompt = context.build_prompt("FIRST", HISTORY, "memory", gaps=True)
    memory, rest = prompt.split("# Looked up and not found\n")
    missing = rest.split("\n\n# Actions so far")[0]

    assert missing == (
        "- knowledge definition 'SNQI': no definition available to you\n"
        "- column meaning 'signals', 'x': not found"
    )
    assert "SNQI'" not in memory
    assert "Column meaning not found" not in memory
    assert "## Knowledge definition 'AOI'" in memory
    assert "## User answer\nQ: 'Which metric?'\nA: Use SNQI." in memory


def test_the_not_found_section_says_so_when_it_is_empty() -> None:
    prompt = context.build_prompt("FIRST", HISTORY[:1], "memory", gaps=True)

    assert "# Looked up and not found\nNothing so far.\n" in prompt


def test_a_repeated_failed_lookup_is_listed_once() -> None:
    repeat = turn(6, "Environment", "get_knowledge_definition('SNQI')", NO_DEFINITION, repeat_of=2)

    prompt = context.build_prompt("FIRST", HISTORY + [repeat], "memory", gaps=True)

    assert prompt.count("- knowledge definition 'SNQI'") == 1


def test_memory_with_both_options_only_appends_before_the_action_list() -> None:
    def memory_part(prompt: str) -> str:
        return prompt.split("# Looked up and not found")[0]

    earlier = memory_part(context.build_prompt("FIRST", HISTORY[:4], "memory", 1, True, True))
    later = memory_part(context.build_prompt("FIRST", HISTORY, "memory", 1, True, True))

    assert later.startswith(earlier)


def test_the_options_change_nothing_outside_the_memory_layout() -> None:
    for mode in ("transcript", "compact", "trimmed"):
        assert context.build_prompt("FIRST", HISTORY, mode, 1, True, True) == context.build_prompt(
            "FIRST", HISTORY, mode
        )
        plain = prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", mode)
        optioned = prompts.TemplateReActUserBirdInteract(
            "SQLite", "SQLite Database", mode, memory_plan=True, memory_gaps=True
        )
        assert plain.get_init_msg() == optioned.get_init_msg()
        assert plain.get_demos() == optioned.get_demos()


def test_the_memory_instructions_and_example_show_the_options() -> None:
    template = prompts.TemplateReActUserBirdInteract(
        "SQLite", "SQLite Database", "memory", memory_plan=True, memory_gaps=True
    )

    assert "starts with `Plan:`" in template.get_init_msg()
    assert "`# Looked up and not found`" in template.get_init_msg()
    assert "# Looked up and not found\n- knowledge definition" in template.get_demos()
    assert "1. get_schema()\n   Plan: " in template.get_demos()
    plain = prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", "memory")
    assert "Plan:" not in plain.get_init_msg() + plain.get_demos()
    assert "Looked up and not found" not in plain.get_init_msg() + plain.get_demos()


MARKERS = {
    "query": "MARKER_CLEAR_QUERY",
    "sol_sql": ["SELECT 'MARKER_SOL_SQL'"],
    "test_cases": ["MARKER_TEST_CASE"],
    "conditions": {"decimal": 2, "note": "MARKER_CONDITIONS"},
    "user_query_ambiguity": {
        "critical_ambiguity": [{"term": "MARKER_AMBIGUOUS_TERM", "sql_snippet": "MARKER_SNIPPET"}]
    },
    "knowledge_ambiguity": [
        {"term": "MARKER_KNOWLEDGE_TERM", "sql_snippet": "MARKER_K_SNIPPET", "deleted_knowledge": 7}
    ],
    "external_knowledge": [7],
    "follow_up": {"query": "MARKER_FOLLOW_UP", "sol_sql": ["MARKER_FOLLOW_SQL"]},
}
MARKER_STRINGS = [
    "MARKER_CLEAR_QUERY", "MARKER_SOL_SQL", "MARKER_TEST_CASE", "MARKER_CONDITIONS",
    "MARKER_AMBIGUOUS_TERM", "MARKER_SNIPPET", "MARKER_KNOWLEDGE_TERM", "MARKER_K_SNIPPET",
    "MARKER_FOLLOW_UP", "MARKER_FOLLOW_SQL", "MARKER_WITHHELD_NAME", "MARKER_WITHHELD_DEFINITION",
]  # fmt: skip


@pytest.mark.parametrize("mode", context.CONTEXT_MODES)
def test_no_annotation_reaches_the_agent_prompt(mode, tmp_path, monkeypatch) -> None:
    """Run lookups through the real handler on a task whose annotations hold marker strings."""
    database = tmp_path / "markers"
    database.mkdir()
    (database / "markers_schema.txt").write_text('CREATE TABLE "t" (\na text NULL\n);\n')
    (database / "markers_column_meaning_base.json").write_text(json.dumps({"markers|t|a": "A."}))
    knowledge = [
        {
            "id": 1,
            "knowledge": "Visible",
            "description": "d",
            "definition": "A visible definition.",
        },
        {
            "id": 7,
            "knowledge": "MARKER_WITHHELD_NAME",
            "description": "d",
            "definition": "MARKER_WITHHELD_DEFINITION",
        },
    ]
    (database / "markers_kb.jsonl").write_text("\n".join(json.dumps(k) for k in knowledge))
    monkeypatch.setattr(sqlite_handler, "get_db_connection", lambda path: (None, None))
    record = {
        "instance_id": "markers_1",
        "selected_database": "markers",
        "amb_user_query": "How many rows are there?",
        **MARKERS,
    }
    status = SampleStatus(idx=0, original_data=record, remaining_budget=18.0, total_budget=18.0)
    prompt_utils.build_initial_agent_prompt(
        status, {"total_budget": 18.0}, "mini_interact", mode, 1, True, False, True, True
    )
    actions = [
        "get_schema()",
        "get_all_column_meanings()",
        "get_all_external_knowledge_names()",
        "get_all_knowledge_definitions()",
        "get_knowledge_definition('Visible')",
        "get_knowledge_definition('A misspelled name')",
        "get_column_meaning('t', 'missing')",
        "get_knowledge_definition('A misspelled name')",
    ]
    for number, action in enumerate(actions, 1):
        status.current_turn = number
        status.parsed_action = action
        observation, repeat_of = runner.run_environment_action(
            status, sqlite_handler.execute_env_action, str(tmp_path), mode
        )
        status.add_turn_log(
            "Think.\nPlan: go on.", "Environment", action, observation + NOTE, 0.0, {}
        )
        if repeat_of is not None:
            status.interaction_history[-1]["repeat_of"] = repeat_of
        prompt = status.get_full_interaction_prompt(mode, 1, True, True)
        for marker in MARKER_STRINGS:
            assert marker not in prompt, (marker, action)

    assert "A visible definition." in prompt
    assert "How many rows are there?" in prompt


def test_a_withheld_name_and_a_misspelled_name_get_the_same_note(tmp_path, monkeypatch) -> None:
    database = tmp_path / "samenote"
    database.mkdir()
    (database / "samenote_schema.txt").write_text("")
    (database / "samenote_column_meaning_base.json").write_text("{}")
    (database / "samenote_kb.jsonl").write_text(
        json.dumps({"id": 7, "knowledge": "Withheld", "description": "d", "definition": "secret"})
    )
    monkeypatch.setattr(sqlite_handler, "get_db_connection", lambda path: (None, None))
    record = {
        "instance_id": "samenote_1",
        "selected_database": "samenote",
        "knowledge_ambiguity": [{"term": "x", "deleted_knowledge": 7}],
    }
    status = SampleStatus(idx=0, original_data=record, remaining_budget=18.0, total_budget=18.0)

    notes = []
    for name in ("Withheld", "Misspelt"):
        status.parsed_action = f"get_knowledge_definition('{name}')"
        observation, _ = runner.run_environment_action(
            status, sqlite_handler.execute_env_action, str(tmp_path)
        )
        notes.append(observation.replace(name, "NAME"))

    assert notes[0] == notes[1]
    assert "secret" not in notes[0]
