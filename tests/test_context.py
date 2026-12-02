import sqlite3
from importlib import import_module

import pytest

from interactive_text2sql.mini_interact.knowledge_based import mini_interact_agent

package = f"{mini_interact_agent.__name__}.batch_run_bird_interact"
context = import_module(f"{package}.context")
runner = import_module(f"{package}.main")
SampleStatus = import_module(f"{package}.sample_status").SampleStatus
prompts = import_module(f"{mini_interact_agent.__name__}.experiments.utils.prompts")

NOTE = "\n\n[SYSTEM NOTE: Remaining budget: 9.0/18.0]"
SCHEMA = """CREATE TABLE "signals" (
signalregistry text(36) NOT NULL,
telescref text(20) NULL,
payload TEXT NULL,
    PRIMARY KEY (signalregistry),
    FOREIGN KEY (telescref) REFERENCES telescopes(telescregistry)
);
First 3 rows:
signalregistry    telescref    payload
AS1               T1           {"a": 1}
...

CREATE TABLE "telescopes" (
telescregistry text(20) NOT NULL,
    PRIMARY KEY (telescregistry)
);
First 3 rows:
telescregistry
T1
...
"""


def turn(number, obj, action, observation, thought="thinking", **extra):
    return {
        "turn": number,
        "thought": f"{thought} {number}",
        "interaction_object": obj,
        "action": action,
        "observation": observation + NOTE,
        **extra,
    }


HISTORY = [
    turn(1, "Environment", "get_schema()", "Tables: signals"),
    turn(2, "Environment", "get_knowledge_definition('SNQI')", '{"definition": "snr"}'),
    turn(3, "User", "ask('Which metric?')", "Use SNQI."),
    turn(4, "Environment", 'execute("SELECT 1")', "1"),
]


def test_transcript_layout_matches_the_authors_format() -> None:
    expected = "FIRST"
    for item in HISTORY:
        expected += (
            f"<thought>{item['thought']}</thought>\n"
            f"<interaction_object>{item['interaction_object']}</interaction_object>\n"
            f"<action>{item['action']}</action>\n\nObservation: {item['observation']}\n\n"
        )

    assert context.build_prompt("FIRST", HISTORY) == expected
    assert context.build_prompt("FIRST", []) == "FIRST"


def test_trimmed_layout_keeps_every_observation_and_only_the_latest_thought() -> None:
    prompt = context.build_prompt("FIRST", HISTORY, "trimmed")

    assert prompt.count("<thought>") == 1
    assert "<thought>thinking 4</thought>" in prompt
    for item in HISTORY:
        assert item["action"] in prompt
        assert item["observation"] in prompt


def test_memory_layout_only_appends_to_what_earlier_turns_showed() -> None:
    def memory_part(prompt: str) -> str:
        return prompt.split("# Actions so far")[0]

    earlier = memory_part(context.build_prompt("FIRST", HISTORY[:3], "memory"))
    later = memory_part(context.build_prompt("FIRST", HISTORY, "memory"))

    assert later.startswith(earlier)
    assert later != earlier


def test_memory_layout_stores_each_result_once_and_shows_the_last_turn() -> None:
    repeat = turn(5, "Environment", "get_schema()", context.REPEATED_ACTION, repeat_of=1)
    prompt = context.build_prompt("FIRST", HISTORY + [repeat], "memory")
    memory, tail = prompt.split("# Actions so far")

    assert memory.count("## Schema") == 1
    assert "## User answer\nQ: 'Which metric?'\nA: Use SNQI." in memory
    assert '## Query\nexecute("SELECT 1")\nResult: 1' in memory
    assert "SYSTEM NOTE" not in memory
    assert "5. get_schema()" in tail
    assert "<thought>thinking 5</thought>" in tail
    assert context.REPEATED_ACTION + NOTE in tail
    assert tail.count("<thought>") == 1


def test_memory_layout_points_to_memory_after_a_bulk_lookup() -> None:
    prompt = context.build_prompt("FIRST", HISTORY[:1], "memory")

    assert "## Schema\nTables: signals" in prompt
    assert "Observation: Added to memory above under Schema." + NOTE in prompt


def test_unknown_context_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        context.build_prompt("FIRST", [], "summary")


def test_compact_schema_keeps_columns_types_keys_and_one_sample_row() -> None:
    rows = {"signals": ("AS1   ", None, '{"a": 1}'), "telescopes": ("T1",)}

    listing = context.compact_schema(SCHEMA, rows)

    assert "signals(signalregistry text PK, telescref text, payload text)" in listing
    assert '  row: AS1 | NULL | {"a": 1}' in listing
    assert "telescopes(telescregistry text PK)" in listing
    assert "signals.telescref -> telescopes.telescregistry" in listing
    assert "First 3 rows" not in listing


def test_compact_schema_returns_unrecognized_text_unchanged() -> None:
    assert context.compact_schema("Schema not available") == "Schema not available"


def test_sample_rows_reads_the_first_row_of_each_table(tmp_path) -> None:
    path = tmp_path / "db.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE Signals (id TEXT, note TEXT)")
    connection.execute("INSERT INTO Signals VALUES ('AS1', NULL), ('AS2', 'x')")
    connection.commit()
    connection.close()

    assert context.sample_rows(str(path)) == {"signals": ("AS1", None)}


def test_compact_json_writes_one_line_per_entry() -> None:
    meanings = '{\n  "alien|signals|snr": "Signal to noise."\n}'
    definitions = '[\n  {"id": 1, "knowledge": "SNQI"},\n  {"id": 2, "knowledge": "AOI"}\n]'

    assert context.compact_json(meanings) == "signals.snr: Signal to noise."
    assert context.compact_json(definitions).count("\n") == 1
    assert context.compact_json("not json") == "not json"


def test_present_observation_leaves_the_transcript_layout_unchanged() -> None:
    assert context.present_observation("get_schema()", SCHEMA, "transcript") == SCHEMA
    assert context.present_observation("get_schema()", SCHEMA, "trimmed") != SCHEMA
    assert context.present_observation('execute("SELECT 1")', "1", "memory") == "1"


def test_no_definition_note_lists_priced_options_without_choosing_one() -> None:
    note = context.no_definition_note("SNQI", runner.ACTION_COSTS)

    assert note.startswith(context.NO_DEFINITION + " 'SNQI'.")
    assert "returns this same result" in note
    for option in (
        "get_all_external_knowledge_names()",
        "get_schema()",
        "execute(sql)",
        "ask(question)",
    ):
        assert option in note
    assert "(2)" in note and "(0.5)" in note
    assert "should" not in note and "must" not in note.lower()


def task(history=()) -> SampleStatus:
    status = SampleStatus(idx=0, original_data={}, remaining_budget=10.0, total_budget=18.0)
    status.interaction_history = list(history)
    return status


def executor(result):
    calls = []

    def run(action, status, data_path_base):
        calls.append(action)
        return result, True

    return run, calls


def test_a_withheld_or_misspelled_knowledge_name_gets_the_options_note() -> None:
    run, calls = executor(context.KNOWLEDGE_NOT_FOUND)
    status = task()
    status.parsed_action = "get_knowledge_definition('SNQI')"

    observation, repeat_of = runner.run_environment_action(status, run, "data")

    assert observation == context.no_definition_note("SNQI", runner.ACTION_COSTS)
    assert repeat_of is None
    assert calls == ["get_knowledge_definition('SNQI')"]


def test_an_identical_repeated_action_is_not_run_again() -> None:
    run, calls = executor("fresh")
    status = task(HISTORY)
    status.parsed_action = "get_schema()"

    observation, repeat_of = runner.run_environment_action(status, run, "data")

    assert observation == context.REPEATED_ACTION
    assert repeat_of == 1
    assert calls == []


def test_repeating_a_failed_knowledge_lookup_returns_the_same_note() -> None:
    note = context.no_definition_note("SNQI", runner.ACTION_COSTS)
    run, calls = executor("fresh")
    status = task([turn(1, "Environment", "get_knowledge_definition('SNQI')", note)])
    status.parsed_action = "get_knowledge_definition('SNQI')"

    observation, repeat_of = runner.run_environment_action(status, run, "data")

    assert observation == note
    assert repeat_of == 1
    assert calls == []


def test_a_different_action_is_run_and_shaped_for_the_layout() -> None:
    run, calls = executor('[\n  {"id": 1}\n]')
    status = task(HISTORY)
    status.parsed_action = "get_all_knowledge_definitions()"

    transcript, _ = runner.run_environment_action(status, run, "data")
    trimmed, _ = runner.run_environment_action(status, run, "data", "trimmed")

    assert transcript == '[\n  {"id": 1}\n]'
    assert trimmed == '{"id": 1}'
    assert len(calls) == 2


@pytest.mark.parametrize("mode", context.CONTEXT_MODES)
def test_every_layout_tells_the_agent_that_repeats_return_nothing_new(mode) -> None:
    template = prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", mode)

    assert "An identical repeated lookup never returns new information." in template.get_init_msg()


def test_the_instructions_and_example_match_the_layout() -> None:
    def template(mode):
        return prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", mode)

    assert "What you see each turn" not in template("transcript").get_init_msg()
    assert "Only your latest thought is shown" in template("trimmed").get_init_msg()
    assert "# Memory" in template("memory").get_init_msg()
    assert "# Memory" in template("memory").get_demos()
    assert template("trimmed").get_demos() == template("transcript").get_demos()
    assert "DDL format" in template("transcript").get_init_msg()
    assert "DDL format" not in template("memory").get_init_msg()


def test_repeating_an_action_that_errored_shows_the_error_again() -> None:
    run, calls = executor("fresh")
    error = "Error: Invalid arguments for get_column_meaning. Expected table_name, column_name."
    status = task([turn(1, "Environment", "get_column_meaning('signals')", error)])
    status.parsed_action = "get_column_meaning('signals')"

    observation, repeat_of = runner.run_environment_action(status, run, "data")

    assert observation == error
    assert repeat_of == 1
    assert calls == []


def test_compact_layout_keeps_every_thought() -> None:
    prompt = context.build_prompt("FIRST", HISTORY, "compact")

    assert prompt == context.build_prompt("FIRST", HISTORY, "transcript")
    assert context.present_observation("get_schema()", SCHEMA, "compact") != SCHEMA
    template = prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", "compact")
    assert "What you see each turn" not in template.get_init_msg()
    assert "DDL format" not in template.get_init_msg()


def test_thoughts_kept_sets_how_many_recent_thoughts_are_replayed() -> None:
    trimmed = context.build_prompt("FIRST", HISTORY, "trimmed", 3)
    memory = context.build_prompt("FIRST", HISTORY, "memory", 3)

    assert trimmed.count("<thought>") == 3
    assert "<thought>thinking 1</thought>" not in trimmed
    assert "# Last turns\n<thought>thinking 2</thought>" in memory
    assert memory.count("<thought>") == 3
    assert context.build_prompt("FIRST", HISTORY, "transcript", 3).count("<thought>") == 4


def test_the_prompt_reflects_thoughts_kept_and_the_brief_thought_tip() -> None:
    def text(mode, **options):
        return prompts.TemplateReActUserBirdInteract(
            "SQLite", "SQLite Database", mode, **options
        ).get_init_msg()

    assert "your last 3 thoughts" in text("memory", thoughts_kept=3)
    assert "Only your last 3 thoughts are shown" in text("trimmed", thoughts_kept=3)
    assert "Keep each thought short" in text("memory", brief_thoughts=True)
    assert "Keep each thought short" not in text("memory")
    assert text("transcript") == text("transcript", thoughts_kept=1, brief_thoughts=False)


@pytest.mark.parametrize("mode", context.CONTEXT_MODES)
def test_the_short_prompt_keeps_every_action_cost_and_rule(mode) -> None:
    short = prompts.TemplateReActUserBirdInteract(
        "SQLite", "SQLite Database", mode, short_prompt=True
    ).get_init_msg()
    full = prompts.TemplateReActUserBirdInteract("SQLite", "SQLite Database", mode).get_init_msg()

    for action in runner.ACTION_COSTS:
        assert f"`{action}(" in short
    for line in short.split("\n"):
        for action, cost in runner.ACTION_COSTS.items():
            if line.startswith(f"- `{action}("):
                assert f"Cost {cost}." in line
    for rule in (
        "<thought>",
        "<interaction_object>",
        "<action>",
        "Environment or User",
        "EACH ask() MUST COVER EXACTLY ONE POINT",
        "ONE STRING ENCLOSED IN QUOTES",
        "Remaining budget",
        "you must submit",
        "An identical repeated lookup never returns new information.",
    ):
        assert rule in short
    assert len(short) < 0.65 * len(full)
    assert "FIRED" not in short
