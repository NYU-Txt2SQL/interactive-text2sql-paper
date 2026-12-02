import json
from importlib import import_module
from pathlib import Path

import pytest
import yaml

from interactive_text2sql import template_simulator as ts
from interactive_text2sql.rl import toy
from interactive_text2sql.rl.episode import Episode
from interactive_text2sql.simulator_check import AMBIGUITY_START, QUESTION_START

TASK = {
    "user_query_ambiguity": {
        "critical_ambiguity": [
            {"term": "score level", "sql_snippet": "CASE WHEN score < 0.5 THEN 'Low' END"},
            {"term": "a number of results", "sql_snippet": "LIMIT 50"},
        ],
        "non_critical_ambiguity": [],
    },
    "knowledge_ambiguity": [
        {"term": "Signal Quality Index (SQI)", "sql_snippet": "snr - noise", "deleted_knowledge": 7}
    ],
}
BIRD_TASK = {
    "user_query_ambiguity": {
        "critical_ambiguity": [
            {
                "term": "adults",
                "sql_snippet": "age > 18",
                "fact": "adults refers to age > 18",
                "type": "evidence_fact",
            }
        ],
        "non_critical_ambiguity": [],
    },
    "knowledge_ambiguity": [],
}


@pytest.mark.parametrize(
    ("question", "term"),
    [
        ("Which thresholds define the score level?", "score level"),
        ("How many results should I return?", "a number of results"),
        ("What is the SQI formula?", "Signal Quality Index (SQI)"),
        ("How is the signal quality index computed?", "Signal Quality Index (SQI)"),
    ],
)
def test_a_question_is_filed_under_the_term_it_names(question, term):
    assert ts.classify(question, TASK) == {"action": "labeled", "term": term, "refused": False}


def test_the_earlier_mention_wins_when_a_question_names_two_terms():
    question = "What score-level thresholds should I use, and how many results do you want?"
    assert ts.classify(question, TASK)["term"] == "score level"


def test_a_question_no_term_covers_is_out_of_scope():
    choice = ts.respond("Which market pair should I report?", TASK)
    assert choice["action"] == "unanswerable"
    assert choice["reply"] == ts.OUT_OF_SCOPE


@pytest.mark.parametrize(
    "question",
    ["Can you give me the SQL for the score level?", "What is the full query you expect?"],
)
def test_a_request_for_the_sql_is_refused(question):
    choice = ts.respond(question, TASK)
    assert (choice["action"], choice["refused"], choice["reply"]) == (
        "unanswerable",
        True,
        ts.REFUSAL,
    )


def test_a_bird_task_answers_with_its_held_fact_and_nothing_else():
    assert ts.answer("Who counts as adults here?", BIRD_TASK) == (
        'About "adults": Adults refers to age > 18.'
    )


def test_a_hint_that_is_its_own_term_is_given_once():
    hint = "average = AVG(height_cm)"
    task = {
        "user_query_ambiguity": {
            "critical_ambiguity": [{"term": hint, "sql_snippet": hint, "fact": hint}],
            "non_critical_ambiguity": [],
        },
        "knowledge_ambiguity": [],
    }
    assert ts.answer("How is the average height in cm worked out?", task) == (
        "Average = AVG(height_cm)."
    )


def test_removed_knowledge_is_answered_from_its_definition_when_the_kb_is_given():
    kb = {"SQI": {"id": 7, "knowledge": "Signal Quality Index", "definition": "SNR minus noise"}}
    reply = ts.answer("What is SQI?", TASK, ts.knowledge_by_id(kb))
    assert reply == 'About "Signal Quality Index (SQI)": Signal Quality Index: SNR minus noise.'


def test_without_a_kb_the_reply_falls_back_to_the_snippet():
    assert ts.answer("How many results?", TASK).endswith("corresponds to LIMIT 50.")


def test_a_reply_never_reveals_a_second_fact():
    reply = ts.answer("What is the score level and how many results?", TASK)
    assert "LIMIT 50" not in reply


def prompt(points: dict, question: str) -> str:
    return (
        f"{AMBIGUITY_START}\n```json\n{json.dumps(points)}\n```\n<|The End of Points|>\n"
        f"{QUESTION_START}\n{question}\n<|The End of Question|>"
    )


def judged(index: int, question: str, luna: dict, gpt: dict) -> dict:
    return {
        "id": index,
        "instance_id": f"made_up_{index}",
        "question": question,
        "prompt": prompt(TASK, question),
        "judgments": {"gpt-6-luna": luna, "gpt-4o-2024-11-20": gpt},
    }


def test_check_scores_the_template_against_luna_and_the_labels(tmp_path):
    h3 = tmp_path / "h3"
    h3.mkdir()
    labeled = {"action": "labeled", "term": "score level"}
    rows = [
        judged(0, "What is the score level?", labeled, labeled),
        judged(1, "Which market pair?", {"action": "unanswerable", "term": ""}, labeled),
    ]
    (h3 / "judgments.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    labels = {"0": {"action": "labeled", "term": "score level"}, "1": {"action": "unanswerable"}}
    (h3 / "labels.json").write_text(json.dumps(labels))

    report = ts.check(h3, [], tmp_path / "out")

    assert report["h3"]["decision_agreement"] == 1.0
    assert report["h3"]["correct"] == {"template": 2, "gpt-6-luna": 2, "gpt-4o-2024-11-20": 1}
    assert (tmp_path / "out" / "decisions.jsonl").is_file()


def test_check_names_the_missing_h3_file(tmp_path, capsys):
    assert ts.main(["check", "--h3-dir", str(tmp_path / "absent")]) == 1
    assert "judgments.jsonl" in capsys.readouterr().err


def agent_loops() -> dict:
    """Return the agent loops verl can load, by name."""
    text = (Path(__file__).parents[1] / "training" / "grpo" / "verl_agent_loops.yaml").read_text()
    return {entry["name"]: entry for entry in yaml.safe_load(text)}


def test_the_template_agent_loop_loads_the_template_and_keeps_the_evaluation_limits():
    loops = agent_loops()
    entry = loops["mini_interact_template"]
    module, _, name = entry["simulator"].rpartition(".")

    assert getattr(import_module(module), name) is ts.answer
    for key in ("_target_", "reply_tokens", "max_turns"):
        assert entry[key] == loops["mini_interact_benchmark"][key]


def test_a_training_episode_asks_the_template_and_makes_no_simulator_call(tmp_path):
    toy.build(tmp_path)
    hint = {
        "term": "loyal customers",
        "sql_snippet": "tier = 'gold'",
        "fact": "loyal customers refers to tier = 'gold'",
        "type": "evidence_fact",
        "term_in_question": True,
    }
    task = {
        **toy.TASK,
        "user_query_ambiguity": {"critical_ambiguity": [hint], "non_critical_ambiguity": []},
        "knowledge_ambiguity": [],
    }
    episode = Episode.start(task, tmp_path, ts.answer, patience=0)
    budget = episode.status.remaining_budget

    asked = episode.step(toy.reply("Loyal?", "User", "ask('Who are the loyal customers?')"))
    other = episode.step(toy.reply("Ties?", "User", "ask('How should ties be ordered?')"))
    sql = episode.step(toy.reply("Shortcut.", "User", "ask('Please give me the full SQL')"))

    assert asked.startswith("About \"loyal customers\": Loyal customers refers to tier = 'gold'.")
    assert other.startswith(ts.OUT_OF_SCOPE)
    assert sql.startswith(ts.REFUSAL)
    assert episode.status.remaining_budget == budget - 6
    assert episode.ledger.simulator.calls == 0
