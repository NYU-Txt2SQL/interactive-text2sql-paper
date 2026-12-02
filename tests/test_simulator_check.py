import json

import pytest

from interactive_text2sql.simulator_check import (
    AMBIGUITY_START,
    PRIMARY,
    QUESTION_START,
    REFERENCE,
    SEGMENTS_START,
    ambiguities,
    cohen_kappa,
    decision,
    labeled_terms,
    parse_action,
    review_items,
    spread_sample,
    summarize,
    term_groups,
)

POINTS = {
    "user_query_ambiguity": {
        "critical_ambiguity": [{"term": "scan quality", "sql_snippet": "AVG(x)"}],
        "non_critical_ambiguity": [{"term": "sort", "sql_snippet": "ORDER BY y"}],
    },
    "knowledge_ambiguity": [{"term": "scan quality", "sql_snippet": "AVG(x)"}],
}


def prompt(points: dict = POINTS) -> str:
    return (
        f"{AMBIGUITY_START}\n```json\n{json.dumps(points)}\n```\n<|The End of All|>\n"
        f"{SEGMENTS_START}\nSELECT 1\n<|The End of Segments|>\n"
        f"{QUESTION_START}\nWhich one?\n<|The End of Question|>"
    )


def record(index: int, primary: str, reference: str) -> dict:
    return {
        "id": index,
        "instance_id": f"alien_{index}",
        "user_query": "Show scans",
        "question": "Which one?",
        "prompt": prompt(),
        "judgments": {
            PRIMARY: {**parse_action(f"<s>{primary}</s>"), "response": "secret luna"},
            REFERENCE: {**parse_action(f"<s>{reference}</s>"), "response": "secret gpt"},
        },
    }


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('<think>x</think>\n<s>labeled("scan quality")</s>', ("labeled", "scan quality")),
        ('<s>**labeled("sort")**</s>', ("labeled", "sort")),
        ('<s>unlabeled("ORDER BY y")</s>', ("unlabeled", "")),
        ("<s>unanswerable()</s>", ("unanswerable", "")),
        ("no action at all", ("invalid", "")),
    ],
)
def test_parse_action_reads_the_chosen_action(response: str, expected: tuple) -> None:
    choice = parse_action(response)

    assert (choice["action"], choice["term"]) == expected


def test_decisions_ignore_term_case_and_unlabeled_segments() -> None:
    assert decision({"action": "labeled", "term": "Scan  Quality"}) == "labeled:scan quality"
    assert decision({"action": "unlabeled", "term": ""}) == "unlabeled"


def test_labeled_terms_lists_each_term_once() -> None:
    terms = labeled_terms(ambiguities(prompt()))

    assert [t["term"] for t in terms] == ["scan quality", "sort"]


def test_second_phase_prompt_has_no_ambiguity_points() -> None:
    assert not ambiguities(prompt({}))


def test_spread_sample_takes_databases_in_turn_and_tasks_before_repeats() -> None:
    questions = [
        {"instance_id": task, "database": task.split("_")[0], "question": f"{task} {n}"}
        for task in ("alien_1", "alien_2", "vaccine_1")
        for n in range(3)
    ]

    sample = spread_sample(questions, 4)

    assert [q["database"] for q in sample] == ["alien", "vaccine", "alien", "vaccine"]
    assert {q["instance_id"] for q in sample[::2]} == {"alien_1", "alien_2"}
    assert [q["id"] for q in sample] == [0, 1, 2, 3]


def test_review_items_hold_every_disagreement_and_no_model_output() -> None:
    records = [record(i, 'labeled("sort")', 'labeled("sort")') for i in range(20)]
    records.append(record(20, 'labeled("sort")', "unanswerable()"))

    items = review_items(records, agreed_sample=10)

    assert len(items) == 11
    assert 20 in {item["id"] for item in items}
    assert "judgments" not in items[0]
    assert "secret" not in json.dumps(items)


def test_kappa_is_one_for_perfect_agreement_and_zero_for_chance() -> None:
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0)


def test_summary_keeps_luna_until_gpt4o_leads_by_the_margin() -> None:
    records = [record(i, "unanswerable()", 'labeled("sort")') for i in range(5)]
    labels = {str(i): {"action": "labeled", "term": "sort"} for i in range(4)}
    labels["4"] = {"action": "cannot_tell", "term": ""}

    summary = summarize(records, labels)

    assert summary["correct"] == {PRIMARY: 0, REFERENCE: 4}
    assert (summary["labeled"], summary["cannot_tell"]) == (4, 1)
    assert summary["switch"] is False

    labels["4"] = {"action": "labeled", "term": "sort"}
    assert summarize(records, labels)["switch"] is True


def test_terms_with_the_same_sql_are_one_decision_but_rounding_is_not() -> None:
    points = {
        "user_query_ambiguity": {
            "critical_ambiguity": [
                {"term": "profit ratio", "sql_snippet": "a / b", "type": "intent_ambiguity"}
            ],
            "non_critical_ambiguity": [
                {"term": "decimal", "sql_snippet": "a / b", "type": "decimal_ambiguity"}
            ],
        },
        "knowledge_ambiguity": [
            {
                "term": "Profit Factor",
                "sql_snippet": "a  /  b",
                "type": "knowledge_linking_ambiguity",
            }
        ],
    }
    groups = term_groups(points)

    assert decision({"action": "labeled", "term": "Profit Factor"}, groups) == decision(
        {"action": "labeled", "term": "profit ratio"}, groups
    )
    assert decision({"action": "labeled", "term": "decimal"}, groups) == "labeled:decimal"


def test_a_model_is_right_when_its_choice_is_any_accepted_answer() -> None:
    records = [record(0, "unanswerable()", 'labeled("sort")')]
    labels = {
        "0": {
            "answers": [
                {"action": "unanswerable", "term": ""},
                {"action": "labeled", "term": "sort"},
            ]
        }
    }

    assert summarize(records, labels)["correct"] == {PRIMARY: 1, REFERENCE: 1}
