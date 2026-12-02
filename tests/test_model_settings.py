import pytest

from interactive_text2sql.model_settings import chat_template_kwargs


def test_thinking_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LOCAL_CHAT_TEMPLATE_KWARGS", raising=False)

    assert chat_template_kwargs() == {"enable_thinking": False}


def test_an_empty_override_keeps_thinking_off(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", "{}")

    assert chat_template_kwargs() == {"enable_thinking": False}


def test_overrides_are_merged_over_the_default(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": true, "x": 1}')

    assert chat_template_kwargs() == {"enable_thinking": True, "x": 1}


def test_a_non_object_override_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_CHAT_TEMPLATE_KWARGS", "[1]")

    with pytest.raises(ValueError, match="JSON object"):
        chat_template_kwargs()
