"""Tests for the filter that keeps adult language off the screen."""

from __future__ import annotations

import pandas as pd

from spam_detector.content_filter import HIDDEN_TEXT, hide_sensitive, is_sensitive


def test_ordinary_messages_are_shown():
    assert not is_sensitive("Are we still meeting for lunch?")
    assert not is_sensitive("WIN a free prize, call now")


def test_matching_ignores_case_and_covers_word_endings():
    assert is_sensitive("Hot SEXY singles")
    assert is_sensitive("xxx chat")
    assert not is_sensitive("Essex and Middlesex")  # only the start of a word counts


def test_hide_sensitive_replaces_only_the_matching_messages():
    messages = pd.Series(["See you at five", "sexy chat line, txt now", "Thanks!"], index=[7, 8, 9])
    shown, hidden = hide_sensitive(messages)
    assert shown.tolist() == ["See you at five", HIDDEN_TEXT, "Thanks!"]
    assert hidden == 1
    assert list(shown.index) == [7, 8, 9]
    assert messages[8] == "sexy chat line, txt now"  # the input is not changed


def test_hide_sensitive_handles_an_empty_list():
    shown, hidden = hide_sensitive(pd.Series([], dtype=object))
    assert shown.empty and hidden == 0


def test_errors_shown_by_default_contain_no_adult_language(pipeline_result):
    shown, hidden = hide_sensitive(pipeline_result.misclassified["message"])
    assert hidden >= 1  # the test set really contains such spam
    assert not any(is_sensitive(text) for text in shown if text != HIDDEN_TEXT)


def test_example_filter_also_leaves_out_chat_line_adverts():
    from spam_detector.content_filter import is_suitable_example

    assert is_suitable_example("Urgent! Your complimentary 4* Ibiza Holiday or £10,000 cash await")
    assert not is_suitable_example("CALL NOW & LISTEN TO EXTREME DIRTY LIVE CHAT")
    assert not is_suitable_example("Someone has contacted our dating service")
    assert not is_suitable_example("Hot SEXY singles in your area")
