"""Tests for step 3, Clean."""

from __future__ import annotations

import pandas as pd
import pytest

from spam_detector.cleaning import clean_messages, clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  hello   world \n", "hello world"),  # spaces trimmed and collapsed
        ("fish &amp; chips", "fish & chips"),  # HTML code
        ("call &lt;#&gt; now", "call <#> now"),
        ("it\x92s here", "it's here"),  # mis-encoded apostrophe
        ("\x93quote\x94 \x96 done", '"quote" - done'),
        ("tab\there\x00", "tab here"),  # other control characters become spaces
        ("WIN £100 NOW", "WIN £100 NOW"),  # case and symbols are kept
        ("", ""),
        (12345, "12345"),  # non-text input is converted
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_cleaning_twice_changes_nothing_on_the_real_data(raw_dataset):
    once = raw_dataset["message"].map(clean_text)
    assert once.map(clean_text).equals(once)


def test_every_removed_row_is_counted_once(messy_frame):
    clean, report = clean_messages(messy_frame)
    assert report.rows_in == 9
    assert report.dropped_missing == 2  # one without a label, one without a message
    assert report.dropped_unknown_label == 1
    assert report.dropped_empty == 1
    assert report.dropped_duplicates == 1
    assert report.rows_out == len(clean) == 4
    removed = (
        report.dropped_missing
        + report.dropped_unknown_label
        + report.dropped_empty
        + report.dropped_duplicates
    )
    assert report.rows_in - report.rows_out == removed == report.rows_removed


def test_cleaned_table_is_tidy(messy_frame):
    clean, report = clean_messages(messy_frame)
    assert list(clean.columns) == ["label", "message"]
    assert clean.values.tolist() == [
        ["ham", "hello there"],
        ["spam", "win a prize"],  # label normalised, spaces collapsed
        ["ham", "fish & chips"],
        ["spam", "it's yours"],
    ]
    assert report.messages_modified == 3
    assert list(clean.index) == [0, 1, 2, 3]


def test_duplicates_that_only_appear_after_tidying_are_removed():
    frame = pd.DataFrame(
        {"label": ["ham", "ham"], "message": ["see  you soon", "see you soon "]}, dtype=object
    )
    clean, report = clean_messages(frame)
    assert len(clean) == 1
    assert report.dropped_duplicates == 1


def test_duplicates_can_be_kept_for_prediction():
    frame = pd.DataFrame({"message": ["hi", "hi", None, "  "]}, dtype=object)
    clean, report = clean_messages(frame, remove_duplicates=False)
    assert clean["message"].tolist() == ["hi", "hi"]
    assert list(clean.columns) == ["message"]
    assert (report.dropped_missing, report.dropped_empty, report.dropped_duplicates) == (1, 1, 0)


def test_input_is_not_modified(messy_frame):
    before = messy_frame.copy()
    clean_messages(messy_frame)
    pd.testing.assert_frame_equal(messy_frame, before)


def test_real_dataset_after_cleaning(raw_dataset):
    clean, report = clean_messages(raw_dataset)
    assert report.rows_in == 5574
    assert report.dropped_duplicates == 414
    assert report.rows_out == 5160
    assert clean["label"].value_counts().to_dict() == {"ham": 4518, "spam": 642}
    assert not clean.duplicated().any()
    assert (clean["message"].map(len) > 0).all()
    assert len(report.examples) == 3
    assert all(before != after for before, after in report.examples)
