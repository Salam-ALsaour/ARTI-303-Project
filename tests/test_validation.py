"""Tests for step 2, Validate."""

from __future__ import annotations

import pandas as pd
import pytest

from spam_detector.exceptions import DataValidationError
from spam_detector.validation import validate_messages, validate_single_message


def labelled(n_ham: int, n_spam: int) -> pd.DataFrame:
    """A clean labelled table with distinct messages."""
    return pd.DataFrame(
        {
            "label": ["ham"] * n_ham + ["spam"] * n_spam,
            "message": [f"normal message {i}" for i in range(n_ham)]
            + [f"win prize {i}" for i in range(n_spam)],
        },
        dtype=object,
    )


def test_clean_data_passes_with_nothing_to_fix():
    report = validate_messages(labelled(12, 12))
    assert report.is_valid
    assert report.warnings == []
    assert set(report.issue_counts.values()) == {0}
    report.raise_if_invalid()  # must not raise


def test_every_kind_of_issue_is_counted(messy_frame):
    report = validate_messages(messy_frame, min_per_class=1)
    assert report.is_valid
    assert report.issue_counts == {
        "missing_message": 1,
        "empty_message": 1,
        "missing_label": 1,
        "unknown_label": 1,
        "duplicate_rows": 1,
        "extra_whitespace": 2,  # "  win   a prize " and the blank "   "
        "html_entities": 1,
        "control_characters": 1,
        "extra_columns": 0,
    }
    assert len(report.warnings) == 8
    assert len(report.to_frame()) == 9


def test_validation_does_not_change_the_data(messy_frame):
    before = messy_frame.copy()
    validate_messages(messy_frame, min_per_class=1)
    pd.testing.assert_frame_equal(messy_frame, before)


def test_missing_message_column_is_an_error_that_lists_what_was_found():
    report = validate_messages(pd.DataFrame({"id": ["1"], "comment": ["hello"]}))
    assert not report.is_valid
    assert "No message column" in report.errors[0]
    assert "id, comment" in report.errors[0]
    with pytest.raises(DataValidationError, match="No message column"):
        report.raise_if_invalid()


def test_labels_are_required_for_training_but_not_for_prediction():
    frame = pd.DataFrame({"message": ["hello", "win a prize"]})
    assert "No label column" in validate_messages(frame, for_training=True).errors[0]
    assert validate_messages(frame, for_training=False).is_valid


def test_table_without_rows_is_an_error():
    report = validate_messages(pd.DataFrame({"label": [], "message": []}))
    assert "no data rows" in report.errors[0]


def test_too_few_examples_of_one_class_is_an_error():
    report = validate_messages(labelled(20, 3))
    assert not report.is_valid
    assert "20 normal (ham) and 3 spam" in report.errors[0]


def test_unlabelled_file_with_only_blank_rows_is_an_error():
    frame = pd.DataFrame({"message": ["  ", None]}, dtype=object)
    report = validate_messages(frame, for_training=False)
    assert "No usable messages" in report.errors[0]


def test_extra_columns_are_counted():
    frame = labelled(10, 10).assign(id="1", note="x")
    assert validate_messages(frame).issue_counts["extra_columns"] == 2


def test_real_dataset_issue_counts(raw_dataset):
    report = validate_messages(raw_dataset)
    assert report.is_valid
    assert report.issue_counts["duplicate_rows"] == 403
    assert report.issue_counts["html_entities"] == 309
    assert report.issue_counts["control_characters"] == 35
    assert report.issue_counts["missing_message"] == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "type a message"),
        ("   \n ", "type a message"),
        (None, "type a message"),
        ("!!! ... ???", "no letters or numbers"),
        ("x" * 1001, "longest message accepted"),
    ],
)
def test_single_message_problems_are_explained(text, expected):
    with pytest.raises(DataValidationError, match=expected):
        validate_single_message(text, max_chars=1000)


def test_single_message_is_returned_trimmed():
    assert validate_single_message("  Call me at 5  ") == "Call me at 5"
