"""Step 2 of the workflow: Validate.

Checks loaded data before anything else touches it and sorts what it finds
into two groups:

* **errors** make the data unusable (no message column, no rows, too few
  labelled examples). The workflow stops and tells the user why;
* **issues** are things the Clean step can repair (blank rows, duplicates,
  untidy text). They are counted and reported, not fatal.

Validation never changes the data.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pandas as pd

from spam_detector.exceptions import DataValidationError
from spam_detector.schema import HAM, LABEL, MESSAGE, SPAM, normalise_label

logger = logging.getLogger(__name__)

HTML_ENTITY = re.compile(r"&(?:[a-zA-Z]+|#\d+);")
CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
EXTRA_WHITESPACE = re.compile(r"^\s|\s$|\s{2,}")

# check name -> (what was checked, what the Clean step does when it is found)
CHECKS = {
    "missing_message": ("Rows with no message", "Row removed"),
    "missing_label": ("Rows with no label", "Row removed"),
    "unknown_label": ("Rows whose label is not ham or spam", "Row removed"),
    "empty_message": ("Rows whose message is blank", "Row removed"),
    "duplicate_rows": ("Rows that exactly repeat an earlier row", "Extra copies removed"),
    "extra_whitespace": ("Messages with extra spaces", "Spaces trimmed and collapsed"),
    "html_entities": (
        "Messages with HTML codes such as &lt; or &amp;",
        "Codes turned back into characters",
    ),
    "control_characters": (
        "Messages with invisible control characters",
        "Replaced with normal punctuation",
    ),
    "extra_columns": ("Columns other than label and message", "Column ignored"),
}


@dataclass
class ValidationReport:
    """What the Validate step found."""

    n_rows: int
    columns: list[str]
    has_label: bool
    errors: list[str] = field(default_factory=list)
    issue_counts: dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """True when there is no blocking error."""
        return not self.errors

    @property
    def warnings(self) -> list[str]:
        """One sentence for every fixable issue that was found."""
        return [
            f"{CHECKS[name][0]}: {count:,}"
            for name, count in self.issue_counts.items()
            if count > 0
        ]

    def raise_if_invalid(self) -> None:
        """Stop the workflow with a clear message if the data is unusable."""
        if self.errors:
            raise DataValidationError(" ".join(self.errors))

    def to_frame(self) -> pd.DataFrame:
        """The checks as a table, ready to display."""
        rows = [
            {
                "Check": CHECKS[name][0],
                "Found": count,
                "What the Clean step does": CHECKS[name][1] if count else "Nothing to fix",
            }
            for name, count in self.issue_counts.items()
        ]
        return pd.DataFrame(rows, columns=["Check", "Found", "What the Clean step does"])


def validate_messages(
    frame: pd.DataFrame, for_training: bool = True, min_per_class: int = 10
) -> ValidationReport:
    """Check a loaded messages table.

    Args:
        frame: Output of the Load step.
        for_training: True when the data will train the model, which needs a
            ``label`` column and enough examples of both classes. False when
            the messages only need a prediction.
        min_per_class: Fewest usable ham and spam messages accepted for training.

    Returns:
        A ValidationReport. Call ``raise_if_invalid()`` on it to stop on errors.
    """
    report = ValidationReport(
        n_rows=len(frame),
        columns=[str(column) for column in frame.columns],
        has_label=LABEL in frame.columns,
    )

    if MESSAGE not in frame.columns:
        report.errors.append(
            "No message column found. The file needs a column named 'message' "
            f"(or 'text' / 'sms'). Columns found: {', '.join(report.columns) or 'none'}."
        )
    if for_training and not report.has_label:
        report.errors.append(
            "No label column found. Training data needs a column named 'label' "
            "whose values are ham or spam."
        )
    if len(frame) == 0:
        report.errors.append("The file has no data rows.")
    if report.errors:
        logger.error("Validation failed: %s", " ".join(report.errors))
        return report

    counts = report.issue_counts
    missing_message = frame[MESSAGE].isna()
    text = frame[MESSAGE].fillna("").astype(str)
    blank = ~missing_message & text.map(lambda value: not value.strip())
    usable = ~missing_message & ~blank
    counts["missing_message"] = int(missing_message.sum())
    counts["empty_message"] = int(blank.sum())

    labels = None
    if report.has_label:
        missing_label = frame[LABEL].isna()
        labels = frame[LABEL].map(normalise_label)
        unknown_label = ~missing_label & labels.isna()
        usable &= ~missing_label & ~unknown_label
        counts["missing_label"] = int(missing_label.sum())
        counts["unknown_label"] = int(unknown_label.sum())

    if for_training:
        counts["duplicate_rows"] = int(frame.duplicated(subset=[LABEL, MESSAGE]).sum())
    counts["extra_whitespace"] = _count_matches(text, EXTRA_WHITESPACE)
    counts["html_entities"] = _count_matches(text, HTML_ENTITY)
    counts["control_characters"] = _count_matches(text, CONTROL_CHARACTER)
    counts["extra_columns"] = sum(column not in (LABEL, MESSAGE) for column in frame.columns)

    if for_training:
        per_class = labels[usable].value_counts()
        n_ham, n_spam = int(per_class.get(HAM, 0)), int(per_class.get(SPAM, 0))
        if min(n_ham, n_spam) < min_per_class:
            report.errors.append(
                f"Training needs at least {min_per_class} usable messages of each kind, "
                f"but the file has {n_ham:,} normal (ham) and {n_spam:,} spam."
            )
    elif not usable.any():
        report.errors.append("No usable messages found: every row is empty.")

    if report.errors:
        logger.error("Validation failed: %s", " ".join(report.errors))
    else:
        logger.info(
            "Validation passed: %d rows, %d kind(s) of fixable issue",
            report.n_rows,
            len(report.warnings),
        )
    return report


def _count_matches(text: pd.Series, pattern: re.Pattern[str]) -> int:
    """Count the messages in which ``pattern`` appears at least once."""
    return int(text.map(lambda value: bool(pattern.search(value))).sum())


def validate_single_message(text: object, max_chars: int = 1000) -> str:
    """Check one message typed by a user and return it without outer spaces.

    Raises:
        DataValidationError: The message is empty, has no letters or digits,
            or is longer than ``max_chars``.
    """
    message = "" if text is None else str(text).strip()
    if not message:
        raise DataValidationError("Please type a message first.")
    if len(message) > max_chars:
        raise DataValidationError(
            f"This message has {len(message):,} characters. The longest message accepted is {max_chars:,}."
        )
    if not any(character.isalnum() for character in message):
        raise DataValidationError(
            "This message has no letters or numbers, so there is nothing to check."
        )
    return message
