"""Step 3 of the workflow: Clean.

Repairs what the Validate step reported and returns a tidy table with
exactly the columns the rest of the project needs.

``clean_text`` is also applied to every message a user types into the app,
so a new message is prepared in exactly the same way as the training data.
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field

import pandas as pd

from spam_detector.schema import LABEL, MESSAGE, normalise_label

logger = logging.getLogger(__name__)

# Some apostrophes, quotes and dashes in the dataset were saved with the wrong
# encoding and arrive as invisible control characters. Map them back.
_MISENCODED_PUNCTUATION = str.maketrans(
    {"\x85": "...", "\x91": "'", "\x92": "'", "\x93": '"', "\x94": '"', "\x96": "-", "\x97": "-"}
)
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WHITESPACE = re.compile(r"\s+")


@dataclass
class CleaningReport:
    """How many rows came in, how many were removed and why."""

    rows_in: int
    rows_out: int
    dropped_missing: int
    dropped_unknown_label: int
    dropped_empty: int
    dropped_duplicates: int
    messages_modified: int
    examples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def rows_removed(self) -> int:
        """Total number of rows removed for any reason."""
        return self.rows_in - self.rows_out

    def to_frame(self) -> pd.DataFrame:
        """The cleaning actions as a table, ready to display."""
        rows = [
            ("Rows received", self.rows_in),
            ("Removed: missing message or label", self.dropped_missing),
            ("Removed: label is not ham or spam", self.dropped_unknown_label),
            ("Removed: blank message", self.dropped_empty),
            ("Removed: duplicate of an earlier row", self.dropped_duplicates),
            ("Rows kept", self.rows_out),
            ("Messages whose text was tidied", self.messages_modified),
        ]
        return pd.DataFrame(rows, columns=["Action", "Rows"])


def clean_text(text: object) -> str:
    """Tidy one message without changing its meaning.

    1. Turn HTML codes back into characters (``&amp;`` becomes ``&``).
    2. Repair punctuation that was saved with the wrong encoding.
    3. Remove any other invisible control characters.
    4. Collapse runs of spaces, tabs and line breaks into one space and trim.

    Upper and lower case are kept; the Transform step lower-cases words itself.

    >>> clean_text("  WIN &pound;100   now &lt;#&gt; ")
    'WIN £100 now <#>'
    """
    text = html.unescape(str(text))
    text = text.translate(_MISENCODED_PUNCTUATION)
    text = _CONTROL_CHARACTERS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def clean_messages(
    frame: pd.DataFrame, remove_duplicates: bool = True
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a validated messages table.

    Every removed row is counted under exactly one reason, checked in this
    order: missing value, unknown label, blank message, duplicate.

    Args:
        frame: Output of the Load step that passed validation.
        remove_duplicates: Drop repeated rows. Use True for training data, so
            the same message cannot be in both the training and the test set.
            Use False when every input row should receive a prediction.

    Returns:
        The cleaned table (``label`` and ``message``, or only ``message`` when
        the input has no labels) and a CleaningReport.
    """
    frame = frame.reset_index(drop=True)
    has_label = LABEL in frame.columns
    rows_in = len(frame)

    missing = frame[MESSAGE].isna()
    labels = None
    unknown_label = pd.Series(False, index=frame.index)
    if has_label:
        missing = missing | frame[LABEL].isna()
        labels = frame[LABEL].map(normalise_label)
        unknown_label = ~missing & labels.isna()

    original = frame[MESSAGE].fillna("").astype(str)
    cleaned = original.map(clean_text)
    empty = ~missing & ~unknown_label & (cleaned == "")
    keep = ~(missing | unknown_label | empty)

    columns = {LABEL: labels[keep]} if has_label else {}
    columns[MESSAGE] = cleaned[keep]
    result = pd.DataFrame(columns)

    changed = keep & (cleaned != original)
    examples = _pick_examples(original[changed])

    n_duplicates = 0
    if remove_duplicates:
        duplicated = result.duplicated(keep="first")
        n_duplicates = int(duplicated.sum())
        result = result[~duplicated]
    result = result.reset_index(drop=True)

    report = CleaningReport(
        rows_in=rows_in,
        rows_out=len(result),
        dropped_missing=int(missing.sum()),
        dropped_unknown_label=int(unknown_label.sum()),
        dropped_empty=int(empty.sum()),
        dropped_duplicates=n_duplicates,
        messages_modified=int(changed.sum()),
        examples=examples,
    )
    logger.info(
        "Cleaning kept %d of %d rows (%d duplicates removed, %d messages tidied)",
        report.rows_out,
        report.rows_in,
        report.dropped_duplicates,
        report.messages_modified,
    )
    return result, report


def _pick_examples(changed_messages: pd.Series, limit: int = 3) -> list[tuple[str, str]]:
    """Choose a few short before/after pairs that show different kinds of repair."""
    # Shortest first (easiest to compare side by side); ties in alphabetical order.
    candidates = sorted(set(changed_messages), key=lambda text: (len(text), text))
    kinds_of_repair = (re.compile(r"&amp;"), re.compile(r"&[lg]t;"), _CONTROL_CHARACTERS)
    chosen: list[str] = []
    for pattern in kinds_of_repair:
        example = next((text for text in candidates if pattern.search(text)), None)
        if example is not None and example not in chosen:
            chosen.append(example)
    chosen += [text for text in candidates if text not in chosen][: max(0, limit - len(chosen))]
    return [(text, clean_text(text)) for text in chosen[:limit]]
