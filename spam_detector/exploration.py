"""Step 4 of the workflow: Explore.

Describes the cleaned data with numbers: how many messages of each class,
how long they are, which tell-tale signs they contain, and which words are
most common. The Visualize step draws charts from these results.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from spam_detector.schema import LABEL, MESSAGE, VALID_LABELS

logger = logging.getLogger(__name__)

# Tell-tale signs worth counting in each class.
SIGNALS = {
    "A number with 5 or more digits": re.compile(r"\d{5,}"),
    "A word in CAPITALS (3+ letters)": re.compile(r"\b[A-Z]{3,}\b"),
    "A currency sign (£ $ €)": re.compile(r"[£$€]"),
    "A web link": re.compile(r"https?://|www\.", re.IGNORECASE),
}

# Word pieces left over when an apostrophe splits "don't", "didn't" and so on.
_CONTRACTION_LEFTOVERS = (
    "don",
    "dont",
    "didn",
    "doesn",
    "isn",
    "wasn",
    "aren",
    "haven",
    "hasn",
    "couldn",
    "wouldn",
    "shouldn",
)
_STOP_WORDS = sorted(ENGLISH_STOP_WORDS.union(_CONTRACTION_LEFTOVERS))
_WORD_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"  # words of three or more letters


@dataclass
class ExplorationResult:
    """Everything the Explore step measured."""

    n_messages: int
    class_counts: pd.DataFrame  # one row per class: messages, percent
    length_stats: pd.DataFrame  # one row per class: characters and words
    signals: pd.DataFrame  # one row per sign: percent of ham / spam messages containing it
    top_words: dict[str, pd.DataFrame]  # class -> word, messages, percent


def add_text_measures(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``char_count`` and ``word_count`` columns added."""
    text = frame[MESSAGE].astype(str)
    return frame.assign(
        char_count=text.map(len).astype(int),
        word_count=text.map(lambda value: len(value.split())).astype(int),
    )


def explore(frame: pd.DataFrame, top_n: int = 12) -> ExplorationResult:
    """Summarise a cleaned, labelled messages table.

    Args:
        frame: Output of the Clean step (needs ``label`` and ``message``).
        top_n: How many of the most common words to keep for each class.
    """
    measured = add_text_measures(frame)
    labels = [label for label in VALID_LABELS if (measured[LABEL] == label).any()]

    counts = measured[LABEL].value_counts().reindex(labels)
    class_counts = pd.DataFrame(
        {"messages": counts.astype(int), "percent": (counts / len(measured) * 100).round(2)}
    )

    grouped = measured.groupby(LABEL)
    length_stats = pd.DataFrame(
        {
            "mean_characters": grouped["char_count"].mean().round(1),
            "median_characters": grouped["char_count"].median(),
            "longest_characters": grouped["char_count"].max(),
            "mean_words": grouped["word_count"].mean().round(1),
            "median_words": grouped["word_count"].median(),
        }
    ).reindex(labels)

    signals = pd.DataFrame(
        {
            label: {
                name: round(
                    float(
                        _share_matching(measured.loc[measured[LABEL] == label, MESSAGE], pattern)
                    ),
                    1,
                )
                for name, pattern in SIGNALS.items()
            }
            for label in labels
        }
    )
    signals.index.name = "sign"

    top_words = {
        label: most_common_words(measured.loc[measured[LABEL] == label, MESSAGE], top_n)
        for label in labels
    }

    logger.info(
        "Explored %d messages: %s",
        len(measured),
        ", ".join(f"{label}={int(counts[label])}" for label in labels),
    )
    return ExplorationResult(
        n_messages=len(measured),
        class_counts=class_counts,
        length_stats=length_stats,
        signals=signals,
        top_words=top_words,
    )


def most_common_words(messages: pd.Series, top_n: int = 12) -> pd.DataFrame:
    """Rank words by how many of the given messages contain them.

    Very common English words ("the", "you", "and") are skipped because they
    appear everywhere and say nothing about spam.

    Returns:
        A table with ``word``, ``messages`` (how many contain it) and
        ``percent`` (of the given messages), most common first.
    """
    empty = pd.DataFrame(columns=["word", "messages", "percent"])
    if len(messages) == 0:
        return empty
    counter = CountVectorizer(stop_words=_STOP_WORDS, token_pattern=_WORD_PATTERN, binary=True)
    try:
        matrix = counter.fit_transform(messages.astype(str))
    except ValueError:  # no words left after removing the common ones
        return empty
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    words = counter.get_feature_names_out()
    # Most messages first; alphabetical order breaks ties so the result is repeatable.
    order = sorted(range(len(words)), key=lambda i: (-totals[i], words[i]))[:top_n]
    return pd.DataFrame(
        {
            "word": [words[i] for i in order],
            "messages": [int(totals[i]) for i in order],
            "percent": [round(float(totals[i]) / len(messages) * 100, 1) for i in order],
        }
    )


def _share_matching(messages: pd.Series, pattern: re.Pattern[str]) -> float:
    """Percent of messages in which ``pattern`` appears."""
    if len(messages) == 0:
        return 0.0
    return messages.map(lambda value: bool(pattern.search(str(value)))).mean() * 100
