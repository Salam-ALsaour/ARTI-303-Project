"""Step 6 of the workflow: Transform.

A model cannot read text, so this step turns the cleaned messages into
numbers in three moves:

1. **Encode the labels**: spam becomes 1 and ham becomes 0.
2. **Split** the data into a training set (to learn from) and a test set
   (kept aside to measure the model on messages it has never seen). The split
   is stratified, which keeps the same share of spam in both parts.
3. **Vectorize the text with TF-IDF**: each message becomes a row of numbers,
   one per word in the vocabulary. A word scores high when it appears in the
   message but is rare across all messages, so distinctive words such as
   "prize" count for more than everyday words such as "the".

The vocabulary is learned from the training set only. Letting it see the test
set would leak information and make the results look better than they are.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from spam_detector.config import Config, FeatureConfig
from spam_detector.exceptions import DataValidationError
from spam_detector.schema import LABEL, MESSAGE, SPAM

logger = logging.getLogger(__name__)


@dataclass
class TransformResult:
    """The data in the form the model needs."""

    train: pd.DataFrame  # training rows: label, message
    test: pd.DataFrame  # test rows: label, message
    X_train: Any  # sparse table of TF-IDF numbers, one row per training message
    X_test: Any  # the same for the test messages
    y_train: np.ndarray  # 1 = spam, 0 = ham
    y_test: np.ndarray
    vectorizer: TfidfVectorizer  # remembers the vocabulary, reused for new messages

    @property
    def n_words(self) -> int:
        """Size of the vocabulary (number of columns in the TF-IDF table)."""
        return int(self.X_train.shape[1])


def encode_labels(labels: pd.Series) -> np.ndarray:
    """Turn the text labels into numbers: spam = 1, ham = 0."""
    return (labels == SPAM).astype(int).to_numpy()


def split_train_test(
    frame: pd.DataFrame, test_size: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into training and test rows, keeping the spam share equal in both.

    ``random_state`` fixes the shuffle, so every run gives the same split and
    the same results.

    Raises:
        DataValidationError: There are too few messages to split this way.
    """
    try:
        train, test = train_test_split(
            frame, test_size=test_size, random_state=random_state, stratify=frame[LABEL]
        )
    except ValueError as exc:
        raise DataValidationError(
            f"There are too few messages to split into training and test sets ({exc})."
        ) from exc
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_vectorizer(features: FeatureConfig) -> TfidfVectorizer:
    """Create the TF-IDF vectorizer described by the configuration.

    Words are lower-cased, so "FREE" and "free" count as the same word.
    ``ngram_max: 2`` would also count pairs of neighbouring words.
    """
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, features.ngram_max),
        min_df=features.min_df,
        max_features=features.max_features,
    )


def transform(frame: pd.DataFrame, config: Config) -> TransformResult:
    """Run the whole Transform step on a cleaned, labelled table.

    Raises:
        DataValidationError: The data cannot be split, or no words are left
            to learn from.
    """
    train, test = split_train_test(frame, config.model.test_size, config.model.random_state)
    vectorizer = build_vectorizer(config.features)
    try:
        X_train = vectorizer.fit_transform(train[MESSAGE])
    except ValueError as exc:
        raise DataValidationError(
            "No usable words were found in the training messages, so there is nothing to learn from."
        ) from exc
    X_test = vectorizer.transform(test[MESSAGE])

    result = TransformResult(
        train=train,
        test=test,
        X_train=X_train,
        X_test=X_test,
        y_train=encode_labels(train[LABEL]),
        y_test=encode_labels(test[LABEL]),
        vectorizer=vectorizer,
    )
    logger.info(
        "Transformed %d training and %d test messages into %d TF-IDF columns",
        len(train),
        len(test),
        result.n_words,
    )
    return result


def message_weights(vectorizer: TfidfVectorizer, message: str, top_n: int = 8) -> pd.DataFrame:
    """Show the TF-IDF numbers of one message: its words and their weights.

    Useful for explaining what the Transform step produces.
    """
    row = vectorizer.transform([message]).toarray().ravel()
    words = vectorizer.get_feature_names_out()
    order = [index for index in np.argsort(-row, kind="stable") if row[index] > 0][:top_n]
    return pd.DataFrame(
        {
            "word": [words[index] for index in order],
            "tfidf_weight": [round(float(row[index]), 3) for index in order],
        }
    )
