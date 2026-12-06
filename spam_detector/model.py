"""The AI part: a Naive Bayes classifier that separates spam from normal messages.

How it works, in plain words: during training the model counts how much each
word is used in spam and in normal messages. For a new message it combines
the evidence of all its words into one number, the probability that the
message is spam. If that probability reaches the threshold (0.5 by default)
the message is flagged.

Multinomial Naive Bayes is a classic choice for text: it trains in
milliseconds, needs little data, and every decision can be explained by
listing the words that caused it.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from spam_detector.cleaning import clean_text
from spam_detector.config import Config
from spam_detector.exceptions import ModelError
from spam_detector.schema import HAM, LABEL, MESSAGE, SPAM
from spam_detector.transform import build_vectorizer

logger = logging.getLogger(__name__)

SCORES = ("accuracy", "precision", "recall", "f1")


@dataclass
class SpamClassifier:
    """A trained model together with the vectorizer that prepares its input.

    Keeping the two together guarantees that a new message is turned into
    numbers with exactly the vocabulary the model was trained on.
    """

    vectorizer: TfidfVectorizer
    model: MultinomialNB
    threshold: float = 0.5

    def spam_probability(self, messages: Iterable[str]) -> np.ndarray:
        """Return the probability (0 to 1) that each message is spam.

        Messages are cleaned with ``clean_text`` first, the same way the
        training data was.
        """
        cleaned = [clean_text(message) for message in messages]
        if not cleaned:
            return np.array([], dtype=float)
        features = self.vectorizer.transform(cleaned)
        return self.model.predict_proba(features)[:, self._spam_column]

    def predict(self, messages: Iterable[str], threshold: float | None = None) -> pd.DataFrame:
        """Classify messages.

        Args:
            messages: The texts to check.
            threshold: Flag a message as spam when its probability is at least
                this value. Defaults to the classifier's own threshold.

        Returns:
            A table with ``message``, ``spam_probability`` and ``prediction``
            ("spam" or "ham").
        """
        messages = [str(message) for message in messages]
        probability = self.spam_probability(messages)
        cutoff = self.threshold if threshold is None else threshold
        return pd.DataFrame(
            {
                MESSAGE: messages,
                "spam_probability": np.round(probability, 4),
                "prediction": labels_from_probability(probability, cutoff),
            }
        )

    def explain(self, message: str) -> pd.DataFrame:
        """List the words of one message that the model knows and which way each one pushes.

        Returns:
            A table with ``word`` and ``weight``, strongest spam word first.
            A positive weight points to spam, a negative weight to normal.
            Words the model never saw during training are not listed; they
            have no influence on the result.
        """
        row = self.vectorizer.transform([clean_text(message)]).toarray().ravel()
        known = np.flatnonzero(row)
        weights = row[known] * self._spam_log_odds[known]
        words = self.vectorizer.get_feature_names_out()[known]
        table = pd.DataFrame({"word": words, "weight": np.round(weights, 3)})
        return table.sort_values(["weight", "word"], ascending=[False, True]).reset_index(drop=True)

    def strongest_spam_words(self, top_n: int = 15) -> pd.DataFrame:
        """Return the words that point most strongly to spam.

        ``spam_ratio`` says how many times larger the word's share of spam
        text is than its share of normal text, as learned by the model.
        """
        log_odds = self._spam_log_odds
        order = np.argsort(-log_odds, kind="stable")[:top_n]
        words = self.vectorizer.get_feature_names_out()
        return pd.DataFrame(
            {"word": words[order], "spam_ratio": np.round(np.exp(log_odds[order]), 1)}
        )

    @property
    def _spam_column(self) -> int:
        """Position of the spam class (1) in the model's outputs."""
        return list(self.model.classes_).index(1)

    @property
    def _spam_log_odds(self) -> np.ndarray:
        """For every word: log of (share in spam text / share in normal text)."""
        spam = self._spam_column
        return self.model.feature_log_prob_[spam] - self.model.feature_log_prob_[1 - spam]

    def save(self, path: str | Path) -> Path:
        """Write the classifier to a file so it can be reused without retraining."""
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {"vectorizer": self.vectorizer, "model": self.model, "threshold": self.threshold},
                path,
            )
        except OSError as exc:
            raise ModelError(f"Could not save the model to {path}: {exc}") from exc
        return path

    @classmethod
    def load(cls, path: str | Path) -> SpamClassifier:
        """Read a classifier written by ``save``.

        Only load model files you created yourself: this file format can run
        code when it is opened.
        """
        path = Path(path)
        if not path.is_file():
            raise ModelError(f"No saved model at {path}. Run 'python run_pipeline.py' first.")
        try:
            saved = joblib.load(path)
            return cls(
                vectorizer=saved["vectorizer"], model=saved["model"], threshold=saved["threshold"]
            )
        except Exception as exc:  # a damaged or incompatible file can fail in many ways
            raise ModelError(f"Could not load the model from {path}: {exc}") from exc


def labels_from_probability(spam_probability: Any, threshold: float) -> np.ndarray:
    """Turn spam probabilities into labels: "spam" at or above the threshold, else "ham"."""
    return np.where(np.asarray(spam_probability) >= threshold, SPAM, HAM)


def train_classifier(X_train: Any, y_train: np.ndarray, alpha: float) -> MultinomialNB:
    """Train Multinomial Naive Bayes on the TF-IDF numbers.

    Args:
        X_train: TF-IDF table from the Transform step.
        y_train: 1 for spam, 0 for ham.
        alpha: Smoothing. It keeps a word that was never seen in one class from
            ruling that class out completely. Smaller values trust the data more.

    Raises:
        ModelError: The training data does not contain both classes.
    """
    if len(np.unique(y_train)) < 2:
        raise ModelError("Training needs both spam and normal messages.")
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train, y_train)
    logger.info("Trained Naive Bayes (alpha=%g) on %d messages", alpha, X_train.shape[0])
    return model


def evaluate(y_true: np.ndarray, spam_probability: np.ndarray, threshold: float) -> dict[str, Any]:
    """Measure predictions against the true labels of the test set.

    * accuracy: share of all messages classified correctly;
    * precision: of the messages flagged as spam, the share that really were spam;
    * recall: of the real spam messages, the share that was caught;
    * f1: one number that balances precision and recall;
    * baseline_accuracy: the accuracy of always answering "not spam". A model
      is only useful if it beats this.
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(spam_probability) >= threshold).astype(int)
    true_ham, false_spam, missed_spam, true_spam = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    spam_share = float(np.mean(y_true)) if len(y_true) else 0.0
    return {
        "threshold": float(threshold),
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "baseline_accuracy": max(spam_share, 1 - spam_share),
        "confusion": {
            "true_ham": int(true_ham),
            "false_spam": int(false_spam),
            "missed_spam": int(missed_spam),
            "true_spam": int(true_spam),
        },
    }


def cross_validate_model(
    messages: pd.Series, y: np.ndarray, config: Config, alpha: float | None = None
) -> dict[str, Any] | None:
    """Check that the scores are stable by training and testing several times.

    The training messages are cut into ``cv_folds`` equal parts. Each part
    takes one turn as the test set while the model trains on the others, and
    the scores are averaged. The real test set is not touched.

    Args:
        messages: Cleaned training messages.
        y: Their labels (1 = spam).
        config: Supplies the TF-IDF settings, fold count and random seed.
        alpha: Smoothing value to try; defaults to the configured one.

    Returns:
        The mean and standard deviation of each score, or None when a class
        has fewer messages than there are folds.
    """
    folds = config.model.cv_folds
    if np.bincount(np.asarray(y), minlength=2).min() < folds:
        logger.warning("Too few messages for %d-fold cross-validation; skipping it.", folds)
        return None
    pipeline = Pipeline(
        [
            ("tfidf", build_vectorizer(config.features)),
            ("naive_bayes", MultinomialNB(alpha=config.model.alpha if alpha is None else alpha)),
        ]
    )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.model.random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        scores = cross_validate(pipeline, messages, y, cv=splitter, scoring=SCORES)
    result: dict[str, Any] = {"folds": folds}
    for name in SCORES:
        values = scores[f"test_{name}"]
        result[name] = {"mean": float(values.mean()), "std": float(values.std())}
    logger.info(
        "Cross-validation (%d folds): F1 %.3f +/- %.3f",
        folds,
        result["f1"]["mean"],
        result["f1"]["std"],
    )
    return result


def find_misclassified(
    test: pd.DataFrame, spam_probability: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Return the test messages the model got wrong, for error analysis.

    Returns:
        A table with the true ``label``, the ``predicted`` class, the
        ``spam_probability`` and the ``message``; most spam-like first.
    """
    probability = np.asarray(spam_probability)
    table = pd.DataFrame(
        {
            LABEL: test[LABEL].to_numpy(),
            "predicted": labels_from_probability(probability, threshold),
            "spam_probability": np.round(probability, 3),
            MESSAGE: test[MESSAGE].to_numpy(),
        }
    )
    wrong = table[table[LABEL] != table["predicted"]]
    return wrong.sort_values("spam_probability", ascending=False).reset_index(drop=True)
